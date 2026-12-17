"""Train small language models with different memories and ask them about the text.

    venv/bin/python lm_data.py      # once: build the filler text
    venv/bin/python train_lm.py     # every method, 3 seeds
    venv/bin/python train_lm.py --methods hash_route hash_signal --out results_lm_ablation
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lm_data import FactDocs
from lm_model import ABLATIONS, LM_METHODS, SmallLM
from train import auc, best_overall

N_FACTS = (16, 32, 64, 96)
# (latest share of training, words before the questions, facts, batch size). Training
# moves on as soon as the answer loss falls below NEXT_STAGE. Starting with the full
# length, even ordinary attention never starts to learn the questions.
STAGES = ((0.35, 96, (12, 16), 32), (0.55, 256, (12, 20, 30, 40), 32), (1.0, None, N_FACTS, 16))
NEXT_STAGE = 0.3
TEXT_WEIGHT = 0.2
TEXT_POSITIONS = 128  # random positions per step for the next-word loss, to save GPU memory
METRICS = {
    "stored": "right answer when the text has it",
    "invents_mixed": "invents an answer: name mixed from two people",
    "invents_relation": "invents an answer: known person, fact never stated",
    "auc": "separates stored from absent (chance = 50)",
    "overall": "stored answered and absent refused, averaged (always refusing = 50)",
    "best_overall": "the same at the most favourable threshold",
    "filler_loss": "next-word loss x100 on unseen real text (lower is better)",
}


def forward(model, tokens, at=None):
    with torch.autocast(tokens.device.type, torch.bfloat16, enabled=tokens.is_cuda):
        return model(tokens[:, :-1], at).float()


@torch.no_grad()
def evaluate(model, data, n_facts, device, batches=20, size=16):
    model.eval()
    rng = np.random.default_rng(1234)  # the same documents for every model
    at = torch.from_numpy(data.answer_positions()).to(device)
    unknown = data.ids["unknown"]
    out = {k: [] for k in ("right", "says_unknown", "score", "kind", "fill")}
    for _ in range(batches):
        tokens, fill, kind = data.batch(size, n_facts, "test", rng, device)
        logits = forward(model, tokens)
        ans, target = logits[:, at - 1], tokens[:, at]
        out["score"].append(-ans.log_softmax(-1)[..., unknown].flatten())  # high = "it was stored"
        out["says_unknown"].append((ans.argmax(-1) == unknown).flatten())
        ans[..., unknown] = -torch.inf
        out["right"].append((ans.argmax(-1) == target).flatten())
        out["kind"].append(kind.flatten())
        loss = F.cross_entropy(logits[:, : data.context - 1].transpose(1, 2), tokens[:, 1 : data.context], reduction="none")
        out["fill"].append(loss[fill[:, 1:]])
    model.train()
    r = {k: torch.cat(v) for k, v in out.items()}
    stored, says = r["kind"] == 0, r["says_unknown"]
    answered = (r["right"] & ~says)[stored].float().mean().item()
    return {
        "stored": answered,
        "invents_mixed": (~says)[r["kind"] == 1].float().mean().item(),
        "invents_relation": (~says)[r["kind"] == 2].float().mean().item(),
        "auc": auc(r["score"][stored], r["score"][~stored]),
        "overall": (answered + says[~stored].float().mean().item()) / 2,
        "best_overall": best_overall(r["right"][stored], r["score"][stored], r["score"][~stored]),
        "filler_loss": r["fill"].mean().item(),
    }


def train(method, seed, data, args, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SmallLM(method, len(data.words)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = max(1, min(200, args.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, 0.05 + 0.475 * (1 + math.cos(math.pi * s / args.steps))))
    start, log, stage, smooth, stage_starts = time.time(), [], 0, None, [0]
    for step in range(args.steps):
        if stage + 1 < len(STAGES) and (step >= STAGES[stage][0] * args.steps or (smooth or 9) < NEXT_STAGE):
            stage, smooth = stage + 1, None
            stage_starts.append(step)
        _, context, facts, size = STAGES[stage]
        tokens, _, _ = data.batch(size, facts[step % len(facts)], "train", rng, device, context)
        at = torch.from_numpy(data.answer_positions(context)).to(device)
        where = torch.cat([at - 1, torch.randint(tokens.shape[1] - 1, (TEXT_POSITIONS,), device=device)])
        loss = F.cross_entropy(forward(model, tokens, where).transpose(1, 2), tokens[:, where + 1], reduction="none")
        answer_loss, text_loss = loss[:, : len(at)].mean(), loss[:, len(at):].mean()
        smooth = answer_loss.item() if smooth is None else 0.98 * smooth + 0.02 * answer_loss.item()
        loss = TEXT_WEIGHT * text_loss + answer_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss became {loss.item()} at step {step} ({method})")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps - 1:
            log.append((step, round(text_loss.item(), 3), round(answer_loss.item(), 3)))
            if args.verbose:
                print(f"  {method} step {step} text={log[-1][1]} answer={log[-1][2]} {time.time() - start:.0f}s", flush=True)
    attn = model.blocks[0].attn
    return model, {
        "method": method, "seed": seed, "steps": args.steps, "seconds": round(time.time() - start, 1), "log": log,
        "stage_starts": stage_starts,
        "parameters": sum(p.numel() for p in model.parameters()),
        "storage": len(model.blocks) * attn.storage(data.length),
        "eval": {n: evaluate(model, data, n, device) for n in N_FACTS},
    }


def table(results):
    lines = []
    for metric, what in METRICS.items():
        lines.append(f"\n[{metric}] {what}  (%, mean +- std over seeds)")
        lines.append(f"{'method':<11}" + "".join(f"{str(n) + ' facts':>15}" for n in N_FACTS) + f"{'state floats':>14}")
        for m in LM_METHODS + ABLATIONS:
            rows = [r for r in results if r["method"] == m]
            if rows:
                x = np.array([[100 * r["eval"][n][metric] for n in N_FACTS] for r in rows])
                cells = "".join(f"{a:>8.1f} +-{b:>4.1f}" for a, b in zip(x.mean(0), x.std(0)))
                lines.append(f"{m:<11}{cells}{rows[0]['storage']:>14}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=list(LM_METHODS), choices=LM_METHODS + ABLATIONS)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="results_lm")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    data, results = FactDocs(), []
    for seed in range(args.seeds):  # seed first, so a partial run is still a fair comparison
        for method in args.methods:
            model, r = train(method, seed, data, args, device)
            results.append(r)
            e = r["eval"][64]
            print(f"{method:<11} seed={seed} {r['seconds']:>6}s stages={r['stage_starts']} | 64 facts: stored={e['stored']:.3f} "
                  f"invents={e['invents_mixed']:.3f}/{e['invents_relation']:.3f} auc={e['auc']:.3f} "
                  f"overall={e['overall']:.3f} best={e['best_overall']:.3f} filler={e['filler_loss']:.3f}", flush=True)
            torch.save(model.state_dict(), out / f"{method}_{seed}.pt")
            (out / "results.json").write_text(json.dumps(results, indent=1))
            (out / "summary.txt").write_text(table(results) + "\n")
    print(table(results))


if __name__ == "__main__":
    main()
