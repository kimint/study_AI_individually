"""Train and compare the memories in hash_memory.py on the recall task.

    venv/bin/python train.py                          # every method, 3 seeds
    venv/bin/python train.py --methods hash --seeds 1 --steps 300
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hash_memory import METHODS, RecallModel
from task import RecallTask

N_ITEMS = (64, 128, 256, 512)


def auc(pos, neg):
    """Probability that a stored key scores above an absent one (0.5 = chance)."""
    x = torch.cat([pos, neg]).double()
    _, inv, cnt = x.unique(return_inverse=True, return_counts=True)
    end = cnt.cumsum(0).double()
    rank = (end - (cnt - 1) / 2)[inv]  # average rank for ties
    p, n = len(pos), len(neg)
    return ((rank[:p].sum() - p * (p + 1) / 2) / (p * n)).item()


def best_overall(right, pos, neg):
    """`overall` at the most favourable threshold, so calibration does not matter."""
    score = torch.cat([pos, neg])
    gain = torch.cat([right.double() / len(pos), -torch.ones(len(neg)).to(pos.device).double() / len(neg)])
    score, order = score.sort(descending=True)
    total = 1 + gain[order].cumsum(0)  # accept the top i+1 queries
    last = torch.ones_like(score, dtype=torch.bool)
    last[:-1] = score[:-1] != score[1:]  # tied scores are accepted together
    return max(1.0, total[last].max().item()) / 2


def run_batch(model, batch):
    logits, present, weights = model(batch["a"], batch["b"], batch["val"], batch["qa"], batch["qb"])
    return logits[:, : batch["half"]], present, weights


@torch.no_grad()
def evaluate(model, task, n_items, batches=20, batch_size=32):
    model.eval()
    right, pos, neg = [], [], []
    for _ in range(batches):
        b = task.batch(batch_size, n_items, 64, "test")
        logits, present, _ = run_batch(model, b)
        right.append((logits.argmax(-1) == b["target"]).flatten())
        pos.append(present[:, : b["half"]].flatten())
        neg.append(present[:, b["half"]:].flatten())
    right, pos, neg = torch.cat(right), torch.cat(pos), torch.cat(neg)
    model.train()
    return {
        "recall": right.float().mean().item(),
        "auc": auc(pos, neg),
        # Right answer for stored keys, "absent" for the others.
        "overall": ((right & (pos > 0)).float().mean() + (neg <= 0).float().mean()).item() / 2,
        "best_overall": best_overall(right, pos, neg),
    }


def train(method, encoder, seed, steps, batch_size, lr, device):
    torch.manual_seed(seed)
    task = RecallTask(device=device)
    model = RecallModel(method, encoder=encoder).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    warmup = max(1, min(200, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / steps))))
    start = time.time()
    for step in range(steps):
        b = task.batch(batch_size, N_ITEMS[step % len(N_ITEMS)], 64)
        logits, present, _ = run_batch(model, b)
        label = torch.zeros_like(present)
        label[:, : b["half"]] = 1
        loss = F.cross_entropy(logits.flatten(0, 1), b["target"].flatten())
        loss = loss + F.binary_cross_entropy_with_logits(present, label)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss became {loss.item()} at step {step} ({method}, {encoder})")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    result = {"method": method, "encoder": encoder, "seed": seed, "steps": steps,
              "seconds": round(time.time() - start, 1), "final_loss": loss.item(),
              "eval": {n: evaluate(model, task, n) for n in N_ITEMS},
              "storage": {n: model.memory.storage(n) for n in N_ITEMS}}
    return model, result


def table(results, metric):
    lines = []
    for enc in sorted({r["encoder"] for r in results}):
        lines.append(f"\n[{metric}] encoder={enc}  (%, mean +- std over seeds)")
        lines.append(f"{'method':<11}" + "".join(f"{'N=' + str(n):>14}" for n in N_ITEMS) + f"{'floats@512':>12}")
        for m in METHODS:
            rows = [r for r in results if r["method"] == m and r["encoder"] == enc]
            if not rows:
                continue
            cells = ""
            for n in N_ITEMS:
                x = torch.tensor([100 * r["eval"][n][metric] for r in rows])
                cells += f"{x.mean():>8.1f} +-{x.std(correction=0):>4.1f}"
            lines.append(f"{m:<11}{cells}{rows[0]['storage'][512]:>12}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--encoders", nargs="+", default=["linear", "mlp"], choices=["linear", "mlp"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    results = []
    for enc in args.encoders:
        for method in args.methods:
            for seed in range(args.seeds):
                model, r = train(method, enc, seed, args.steps, args.batch_size, args.lr, device)
                results.append(r)
                e = r["eval"][256]
                print(f"{enc:<6} {method:<10} seed={seed} {r['seconds']:>6}s loss={r['final_loss']:.3f} "
                      f"| N=256 recall={e['recall']:.3f} auc={e['auc']:.3f} overall={e['overall']:.3f}", flush=True)
                torch.save(model.state_dict(), out / f"{enc}_{method}_{seed}.pt")
                (out / "results.json").write_text(json.dumps(results, indent=1))
    text = "\n".join(table(results, m) for m in ("recall", "auc", "overall", "best_overall"))
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
