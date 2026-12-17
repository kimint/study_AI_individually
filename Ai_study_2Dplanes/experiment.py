"""실험 4개. 실행: python experiment.py  -> results.json

A 순차학습 : 특성을 하나씩 차례로 배울 때 예전 것을 잊는가
B 붐빔     : 특성 하나에 값이 많아지면 2D 평면으로 버틸 수 있는가
C 뒤엉킴   : 특성들이 비선형으로 섞인 입력에서도 되는가
D 새로움   : 모르는 질문을 모른다고 하는가, 값 하나를 나중에 추가할 수 있는가
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from plane_memory import PlaneMemory
from world import World

SEEDS = range(5)
N_TRAIN, N_TEST = 2000, 1000
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---- 평면 모델 ---------------------------------------------------------------
def teach(m, data):
    for q, x, y in zip(*data):
        m.learn(q, x, int(y))
    m.finish()
    return m


def acc_plane(m, data):
    return float(np.mean([m.predict(q, x) == y for q, x, y in zip(*data)]))


# ---- 역전파 비교군 -----------------------------------------------------------
class MLP(nn.Module):
    """질문과 대상을 이어붙여 넣는 보통 신경망."""

    def __init__(self, w, d=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(w.d_q + 64, d), nn.ReLU(),
                                 nn.Linear(d, d), nn.ReLU(), nn.Linear(d, w.F * w.V))

    def forward(self, q, x):
        return self.net(torch.cat([q, x], -1))


def to_t(data):
    q, x, y = data
    return (torch.tensor(q, dtype=torch.float32, device=DEV),
            torch.tensor(x, dtype=torch.float32, device=DEV),
            torch.tensor(y, device=DEV))


def fit(net, data, epochs=20, bs=64):
    q, x, y = to_t(data)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(y), device=DEV).split(bs):
            opt.zero_grad()
            F.cross_entropy(net(q[i], x[i]), y[i]).backward()
            opt.step()
    return net


@torch.no_grad()
def acc_net(net, data, V):
    """답 후보를 물어본 특성의 값으로 한정해 준다 (신경망에 유리한 채점)."""
    q, x, y = to_t(data)
    out = net(q, x).view(len(y), -1, V)
    f = y // V
    return float((out[torch.arange(len(y)), f].argmax(-1) == y % V).float().mean())


def cat(ds):
    return tuple(np.concatenate(a) for a in zip(*ds))


# ---- 실험 --------------------------------------------------------------------
def exp_a(seed, entangled=False):
    w, r = World(seed=seed, entangled=entangled), np.random.default_rng(100 + seed)
    torch.manual_seed(seed)
    train = [w.ask(f, N_TRAIN, r) for f in range(w.F)]
    test = [w.ask(f, N_TEST, r) for f in range(w.F)]
    out = {k: [] for k in ("fixed", "pca", "full", "mlp_seq", "linear_per_feature")}
    planes = {k: PlaneMemory(layout=k) for k in ("fixed", "pca", "full")}
    mlp, heads = MLP(w).to(DEV), []
    for f in range(w.F):
        for k, m in planes.items():
            teach(m, train[f])
            out[k].append(np.mean([acc_plane(m, t) for t in test[:f + 1]]))
        fit(mlp, train[f])
        out["mlp_seq"].append(np.mean([acc_net(mlp, t, w.V) for t in test[:f + 1]]))
        # 특성별로 따로 둔 선형 분류기 (역전파). "평면으로 나누기"만의 효과를 분리해서 본다.
        h = nn.Linear(64, w.F * w.V).to(DEV)
        heads.append(fit(lambda_net(h), train[f]))
        out["linear_per_feature"].append(
            np.mean([acc_net(heads[i], t, w.V) for i, t in enumerate(test[:f + 1])]))
    joint = fit(MLP(w).to(DEV), cat(train))
    out = {k: [float(a) for a in v] for k, v in out.items()}
    out["mlp_joint"] = float(np.mean([acc_net(joint, t, w.V) for t in test]))
    out["n_planes"] = len(planes["fixed"].planes)
    return out


class lambda_net(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.h = h

    def forward(self, q, x):
        return self.h(x)


def exp_b(seed, V):
    w, r = World(n_values=V, seed=seed), np.random.default_rng(200 + seed)
    torch.manual_seed(seed)
    tr, te = w.ask(0, 250 * V, r), w.ask(0, N_TEST, r)
    out = {}
    for name, kw in {"pca": dict(layout="pca"), "fixed": dict(layout="fixed"),
                     "fixed_grow": dict(layout="fixed", max_sheets=8),
                     "full": dict(layout="full")}.items():
        m = teach(PlaneMemory(**kw), tr)
        out[name] = acc_plane(m, te)
        if name == "fixed_grow":
            out["sheets"] = m.planes[0].n_sheets
    out["linear"] = acc_net(fit(lambda_net(nn.Linear(64, w.F * V).to(DEV)), tr), te, V)
    return out


SHEETS = (1, 2, 4, 8, 16)


def exp_b2(seed, V):
    """평면 장수를 고정하고 정확도를 잰다 (자동 증설의 속도와 상한 영향을 뺀다)."""
    w, r = World(n_values=V, seed=seed), np.random.default_rng(200 + seed)
    tr, te = w.ask(0, 250 * V, r), w.ask(0, N_TEST, r)
    return {"acc": [acc_plane(teach(PlaneMemory(start_sheets=s), tr), te) for s in SHEETS]}


def exp_d(seed):
    w, r = World(seed=seed), np.random.default_rng(300 + seed)
    m = PlaneMemory()
    for f in range(4):                         # 특성 4개만 가르치고 5번째는 안 가르친다
        vals = [0, 1, 2] if f == 0 else None   # 첫 특성은 값 3개만
        teach(m, w.ask(f, N_TRAIN, r, vals))
    qs, xs, _ = w.ask(4, N_TEST, r)
    unknown = np.mean([m.route(q) is None for q in qs])
    false_unknown = np.mean([m.route(q) is None for f in range(4) for q in w.ask(f, N_TEST, r)[0]])
    old = w.ask(0, N_TEST, r, [0, 1, 2])
    new = w.ask(0, 4000, r, [3])
    before = acc_plane(m, old)
    res = {"unknown_detected": float(unknown), "known_rejected": float(false_unknown),
           "old_before": before}
    for shots in (1, 5, 20):
        import copy
        m2 = teach(copy.deepcopy(m), tuple(a[:shots] for a in new))
        res[f"new_{shots}"] = acc_plane(m2, tuple(a[100:] for a in new))
        res[f"old_{shots}"] = acc_plane(m2, old)
    return res


def summary(rows):
    return {k: {"mean": np.mean([r[k] for r in rows], 0).round(4).tolist(),
                "sd": np.std([r[k] for r in rows], 0).round(4).tolist()} for k in rows[0]}


if __name__ == "__main__":
    res = {"A": summary([exp_a(s) for s in SEEDS])}
    print("A", json.dumps(res["A"], indent=0), flush=True)
    res["B"] = {V: summary([exp_b(s, V) for s in SEEDS]) for V in (4, 8, 16, 32)}
    for V, b in res["B"].items():
        print("B", V, {k: v["mean"] for k, v in b.items()}, flush=True)
    res["B2"] = {V: summary([exp_b2(s, V) for s in SEEDS]) for V in (4, 8, 16, 32)}
    print("B2", SHEETS, {V: b["acc"]["mean"] for V, b in res["B2"].items()}, flush=True)
    res["C"] = summary([exp_a(s, entangled=True) for s in SEEDS])
    print("C", {k: v["mean"] for k, v in res["C"].items()}, flush=True)
    res["D"] = summary([exp_d(s) for s in SEEDS])
    print("D", {k: v["mean"] for k, v in res["D"].items()}, flush=True)
    Path(__file__).with_name("results.json").write_text(json.dumps(res, indent=1))
