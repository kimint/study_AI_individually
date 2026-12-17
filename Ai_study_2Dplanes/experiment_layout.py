"""배치 비교 -> results_layout.json

circle : 새 값이 생기면 모든 값 점을 다시 배치
fixed  : 새 값은 빈 자리에 놓고 기존 점은 그대로

정확도 : 평소에 질문에 답하는 정확도 (값 V개, 평면 S장)
변화   : 특성 5개 모두 값을 K개만 배운 상태에서 물건 1000개를 저장하고,
         이어서 모든 특성이 값 8개를 배운 뒤 저장된 매트릭스를 다시 쓴다.
"""

import json
from pathlib import Path

import numpy as np

from experiment import N_TEST, SEEDS, acc_plane, summary, teach
from object_memory import ObjectMemory
from plane_memory import PlaneMemory
from world import World

LAYOUTS, SHEETS, N, V = ("circle", "fixed"), (1, 4, 16), 1000, 8


def accuracy(seed, n_values, layout, sheets):
    w, r = World(n_values=n_values, seed=seed), np.random.default_rng(200 + seed)
    tr, te = w.ask(0, 250 * n_values, r), w.ask(0, N_TEST, r)
    return {"acc": acc_plane(teach(PlaneMemory(layout, start_sheets=sheets), tr), te)}


def sq(a, b):
    return (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T


def change(seed, K, layout, sheets):
    w, r = World(n_values=V, seed=seed), np.random.default_rng(500 + seed)
    m = PlaneMemory(layout, start_sheets=sheets)
    for f in range(w.F):
        teach(m, w.ask(f, 4000, r, list(range(K))))
    X, v = w.objects(100 * N, r)
    keep = (v < K).all(1)
    X, v = X[keep][:N], v[keep][:N]
    assert len(X) == N
    o = ObjectMemory(m)
    for i, x in enumerate(X):
        o.store(i, x)
    X2 = X + w.noise * r.normal(size=X.shape)       # 같은 물건을 다시 본 모습
    pos = np.array([np.concatenate([o.position[i][k].ravel() for k in range(w.F)]) for i in range(N)])

    def read(by):
        return float(np.mean([o.read(i, w.questions[f], by) == f * V + v[i, f]
                              for f in range(w.F) for i in range(N)]))

    def find():
        return float((sq(np.hstack([p.project(X2) for p in m.planes]), pos).argmin(1)
                      == np.arange(N)).mean())

    out = {"read_before": read("position"), "find_before": find()}
    for f in range(w.F):
        teach(m, w.ask(f, 4000, r))                 # 기존 값과 새 값을 섞어서 계속 배운다
    out.update(read_after=read("position"), pointer_after=read("pointer"), find_after=find())
    return out


if __name__ == "__main__":
    res = {"accuracy": {}, "change": {}}
    for L in LAYOUTS:
        for nv in (4, 8, 16, 32):
            for s in SHEETS:
                res["accuracy"][f"{L}_V{nv}_S{s}"] = a = summary([accuracy(x, nv, L, s) for x in SEEDS])
                print("정확도", L, "값", nv, "평면", s, a["acc"]["mean"], "+-", a["acc"]["sd"], flush=True)
    for K in (7, 4):
        for s in SHEETS:
            for L in LAYOUTS:
                res["change"][f"{L}_K{K}_S{s}"] = a = summary([change(x, K, L, s) for x in SEEDS])
                print("변화", f"값 {K}->8 평면 {s}", L, {k: x["mean"] for k, x in a.items()}, flush=True)
    Path(__file__).with_name("results_layout.json").write_text(json.dumps(res, indent=1))
