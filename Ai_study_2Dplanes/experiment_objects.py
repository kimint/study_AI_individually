"""물건 매트릭스 실험 -> results_objects.json   (특성 5개, 특성당 값 8개, 물건 1000개)

읽기   : 원본 없이 매트릭스만 보고 특성값을 맞히는가
변화후 : 저장한 뒤 첫 특성에 새 값을 하나 더 가르쳐 평면이 바뀌어도 맞히는가
식별   : 같은 물건을 잡음이 다르게 다시 봤을 때 1000개 중 그 물건을 찾는가
"""

import json
from pathlib import Path

import numpy as np

from experiment import SEEDS, summary, teach
from object_memory import ObjectMemory
from plane_memory import PlaneMemory
from world import World

N, V = 1000, 8


def run(seed, sheets):
    w, r = World(n_values=V, seed=seed), np.random.default_rng(400 + seed)
    m = PlaneMemory(start_sheets=sheets)
    for f in range(w.F):
        teach(m, w.ask(f, 2000, r, list(range(V - 1)) if f == 0 else None))
    X, v = w.objects(4 * N, r)
    keep = v[:, 0] < V - 1                       # 첫 특성의 마지막 값은 아직 모른다
    X, v = X[keep][:N], v[keep][:N]
    o = ObjectMemory(m)
    for i, x in enumerate(X):
        o.store(i, x)

    def acc(by, feats):
        return float(np.mean([o.read(i, w.questions[f], by) == f * V + v[i, f]
                              for f in feats for i in range(N)]))

    out = {"read": acc("position", range(w.F))}
    assert out["read"] == acc("pointer", range(w.F))   # 저장 직후에는 둘이 같다

    # 식별
    X2 = X + w.noise * r.normal(size=X.shape)
    pos = np.array([np.concatenate([o.position[i][k].ravel() for k in range(w.F)]) for i in range(N)])
    ptr = np.array([[o.pointer[i][k] for k in range(w.F)] for i in range(N)])
    pos2 = np.hstack([p.project(X2) for p in m.planes])
    ptr2 = np.stack([p.distances(X2).argmin(1) for p in m.planes], 1)

    def top1(d):                                 # 동점이면 무작위로 하나 고른다고 보고 채점
        best = d == d.min(1, keepdims=True)
        return float((best[np.arange(N), np.arange(N)] / best.sum(1)).mean())

    sq = lambda a, b: ((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T)
    out["id_position"] = top1(sq(pos2, pos))
    out["id_pointer"] = top1((ptr2[:, None] != ptr[None]).sum(-1))
    out["id_raw"] = top1(sq(X2, X))

    # 첫 특성에 새 값을 추가로 학습
    out["before_position"] = out["before_pointer"] = acc("position", [0])
    teach(m, w.ask(0, 4000, r, [V - 1]))
    out["after_position"], out["after_pointer"] = acc("position", [0]), acc("pointer", [0])
    out["after_reencoded"] = float(np.mean(      # 원본을 갖고 있어 다시 투영할 수 있다면
        [m.predict(w.questions[0], x) == v[i, 0] for i, x in enumerate(X)]))
    out["numbers_position"], out["numbers_pointer"], out["numbers_raw"] = pos.shape[1], w.F, X.shape[1]
    return out


if __name__ == "__main__":
    res = {s: summary([run(seed, s) for seed in SEEDS]) for s in (1, 4, 16)}
    for s, a in res.items():
        print("평면", s, "장", {k: x["mean"] for k, x in a.items()})
    Path(__file__).with_name("results_objects.json").write_text(json.dumps(res, indent=1))
