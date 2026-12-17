"""학습된 평면과 results.json 을 viewer.html 하나로 만든다."""

import json
from pathlib import Path

import numpy as np

from plane_memory import PlaneMemory
from world import NAMES, World

HERE = Path(__file__).parent
STEPS = [12, 30, 100, 300, 2000]   # 특성 하나당 이만큼 배운 시점의 모습

w, r = World(seed=0), np.random.default_rng(7)
train = [w.ask(f, STEPS[-1], r) for f in range(w.F)]
X, v = w.objects(60, r)
Q = [w.ask(f, 1, r)[0][0] for f in range(w.F)]
snaps = []
for n in STEPS:
    m = PlaneMemory()
    for q, x, y in train:
        for a in zip(q[:n], x[:n], y[:n]):
            m.learn(a[0], a[1], int(a[2]))
    m.finish()
    planes = []
    for f in range(w.F):
        p = m.planes[m.route(Q[f])]
        planes.append({"points": p.points.round(3).tolist(),
                       "labels": [NAMES[l // w.V][1][l % w.V] for l in p.labels],
                       "objects": p.project(X).round(3).tolist(),
                       "pred": [p.labels[int(d.argmin())] % w.V for d in p.distances(X)]})
    snaps.append(planes)
# 배운 적 없는 질문
new_q = np.random.default_rng(5).normal(size=w.d_q)
assert m.route(new_q) is None
data = {"steps": STEPS, "names": NAMES, "truth": v.tolist(), "snaps": snaps,
        "res": json.loads((HERE / "results.json").read_text())}
html = (HERE / "viewer_template.html").read_text(encoding="utf-8")
(HERE / "viewer.html").write_text(
    html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
