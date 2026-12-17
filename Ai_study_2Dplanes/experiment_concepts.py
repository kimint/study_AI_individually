"""개념 평면 vs 관계 매트릭스 -> results_concepts.json

experiment_relations.py 와 같은 세계, 같은 시드, 같은 물건으로 비교한다.
    관계     : 관계 매트릭스로 다른 특성을 참고 (relations.py)
    개념     : 자주 나오는 조합을 값으로 하는 새 2D 평면으로 참고 (concepts.py)
    *_확인   : 정답을 아는 보통 물건 500개로 도움이 되는지 확인한 뒤 참고
"""

import json
from pathlib import Path

import numpy as np

from concepts import Concepts
from experiment import SEEDS, summary, teach
from experiment_relations import TESTS, V
from object_memory import ObjectMemory
from plane_memory import PlaneMemory
from relations import Relations
from world import World


def run(seed, rho, together):
    w = World(n_values=V, seed=seed, relation=rho)
    school = w if together else World(n_values=V, seed=seed)
    r = np.random.default_rng(600 + seed)
    m = PlaneMemory(start_sheets=4)
    for f in range(w.F):
        teach(m, school.ask(f, 2000, r))
    o = ObjectMemory(m)
    stored_X, stored_v = w.objects(2000, r)
    for i, x in enumerate(stored_X):
        o.store(i, x)
    rel, con = Relations(m), Concepts(m)
    rel.discover(o)
    con.discover(o)
    index = {label: i for i, label in enumerate(m.planes[0].labels)}
    Xc, vc = w.objects(500, r)
    yc = np.array([index[a] for a in vc[:, 0]])
    rel_c, con_c = Relations(m), Concepts(m)
    rel_c.links, con_c.made = dict(rel.links), list(con.made)
    rel_c.check(0, Xc, yc)
    con_c.check(0, Xc, yc)

    cps = [cp for cp in con.made if cp.pair == (0, 1)]
    out = {"n_concepts": float(len(cps[0].labels)) if cps else 0.0,
           "other_planes": float(len(con.made) - len(cps)),
           "kept": float(any(cp.pair == (0, 1) for cp in con_c.made))}
    if cps:      # 저장된 물건의 새 행: 원본 없이 위치만으로 채운 개념이 맞는가
        cp = cps[0]
        Z = np.array([np.concatenate([o.position[i][0].ravel(), o.position[i][1].ravel()]) for i in range(len(stored_X))])
        d = cp.distances(Z)
        far = d.min(1) / cp.points.shape[1] > con.far * cp.spread
        typical = stored_v[:, 1] == w.partner[stored_v[:, 0]]
        right = np.array([cp.labels[g] == (a, V + b) for g, a, b in zip(d.argmin(1), stored_v[:, 0], stored_v[:, 1])])
        out.update(stored_typical_right=float(right[typical & ~far].mean()),
                   stored_typical_flagged=float(far[typical].mean()),
                   stored_exception_flagged=float(far[~typical].mean()))
    names = np.array(m.planes[0].labels)
    for t, kw in TESTS.items():
        w.noise = kw.get("noise", 0.1)
        X, v = w.objects(4000, r, kw.get("fade", 1.0))
        typical = v[:, 1] == w.partner[v[:, 0]]
        for name, a in (("참고안함", con.answer(0, X, "never")[0]), ("관계", rel.answer(0, X)[0]),
                        ("관계_확인", rel_c.answer(0, X)[0]), ("개념", con.answer(0, X)[0]),
                        ("개념_확인", con_c.answer(0, X)[0])):
            ok = names[a] == v[:, 0]
            for n, part in (("전체", slice(None)), ("전형", typical), ("예외", ~typical)):
                out[f"{t}/{name}/{n}"] = float(ok[part].mean())
        out[f"{t}/개념참고비율"] = float(con.answer(0, X)[1].mean())
    return out


if __name__ == "__main__":
    res = {}
    for together in (False, True):
        for rho in (0.0, 0.5, 0.8, 0.95):
            name = f"{'함께' if together else '따로'}_rho{rho}"
            rows = [run(s, rho, together) for s in SEEDS]
            res[name] = summary([{k: x.get(k, np.nan) for k in rows[0] | rows[-1]} for x in rows]) if rho else summary(rows)
            g = {k: x["mean"] for k, x in res[name].items()}
            print(f"\n{name}  개념 {g['n_concepts']:.1f}개, 엉뚱한 평면 {g['other_planes']:.1f}, 확인후유지 {g['kept']:.1f}", end="")
            if "stored_typical_right" in g:
                print(f" | 저장물건: 전형 맞힘 {g['stored_typical_right']:.3f} 전형을 예외로 {g['stored_typical_flagged']:.3f} 예외를 예외로 {g['stored_exception_flagged']:.3f}", end="")
            print()
            for t in TESTS:
                print(f"  {t:6s} 개념참고 {g[t + '/개념참고비율']:.2f} | " + " | ".join(
                    f"{c}: " + " ".join(f"{g[f'{t}/{c}/{n}']:.3f}" for n in ("전체", "전형", "예외"))
                    for c in ("참고안함", "관계", "관계_확인", "개념", "개념_확인")), flush=True)
    Path(__file__).with_name("results_concepts.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
