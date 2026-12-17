"""관계 특성 실험 -> results_relations.json   (특성 5개, 값 8개, 평면 4장, 시드 5개)

특성 0(색)과 특성 1(맛)이 확률 rho 로 짝지어진 세계. 특성 0 을 묻는다.
    따로 배움  : 두 특성이 무관한 데이터로 배운 뒤, 연관된 물건 2000개를 정답 없이 구경한다
    함께 배움  : 처음부터 연관된 데이터로 배운다
확인후     : 정답을 아는 보통 물건 500개로 관계가 도움이 되는지 확인한 뒤
시험 조건  : 보통 / 잡음 2배 / 색이 흐릿함(세기 0.3)
전형 = 짝이 맞는 물건, 예외 = 짝이 안 맞는 물건
"""

import json
from pathlib import Path

import numpy as np

from experiment import SEEDS, summary, teach
from object_memory import ObjectMemory
from plane_memory import PlaneMemory
from relations import Relations
from world import World

V = 8
TESTS = {"보통": {}, "잡음2배": {"noise": 0.2}, "흐릿함": {"fade": 0.3}}


def run(seed, rho, together):
    w = World(n_values=V, seed=seed, relation=rho)
    school = w if together else World(n_values=V, seed=seed)
    r = np.random.default_rng(600 + seed)
    m = PlaneMemory(start_sheets=4)
    for f in range(w.F):
        teach(m, school.ask(f, 2000, r))
    o = ObjectMemory(m)
    for i, x in enumerate(w.objects(2000, r)[0]):
        o.store(i, x)
    rel = Relations(m)
    rel.discover(o)
    s = rel.strengths
    out = {"strength": s[0, 1], "found": float((0, 1) in rel.links),
           "false_links": float(sum(k != (0, 1) and k[0] < k[1] for k in rel.links)),
           "max_other_strength": max(x for k, x in s.items() if k != (0, 1))}
    names = np.array(m.planes[0].labels)
    index = {label: i for i, label in enumerate(m.planes[0].labels)}
    Xc, vc = w.objects(500, r)
    checked = Relations(m)
    checked.links = dict(rel.links)
    checked.check(0, Xc, np.array([index[a] for a in vc[:, 0]]))
    out["kept"] = float((0, 1) in checked.links)
    for t, kw in TESTS.items():
        w.noise = kw.get("noise", 0.1)
        X, v = w.objects(4000, r, kw.get("fade", 1.0))
        typical = v[:, 1] == w.partner[v[:, 0]]
        for c in ("never", "unsure", "always"):
            a, asked = rel.answer(0, X, c)
            ok = names[a] == v[:, 0]
            out[f"{t}/{c}/전체"] = float(ok.mean())
            out[f"{t}/{c}/전형"] = float(ok[typical].mean())
            out[f"{t}/{c}/예외"] = float(ok[~typical].mean())
            if c == "unsure":
                out[f"{t}/참고비율"] = float(asked.mean())
        ok = names[checked.answer(0, X)[0]] == v[:, 0]
        for n, part in (("전체", slice(None)), ("전형", typical), ("예외", ~typical)):
            out[f"{t}/checked/{n}"] = float(ok[part].mean())
    return out


if __name__ == "__main__":
    res = {}
    for together in (False, True):
        for rho in (0.0, 0.2, 0.5, 0.8, 0.95):
            name = f"{'함께' if together else '따로'}_rho{rho}"
            res[name] = a = summary([run(s, rho, together) for s in SEEDS])
            g = {k: x["mean"] for k, x in a.items()}
            print(f"\n{name}  세기 {g['strength']:.2f} 발견 {g['found']:.1f} 확인후유지 {g['kept']:.1f} 착각 {g['false_links']:.1f} (다른 쌍 최대 {g['max_other_strength']:.2f})")
            for t in TESTS:
                print(f"  {t:6s} 참고 {g[t + '/참고비율']:.2f} | " + " | ".join(
                    f"{c}: " + " ".join(f"{n} {g[f'{t}/{c}/{n}']:.3f}" for n in ("전체", "전형", "예외"))
                    for c in ("never", "unsure", "always", "checked")), flush=True)
    Path(__file__).with_name("results_relations.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
