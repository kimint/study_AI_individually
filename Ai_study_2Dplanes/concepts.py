"""관계를 찾으면 새 2D 평면을 만든다: 자주 함께 나오는 값 조합이 그 평면의 값(개념)이 된다.

    예) 색과 맛이 연관 -> "색맛" 평면, 값 = 노랑+신맛, 빨강+단맛, ...

만들기 : 관련된 두 특성 A, B 를 찾고 (relations.strength), 저장된 물건의 포인터 조합 중
         모든 조합이 고르게 나올 때보다 `min_lift` 배 이상 자주 나오는 것만 개념으로 고른다.
         개념의 위치 = 그 조합인 물건들의 (A 평면 위치, B 평면 위치) 평균.
         이것으로 기존 평면과 같은 방식(빈 자리 고정)의 평면을 만든다. 원본 물건은 필요 없다.
예외   : 어느 개념 점에서도 평소보다 `far` 배 넘게 멀면 "예외"로 보고 참고하지 않는다.
참고   : A 평면만으로 확신이 `sure` 미만이고 예외가 아니면, 개념 평면이 말하는 A 값을 함께 고려한다.
"""

from itertools import combinations

import numpy as np

from plane_memory import Plane
from relations import strength


class ConceptPlane(Plane):
    def __init__(self, a, b, n_sheets):
        super().__init__(np.zeros(1))
        self.pair = (a, b)
        self.n_sheets = n_sheets

    def inputs(self, planes, X):
        """물건 원본 X -> 이 평면이 보는 입력 (A 평면 위치, B 평면 위치)"""
        a, b = self.pair
        return np.hstack([planes.planes[a].project(X), planes.planes[b].project(X)])


class Concepts:
    def __init__(self, planes, min_strength=0.2, min_lift=2.0, far=2.5, sure=0.9):
        self.planes = planes
        self.min_strength, self.min_lift, self.far, self.sure = min_strength, min_lift, far, sure
        self.made = []          # ConceptPlane 목록

    def discover(self, objects):
        P = self.planes.planes
        self.made = []
        for a, b in combinations(range(len(P)), 2):
            names = [n for n, ptr in objects.pointer.items() if a in ptr and b in ptr]
            if len(names) < 2:
                continue
            pairs = np.array([(objects.pointer[n][a], objects.pointer[n][b]) for n in names])
            C = np.zeros((len(P[a].labels), len(P[b].labels)))
            np.add.at(C, (pairs[:, 0], pairs[:, 1]), 1)
            if strength(C) < self.min_strength:
                continue
            Z = np.array([np.concatenate([objects.position[n][a].ravel(), objects.position[n][b].ravel()])
                          for n in names])
            cp = ConceptPlane(a, b, P[a].n_sheets)
            frequent = np.argwhere(C >= self.min_lift * len(names) / C.size)
            for v, u in frequent:
                cp.add_value((P[a].labels[v], P[b].labels[u]), Z[(pairs[:, 0] == v) & (pairs[:, 1] == u)].mean(0))
            if len(cp.labels) < 2:
                continue
            d = cp.distances(Z).min(1) / cp.points.shape[1]
            cp.spread = float(np.median(d))
            self.made.append(cp)

    def read(self, cp, X):
        """개념 평면 위의 답: (개념 번호, 예외 여부, 개념 확률 [물건, 개념])"""
        d = cp.distances(cp.inputs(self.planes, np.atleast_2d(X)))
        L = -d / (2 * cp.spread)
        q = np.exp(L - L.max(1, keepdims=True))
        far = d.min(1) / cp.points.shape[1] > self.far * cp.spread
        return d.argmin(1), far, q / q.sum(1, keepdims=True)

    def answer(self, k, X, consult="unsure"):
        """평면 k 의 값 번호와 참고 여부. consult: never / unsure"""
        p = self.planes.planes[k]
        X = np.atleast_2d(X)
        L = -p.distances(X) / (2 * p.spread)
        prob = np.exp(L - L.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        out = prob.argmax(1)
        asked = np.zeros(len(X), bool)
        if consult == "never":
            return out, asked
        for cp in self.made:
            if k not in cp.pair:
                continue
            side = cp.pair.index(k)
            _, far, q = self.read(cp, X)
            # 개념들이 말하는 k 의 값 분포 (+ 작은 바닥값: 평면 자체 증거가 뒤집을 수 있게)
            hint = np.full_like(prob, 0.05)
            for c, label in enumerate(cp.labels):
                hint[:, p.labels.index(label[side])] += q[:, c]
            use = (prob.max(1) < self.sure) & ~far
            mixed = (np.log(prob + 1e-300) + np.log(hint)).argmax(1)
            out = np.where(use, mixed, out)
            asked |= use
        return out, asked

    def check(self, k, X, y):
        """정답 y 를 아는 예제로, 참고해서 맞힌 수가 늘지 않는 개념 평면은 버린다."""
        mine = [cp for cp in self.made if k in cp.pair]
        rest = [cp for cp in self.made if k not in cp.pair]
        base = (self.answer(k, X, "never")[0] == y).sum()
        keep = []
        for cp in mine:
            self.made = rest + [cp]
            if (self.answer(k, X)[0] == y).sum() > base:
                keep.append(cp)
        self.made = rest + keep
