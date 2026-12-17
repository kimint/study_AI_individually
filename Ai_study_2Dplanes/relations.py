"""서로 연관된 특성을 스스로 찾아 "관계 특성"을 만들고, 애매할 때 참고한다.

관계 특성 = 두 평면을 가리키는 포인터 + 매트릭스 [A의 값 수, B의 값 수]
    칸 (v, u) : A 의 값이 v 인 물건 중 B 의 값이 u 인 비율

발견 : 저장된 물건들의 포인터만 센다. 정답은 필요 없다.
확인 : 정답을 아는 예제가 조금 있으면, 참고해서 맞힌 수가 늘지 않는 관계는 끈다.
       (연관된 데이터로 배운 평면은 이미 관계를 흡수하고 있어, 또 참고하면 같은 근거를 두 번 센다)
참고 : A 평면만 보고 확신이 `sure` 보다 낮을 때, B 평면에서 본 것을 매트릭스로 옮겨 와 곱한다.
"""

from itertools import combinations

import numpy as np


def strength(C):
    """두 특성의 연관 세기 (Cramer's V, 우연히 생기는 만큼은 뺀 값). 0 = 무관, 1 = 완전히 같이 움직임."""
    C = C[C.sum(1) > 0][:, C.sum(0) > 0]
    n, (r, c) = C.sum(), C.shape
    if min(r, c) < 2:
        return 0.0
    E = np.outer(C.sum(1), C.sum(0)) / n
    phi2 = max(0.0, ((C - E) ** 2 / E).sum() / n - (r - 1) * (c - 1) / (n - 1))
    r, c = r - (r - 1) ** 2 / (n - 1), c - (c - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / (min(r, c) - 1)))


class Relations:
    def __init__(self, planes, min_strength=0.2, sure=0.9):
        self.planes = planes
        self.min_strength = min_strength
        self.sure = sure
        self.links = {}      # (A, B) -> 매트릭스 [값A, 값B], 행의 합 = 1
        self.strengths = {}  # (A, B) -> 연관 세기 (만들지 않은 쌍도 기록)

    def discover(self, objects):
        """ObjectMemory 에 저장된 물건들을 훑어 관계 특성을 만든다."""
        self.links, self.strengths = {}, {}
        P = self.planes.planes
        for a, b in combinations(range(len(P)), 2):
            C = np.zeros((len(P[a].labels), len(P[b].labels)))
            for ptr in objects.pointer.values():
                if a in ptr and b in ptr:
                    C[ptr[a], ptr[b]] += 1
            if C.sum() < 2:
                continue
            self.strengths[a, b] = s = strength(C)
            if s >= self.min_strength:
                for k, M in (((a, b), C), ((b, a), C.T)):
                    M = M + 0.5                       # 한 번도 못 본 조합도 0 으로 단정하지 않는다
                    self.links[k] = M / M.sum(1, keepdims=True)

    def check(self, k, X, y):
        """정답 y(값 번호)를 아는 예제로 평면 k 의 관계를 하나씩 시험해, 도움이 안 되면 끈다."""
        mine = [key for key in self.links if key[0] == k]
        saved = {key: self.links.pop(key) for key in mine}
        base = (self.answer(k, X, "never")[0] == y).sum()
        for key in mine:
            self.links[key] = saved[key]
            if (self.answer(k, X)[0] == y).sum() <= base:
                saved.pop(key)
            del self.links[key]
        self.links.update(saved)

    def _loglik(self, k, X):
        """평면 k 에서 본 위치가 각 값 점에서 나왔을 로그 가능도 [물건, 값]"""
        p = self.planes.planes[k]
        L = -p.distances(X) / (2 * p.spread)
        return L - L.max(1, keepdims=True)

    def answer(self, k, X, consult="unsure"):
        """평면 k 의 값 번호와 참고 여부. consult: never / unsure(애매할 때만) / always"""
        L = self._loglik(k, np.atleast_2d(X))
        prob = np.exp(L) / np.exp(L).sum(1, keepdims=True)
        ask = {"never": np.zeros(len(L), bool), "always": np.ones(len(L), bool),
               "unsure": prob.max(1) < self.sure}[consult]
        total = L.copy()
        for (a, b), M in self.links.items():
            if a == k:
                total += np.log(np.exp(self._loglik(b, np.atleast_2d(X))) @ M.T + 1e-300)
        return np.where(ask, total.argmax(1), L.argmax(1)), ask

    def predict(self, q, x, consult="unsure"):
        k = self.planes.route(q)
        if k is None:
            return None
        return self.planes.planes[k].labels[int(self.answer(k, x, consult)[0][0])]
