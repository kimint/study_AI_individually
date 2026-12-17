"""합성 세계: 물건은 여러 특성(색, 모양, ...)의 값을 동시에 갖고, 하나의 벡터로 섞여서 보인다.

질문 q = "색이 뭐야?" 같은 문장 벡터 흉내 (같은 질문도 표현마다 조금씩 다르다)
대상 x = 물건 벡터. 모든 특성값이 더해져 있고 잡음이 있다.
    entangled=True 이면 무작위 비선형 신경망을 통과시켜 특성들을 뒤엉키게 한다.
"""

import numpy as np

NAMES = [
    ("색", ["빨강", "파랑", "노랑", "초록"]),
    ("모양", ["원", "세모", "네모", "별"]),
    ("크기", ["아주작음", "작음", "큼", "아주큼"]),
    ("재질", ["나무", "금속", "유리", "천"]),
    ("맛", ["단맛", "짠맛", "신맛", "쓴맛"]),
]


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


class World:
    def __init__(self, n_features=5, n_values=4, d_x=64, d_q=32, noise=0.1,
                 q_noise=0.5, entangled=False, seed=0, relation=0.0):
        r = np.random.default_rng(seed)
        self.F, self.V, self.noise, self.q_noise = n_features, n_values, noise, q_noise
        self.d_q = d_q
        self.questions = unit(r.normal(size=(n_features, d_q)))
        self.values = unit(r.normal(size=(n_features, n_values, d_x)))
        self.entangled = entangled
        self.relation = relation                  # 이 확률로 특성 1 의 값이 특성 0 의 값에 따라 정해진다
        self.partner = np.random.default_rng(seed + 999).permutation(n_values)
        self.W1 = r.normal(size=(d_x, 256)) * 2.0
        self.b1 = r.uniform(-1, 1, size=256)
        self.W2 = r.normal(size=(256, d_x)) / 16

    def objects(self, n, rng, fade=1.0):
        """fade < 1 이면 특성 0 이 흐릿하게 보인다 (예: 어두워서 색이 잘 안 보임)."""
        v = rng.integers(self.V, size=(n, self.F))
        if self.relation:
            tied = rng.random(n) < self.relation
            v[tied, 1] = self.partner[v[tied, 0]]
        parts = self.values[np.arange(self.F), v]
        parts[:, 0] *= fade
        x = parts.sum(1)
        x = x + self.noise * rng.normal(size=x.shape)
        if self.entangled:
            x = np.tanh(x @ self.W1 + self.b1) @ self.W2
        return x, v

    def ask(self, feature, n, rng, values=None):
        """특성 하나에 대한 (질문, 대상, 정답) n개. 정답 번호는 특성끼리 겹치지 않는다."""
        x, v = self.objects(n, rng)
        y = v[:, feature]
        if values is not None:
            keep = np.isin(y, values)
            x, y = x[keep], y[keep]
        q = self.questions[feature] + self.q_noise * unit(rng.normal(size=(len(x), self.d_q)))
        return q, x, feature * self.V + y
