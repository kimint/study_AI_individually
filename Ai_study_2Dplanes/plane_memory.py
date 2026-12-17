"""특성(feature)마다 2D 평면을 하나씩 갖는 기억 모델. 역전파/손실함수를 쓰지 않는다.

    질문 q ──(가장 가까운 포인터)──> 평면 k ──(대상 x 를 2D 로 투영)──> 가장 가까운 값 점 = 답

학습은 세 가지 동작뿐이다.
    1. 당기기/밀기 : 정답 값의 점은 x 쪽으로, 헷갈린 오답 값의 점은 x 반대쪽으로 움직인다.
    2. 새 점       : 그 평면에 없던 값이면 점을 하나 추가한다.
    3. 새 평면     : 어떤 포인터와도 가깝지 않은 질문이면 평면을 새로 만든다.

값의 점은 원래 공간(D차원)의 위치 `protos` 로 저장하고, 2D 평면은 그 점들로부터 계산한다.
    layout="fixed"  : 새 값은 기존 점들에서 가장 먼 빈 자리에 놓고, 한번 정한 자리는 바꾸지 않는다
    layout="circle" : 값들이 원 위에 고르게 놓이도록 하는 투영 (값이 늘면 모두 다시 배치)
    layout="pca"    : 값들이 가장 넓게 퍼져 보이는 투영
    layout="full"   : 투영하지 않음 (2D 로 줄여서 잃는 양을 재기 위한 비교용)
"""

import numpy as np


class Plane:
    def __init__(self, key, layout="fixed", seed=0):
        self.key = key.copy()          # 이 평면을 가리키는 포인터 (질문 공간)
        self.n_key = 1
        self.layout = layout
        self.labels = []               # 값 이름
        self.protos = np.zeros((0, 0)) # 값의 위치 [V, D]
        self.counts = []
        self.n_sheets = 1              # 이 특성이 쓰는 2D 평면 장수
        self.recent_err = 0.0          # 최근 오답률 (지수이동평균)
        self.since_grow = 0
        self.spread = None             # 정답 점에서 보통 얼마나 떨어지는가 (차원당 분산)
        self.rng = np.random.default_rng(seed)
        self.center = self.B = self.points = None
        self.seats = np.zeros((0, 2))  # layout="fixed" 에서 값마다 정해진 자리 [V, 2*장수]
        self.offset = 0.0

    def add_value(self, label, x):
        self.labels.append(label)
        self.counts.append(1)
        self.protos = x[None].copy() if len(self.labels) == 1 else np.vstack([self.protos, x])
        self.refresh()

    def assign_seats(self):
        """자리 없는 값과 새로 늘어난 장에만 자리를 준다. 이미 있는 숫자는 건드리지 않는다."""
        V, dim = len(self.labels), 2 * self.n_sheets
        if self.seats.shape[1] < dim:      # 장이 늘었으면 새 장의 자리만 덧붙인다
            old, self.seats = self.seats, np.zeros((0, dim))
            for row in old:
                self._seat(row)
        while len(self.seats) < V:
            self._seat(np.zeros(0))

    def _seat(self, prefix):
        ang = 2 * np.pi * self.rng.integers(64, size=(2000, self.n_sheets)) / 64
        cand = np.stack([np.cos(ang), np.sin(ang)], -1).reshape(len(ang), -1)
        cand[:, :len(prefix)] = prefix
        best = 0
        if len(self.seats):
            gap = ((cand[:, None] - self.seats[None]) ** 2).sum(-1).min(1)
            best = int(gap.argmax())
        self.seats = np.vstack([self.seats, cand[best]])

    def refresh(self):
        """값 점들의 현재 위치로 2D 평면(투영 B)을 다시 계산한다. B: [2*장수, D]"""
        self.center = self.protos.mean(0)
        P = self.protos - self.center
        V, D = P.shape
        if self.layout == "fixed":
            self.assign_seats()
            self.offset = self.seats.mean(0)
            G = P @ P.T
            G += (1e-3 * np.trace(G) / V + 1e-12) * np.eye(V)
            self.B = (self.seats - self.offset).T @ np.linalg.solve(G, P)
            self.points = P @ self.B.T + self.offset
            return
        if self.layout == "full":
            self.B = None
            self.points = P
            return
        if V < 2:
            self.B = np.zeros((2, D))
        elif self.layout == "pca":
            self.B = np.linalg.svd(P, full_matrices=False)[2][:2]
        else:
            # 장마다 값의 배치 순서를 다르게 해서, 한 장에서 이웃인 값이 다른 장에서는 떨어지게 한다.
            rng = np.random.default_rng(V)
            rows = []
            for s in range(self.n_sheets):
                order = np.arange(V) if s == 0 else rng.permutation(V)
                ang = 2 * np.pi * order / V
                rows += [np.cos(ang), np.sin(ang)]
            A = np.array(rows)                                  # [2*장수, V]
            G = P @ P.T
            G += 1e-3 * np.trace(G) / V * np.eye(V)
            self.B = A @ np.linalg.solve(G, P)                  # B @ P.T ≈ A
        self.points = P @ self.B.T

    def project(self, X):
        Z = X - self.center
        return Z if self.B is None else Z @ self.B.T + self.offset

    def distances(self, X):
        Z = self.project(np.atleast_2d(X))
        return ((Z[:, None] - self.points[None]) ** 2).sum(-1)


class PlaneMemory:
    def __init__(self, layout="fixed", new_plane_cos=0.6, lr_min=0.002, repel=0.1,
                 max_sheets=1, grow_err=0.05, refresh_every=10, start_sheets=1):
        self.layout = layout
        self.new_plane_cos = new_plane_cos  # 포인터와의 코사인이 이보다 작으면 "처음 보는 특성"
        self.lr_min = lr_min
        self.repel = repel
        self.max_sheets = max_sheets        # 붐비는 특성에 허용할 평면 장수
        self.grow_err = grow_err
        self.refresh_every = refresh_every
        self.start_sheets = start_sheets    # 처음부터 쓸 평면 장수
        self.planes = []
        self.t = 0

    # ---- 찾기 -------------------------------------------------------------
    def route(self, q):
        """질문이 가리키는 평면 번호. 아는 특성이 아니면 None."""
        if not self.planes:
            return None
        K = np.array([p.key / np.linalg.norm(p.key) for p in self.planes])
        cos = K @ (q / np.linalg.norm(q))
        k = int(cos.argmax())
        return k if cos[k] >= self.new_plane_cos else None

    def predict(self, q, x):
        k = self.route(q)
        if k is None:
            return None
        p = self.planes[k]
        return p.labels[int(p.distances(x)[0].argmin())]

    # ---- 배우기 -----------------------------------------------------------
    def learn(self, q, x, label):
        self.t += 1
        k = self.route(q)
        if k is None:
            self.planes.append(Plane(q, self.layout, seed=len(self.planes)))
            k = len(self.planes) - 1
            self.planes[k].n_sheets = self.start_sheets
        p = self.planes[k]
        p.n_key += 1
        p.key += (q - p.key) / p.n_key      # 포인터도 질문들 쪽으로 다가간다

        if label not in p.labels:
            p.add_value(label, x)
            return
        y = p.labels.index(label)

        wrong = False
        if len(p.labels) > 1:
            d = p.distances(x)[0]
            d_y = d[y]
            d[y] = np.inf
            j = int(d.argmin())
            wrong = d[j] < d_y
            s = d_y / p.points.shape[1]
            p.spread = s if p.spread is None else p.spread + 0.01 * (s - p.spread)

        p.counts[y] += 1
        lr = max(1.0 / p.counts[y], self.lr_min)
        p.protos[y] += lr * (x - p.protos[y])                           # 당기기
        if wrong and p.counts[j] > 20:
            p.protos[j] -= self.repel * self.lr_min * (x - p.protos[j]) # 밀기

        p.recent_err += 0.01 * (wrong - p.recent_err)
        p.since_grow += 1
        if (p.n_sheets < self.max_sheets and p.since_grow > 500
                and p.recent_err > self.grow_err):
            p.n_sheets += 1                 # 한 장에 값이 너무 붐비면 평면을 한 장 더 쓴다
            p.since_grow = 0
            p.refresh()
        elif self.t % self.refresh_every == 0:
            p.refresh()

    def finish(self):
        for p in self.planes:
            p.refresh()

    def n_numbers(self):
        """저장한 실수의 개수."""
        return sum(p.key.size + p.protos.size for p in self.planes)
