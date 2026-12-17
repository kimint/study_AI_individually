"""물건마다 매트릭스 하나를 저장하는 기억. 원본 벡터 x 는 버린다.

    물건의 매트릭스 = 행(평면)마다 그 평면 위의 위치 (x, y)
    특성 하나가 평면 S 장을 쓰면 그 특성의 칸은 [S, 2] 이다.

한 행에 적는 방법은 두 가지이고, 둘 다 저장해 두고 비교할 수 있게 했다.
    position : 평면 위의 좌표 그대로. 값 사이의 애매한 위치도 남는다.
    pointer  : 가장 가까운 값 점의 번호. 값 점이 움직여도 같은 값을 계속 가리킨다.
"""

import numpy as np


class ObjectMemory:
    def __init__(self, planes):
        self.planes = planes     # PlaneMemory
        self.position = {}       # 이름 -> {평면 번호: [S, 2]}
        self.pointer = {}        # 이름 -> {평면 번호: 값 번호}

    def store(self, name, x, only=None):
        """물건을 모든 평면에 투영해 매트릭스로 저장한다. only: 나중에 생긴 행만 채울 때 쓴다."""
        pos, ptr = self.position.setdefault(name, {}), self.pointer.setdefault(name, {})
        for k in range(len(self.planes.planes)) if only is None else only:
            p = self.planes.planes[k]
            pos[k] = p.project(x).reshape(-1, 2)
            ptr[k] = int(p.distances(x)[0].argmin())

    def read(self, name, q, by="pointer"):
        """질문이 행을 고르고, 그 행의 값을 답한다. 모르는 특성이거나 빈 행이면 None."""
        k = self.planes.route(q)
        if k is None or k not in self.pointer[name]:
            return None
        p = self.planes.planes[k]
        if by == "pointer":
            return p.labels[self.pointer[name][k]]
        z = self.position[name][k].ravel()
        # 저장한 뒤 평면이 늘었으면, 저장 당시 있던 장만으로 비교한다.
        return p.labels[int(((p.points[:, :len(z)] - z) ** 2).sum(1).argmin())]

    def search(self, conditions):
        """거꾸로 찾기: [(질문, 값), ...] 을 모두 만족하는 물건 이름들."""
        want = []
        for q, label in conditions:
            k = self.planes.route(q)
            if k is None or label not in self.planes.planes[k].labels:
                return []
            want.append((k, self.planes.planes[k].labels.index(label)))
        return [n for n, ptr in self.pointer.items() if all(ptr.get(k) == v for k, v in want)]
