import numpy as np
from plane_memory import PlaneMemory
from world import World


def teach(m, data):
    for q, x, y in zip(*data):
        m.learn(q, x, int(y))
    m.finish()


def acc(m, data):
    return np.mean([m.predict(q, x) == y for q, x, y in zip(*data)])


def test_new_feature_makes_exactly_one_new_plane():
    w, r, m = World(), np.random.default_rng(1), PlaneMemory()
    for f in range(w.F):
        teach(m, w.ask(f, 300, r))
        assert len(m.planes) == f + 1


def test_learning_a_new_feature_does_not_touch_old_planes():
    w, r, m = World(), np.random.default_rng(1), PlaneMemory()
    teach(m, w.ask(0, 500, r))
    before = m.planes[0].protos.copy(), m.planes[0].B.copy()
    teach(m, w.ask(1, 500, r))
    assert np.array_equal(before[0], m.planes[0].protos)
    assert np.allclose(before[1], m.planes[0].B)


def test_plane_is_really_two_dimensional_and_learns():
    w, r, m = World(), np.random.default_rng(1), PlaneMemory()
    teach(m, w.ask(0, 1000, r))
    assert m.planes[0].points.shape == (4, 2)
    assert acc(m, w.ask(0, 500, r)) > 0.9


def test_unknown_question_returns_none():
    w, r, m = World(), np.random.default_rng(1), PlaneMemory()
    teach(m, w.ask(0, 200, r))
    q, x, _ = w.ask(3, 50, r)
    assert np.mean([m.predict(a, b) is None for a, b in zip(q, x)]) > 0.9


def test_correct_point_moves_closer_and_wrong_point_moves_away():
    m = PlaneMemory(layout="full", lr_min=0.1, repel=1.0)
    q = np.ones(4)
    for _ in range(30):
        m.learn(q, np.array([0.0, 0.0]), "a")
        m.learn(q, np.array([1.0, 0.0]), "b")
    p, x = m.planes[0], np.array([0.8, 0.0])
    d0 = np.linalg.norm(p.protos - x, axis=1)
    m.learn(q, x, "a")   # b 에 더 가깝지만 정답은 a
    d1 = np.linalg.norm(p.protos - x, axis=1)
    assert d1[0] < d0[0] and d1[1] > d0[1]


def test_fixed_layout_keeps_old_seats_when_values_and_sheets_are_added():
    w, r = World(n_values=8), np.random.default_rng(1)
    m = PlaneMemory(layout="fixed", start_sheets=2)
    teach(m, w.ask(0, 1000, r, [0, 1, 2, 3]))
    p = m.planes[0]
    seats, points = p.seats.copy(), p.points.copy()
    teach(m, w.ask(0, 2000, r))
    p.n_sheets = 3
    p.refresh()
    assert p.seats.shape == (8, 6)
    assert np.array_equal(p.seats[:4, :4], seats)
    assert np.abs(p.points[:4, :4] - points).max() < 0.1


def test_fixed_layout_does_not_put_two_values_on_one_seat():
    w, r = World(n_values=8), np.random.default_rng(1)
    m = PlaneMemory(layout="fixed")
    teach(m, w.ask(0, 2000, r))
    s = m.planes[0].seats
    d = np.linalg.norm(s[:, None] - s[None], axis=-1) + 9 * np.eye(8)
    assert d.min() > 0.5
