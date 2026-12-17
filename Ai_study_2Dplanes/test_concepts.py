import numpy as np
from concepts import Concepts
from object_memory import ObjectMemory
from plane_memory import PlaneMemory
from test_plane_memory import teach
from world import World


def setup(relation, V=4):
    w, r = World(n_values=V, relation=relation), np.random.default_rng(1)
    m = PlaneMemory(start_sheets=2)
    for f in range(3):
        teach(m, w.ask(f, 800, r))
    o, (X, _) = ObjectMemory(m), w.objects(1500, r)
    for i, x in enumerate(X):
        o.store(i, x)
    c = Concepts(m)
    c.discover(o)
    return w, r, m, c


def test_a_concept_plane_appears_only_for_the_related_pair():
    w, r, m, c = setup(0.9)
    assert [cp.pair for cp in c.made] == [(0, 1)]
    assert setup(0.0)[3].made == []


def test_concepts_are_the_frequent_combinations():
    w, r, m, c = setup(0.9)
    want = {(v, w.V + int(w.partner[v])) for v in range(w.V)}
    assert set(c.made[0].labels) == want
    assert c.made[0].points.shape == (w.V, 2 * m.planes[0].n_sheets)


def test_typical_objects_are_recognized_and_most_exceptions_are_flagged():
    w, r, m, c = setup(0.9)
    cp = c.made[0]
    X, v = w.objects(2000, r)
    typical = v[:, 1] == w.partner[v[:, 0]]
    got, far, _ = c.read(cp, X)
    right = np.array([cp.labels[g] == (a, w.V + b) for g, a, b in zip(got, v[:, 0], v[:, 1])])
    assert right[typical & ~far].mean() > 0.95
    assert far[~typical].mean() > far[typical].mean() + 0.3


def test_confident_answers_are_not_changed():
    w, r, m, c = setup(0.9)
    X, _ = w.objects(500, r)
    alone, _ = c.answer(0, X, "never")
    mixed, asked = c.answer(0, X)
    assert np.array_equal(alone[~asked], mixed[~asked])
