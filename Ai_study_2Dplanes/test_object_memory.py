import numpy as np
from object_memory import ObjectMemory
from plane_memory import PlaneMemory
from test_plane_memory import teach
from world import World


def setup(features=(0, 1), sheets=4):
    w, r, m = World(), np.random.default_rng(1), PlaneMemory(start_sheets=sheets)
    for f in features:
        teach(m, w.ask(f, 600, r))
    return w, r, m


def test_matrix_has_one_row_per_plane():
    w, r, m = setup()
    o = ObjectMemory(m)
    o.store("a", w.objects(1, r)[0][0])
    assert sorted(o.position["a"]) == [0, 1]
    assert o.position["a"][0].shape == (4, 2)


def test_reading_the_matrix_equals_asking_with_the_original_object():
    w, r, m = setup()
    o, (X, _) = ObjectMemory(m), w.objects(50, r)
    for i, x in enumerate(X):
        o.store(i, x)
        for f in (0, 1):
            want = m.predict(w.questions[f], x)
            assert o.read(i, w.questions[f], "position") == want
            assert o.read(i, w.questions[f], "pointer") == want


def test_new_feature_is_an_empty_row_until_filled():
    w, r, m = setup()
    o, x = ObjectMemory(m), w.objects(1, r)[0][0]
    o.store("a", x)
    old = o.position["a"][0].copy()
    teach(m, w.ask(2, 600, r))
    assert o.read("a", w.questions[2]) is None
    o.store("a", x, only=[2])
    assert o.read("a", w.questions[2]) is not None
    assert np.array_equal(old, o.position["a"][0])


def test_search_finds_exactly_the_objects_that_read_that_way():
    w, r, m = setup()
    o, (X, _) = ObjectMemory(m), w.objects(200, r)
    for i, x in enumerate(X):
        o.store(i, x)
    q0, q1 = w.questions[0], w.questions[1]
    a, b = o.read(0, q0), o.read(0, q1)
    found = o.search([(q0, a), (q1, b)])
    assert 0 in found
    assert found == [i for i in range(200) if o.read(i, q0) == a and o.read(i, q1) == b]
