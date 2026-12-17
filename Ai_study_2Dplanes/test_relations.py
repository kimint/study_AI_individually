import numpy as np
from object_memory import ObjectMemory
from plane_memory import PlaneMemory
from relations import Relations, strength
from test_plane_memory import teach
from world import World


def setup(relation):
    w, r = World(n_values=4, relation=relation), np.random.default_rng(1)
    m = PlaneMemory(start_sheets=2)
    for f in range(3):
        teach(m, w.ask(f, 800, r))
    o, (X, v) = ObjectMemory(m), w.objects(800, r)
    for i, x in enumerate(X):
        o.store(i, x)
    rel = Relations(m)
    rel.discover(o)
    return w, r, m, rel


def test_strength_is_zero_for_independent_and_one_for_identical():
    assert strength(np.full((4, 4), 50.0)) == 0
    assert abs(strength(np.eye(4) * 100) - 1) < 0.01


def test_only_the_really_related_pair_gets_a_new_relation_feature():
    assert set(setup(0.9)[3].links) == {(0, 1), (1, 0)}
    assert setup(0.0)[3].links == {}


def test_without_relations_the_answer_is_the_plane_answer():
    w, r, m, rel = setup(0.0)
    for q, x, _ in zip(*w.ask(0, 100, r)):
        assert rel.predict(q, x) == m.predict(q, x)


def test_confident_answers_are_not_changed():
    w, r, m, rel = setup(0.9)
    X, _ = w.objects(500, r)
    mine, _ = rel.answer(0, X, "never")
    mixed, asked = rel.answer(0, X, "unsure")
    assert np.array_equal(mine[~asked], mixed[~asked])


def test_check_turns_off_a_relation_that_does_not_help():
    w, r, m, rel = setup(0.9)
    X, _ = w.objects(300, r)
    mine, _ = rel.answer(0, X, "never")
    rel.check(0, X, mine)          # 참고하지 않은 답이 전부 정답인 상황
    assert (0, 1) not in rel.links
    assert (1, 0) in rel.links     # 다른 방향은 건드리지 않는다
