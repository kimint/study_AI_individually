import pytest
import torch
import torch.nn.functional as F

from hash_memory import METHODS, AssocMemory, RecallModel
from task import RecallTask
from train import auc, best_overall


def unit(*shape):
    return F.normalize(torch.randn(*shape), dim=-1)


@pytest.mark.parametrize("method", METHODS)
def test_one_by_one_writes_equal_batch_write(method):
    torch.manual_seed(0)
    mem = AssocMemory(method, d_k=16, d_v=8, n_mem=2, d_sig=8)
    k, v = unit(3, 10, mem.d_k), unit(3, 10, 8)
    seg = torch.arange(10) * 2 // 10
    whole = mem.write(mem.init_state(3), k, v, seg)
    step = mem.init_state(3)
    for i in range(10):
        step = mem.write(step, k[:, i : i + 1], v[:, i : i + 1], seg[i : i + 1])
    assert whole.keys() == step.keys()
    for name in whole:
        assert torch.allclose(whole[name], step[name], atol=1e-5), name


def test_orthogonal_keys_are_recalled_exactly():
    mem = AssocMemory("hash", d_k=16, d_v=8, n_mem=1, d_sig=8)
    k, v = torch.eye(16)[None], unit(1, 16, 8)
    state = mem.write(mem.init_state(1), k, v, torch.zeros(16, dtype=torch.long))
    value, _, _ = mem.read(state, k)
    assert torch.allclose(value, v, atol=1e-5)
    assert torch.allclose(mem.evidence(state, k), torch.ones(1, 16, 1, 1), atol=1e-5)


def test_hash_separates_stored_from_absent_without_training():
    torch.manual_seed(0)
    mem = AssocMemory("hash", d_k=64, d_v=64, n_mem=1, d_sig=32)
    k = unit(1, 64, 64)
    state = mem.write(mem.init_state(1), k, unit(1, 64, 64), torch.zeros(64, dtype=torch.long))
    stored = mem.evidence(state, k).flatten()
    absent = mem.evidence(state, unit(1, 500, 64)).flatten()
    assert auc(stored, absent) > 0.95


def test_hash_signature_is_even_and_binary():
    mem = AssocMemory("hash", d_k=16, d_v=8)
    k = unit(5, 16)
    assert torch.equal(mem.signature(k), mem.signature(-k))
    assert torch.allclose(mem.signature(k).abs(), torch.ones(5, 32))


def test_storage_matches_state_size():
    for method in ("single", "mean", "bloom", "linear_sig", "hash"):
        mem = AssocMemory(method)
        floats = sum(t.numel() for name, t in mem.init_state(1).items() if name != "n")
        assert floats == mem.storage(100), method
    assert AssocMemory("single").storage(1) == AssocMemory("hash").storage(1)


@pytest.mark.parametrize("n_items", [64, 512])
@pytest.mark.parametrize("split", ["train", "test"])
def test_task_labels(n_items, split):
    task = RecallTask()
    b = task.batch(4, n_items, 64, split)
    pool = set(task.keys[split].tolist())
    for i in range(4):
        pairs = list(zip(b["a"][i].tolist(), b["b"][i].tolist()))
        table = dict(zip(pairs, b["val"][i].tolist()))
        assert len(table) == n_items
        query = list(zip(b["qa"][i].tolist(), b["qb"][i].tolist()))
        for q, t in zip(query[: b["half"]], b["target"][i].tolist()):
            assert table[q] == t
        for q in query[b["half"]:]:
            assert q not in table
            assert q[0] in b["a"][i] and q[1] in b["b"][i]
            assert q[0] * 64 + q[1] in pool


def test_train_and_test_keys_are_disjoint():
    task = RecallTask()
    assert not set(task.keys["train"].tolist()) & set(task.keys["test"].tolist())


@pytest.mark.parametrize("encoder", ["linear", "mlp"])
@pytest.mark.parametrize("method", METHODS)
def test_gradients_reach_the_key_encoder(method, encoder):
    b = RecallTask().batch(2, 64, 16)
    model = RecallModel(method, encoder=encoder)
    logits, present, weights = model(b["a"], b["b"], b["val"], b["qa"], b["qb"])
    assert logits.shape == (2, 16, 256) and present.shape == (2, 16)
    assert torch.allclose(weights.sum(-1), torch.ones(2, 16), atol=1e-5)
    (logits.square().mean() + present.square().mean()).backward()
    for p in model.to_key.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_auc():
    assert auc(torch.tensor([2.0, 3.0]), torch.tensor([0.0, 1.0])) == 1
    assert auc(torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0])) == 0.5


def test_best_overall():
    yes = torch.tensor([True, True])
    assert best_overall(yes, torch.tensor([2.0, 3.0]), torch.tensor([0.0, 1.0])) == 1
    assert best_overall(~yes, torch.tensor([2.0, 3.0]), torch.tensor([0.0, 1.0])) == 0.5
    assert best_overall(yes, torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0])) == 0.5
    half = torch.tensor([True, False])
    assert best_overall(half, torch.tensor([3.0, 2.0]), torch.tensor([0.0, 1.0])) == 0.75
