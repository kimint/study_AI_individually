import numpy as np
import pytest
import torch
import torch.nn.functional as F

from hash_memory import hash_signature
from lm_data import CITY, FIRST, JOB, LAST, THING, FactDocs
from lm_model import ABLATIONS, LM_METHODS, MemoryAttention, SmallLM


@pytest.fixture(scope="module")
def data():
    return FactDocs()


def recurrent_reference(attn, x):
    """Reads the text one token at a time, keeping only the fixed-size state."""
    B, T, _ = x.shape
    H, M = attn.heads, attn.n_seg
    q, k = (F.normalize(attn.split(p(x)), dim=-1) for p in (attn.q, attn.k))
    v, gate = attn.split(attn.v(x)), torch.sigmoid(attn.write_gate(x))
    state = {"W": torch.zeros(B, H, M, attn.d_k, attn.d_v)}
    if attn.method.startswith("hash"):
        state["S"] = torch.zeros(B, H, M, attn.d_k, attn.d_sig)
    if attn.method.startswith("merlin"):
        q_r, k_r = attn.split(attn.q_r(x)) / attn.d_r**0.5, attn.split(attn.k_r(x))
        state["m1"], state["m2"] = torch.zeros(B, H, M, attn.d_r), torch.zeros(B, H, M, attn.d_r, attn.d_r)
    count, ys = torch.zeros(M), []
    for t in range(T):
        m, qt, kt = t // attn.segment, q[:, :, t], k[:, :, t]
        g = gate[:, t, :, None, None]
        state["W"][:, :, m] += g * kt[..., None] * v[:, :, t, None]
        count[m] += 1
        o = torch.einsum("bhi,bhmij->bhmj", qt, state["W"])[:, :, : m + 1]
        feats, mix = [], torch.ones(B, H, 1)
        if attn.method.startswith("hash"):
            sig = lambda z: hash_signature(z, attn.p1, attn.p2)
            state["S"][:, :, m] += g * kt[..., None] * sig(kt)[:, :, None]
            s = torch.einsum("bhi,bhmij,bhj->bhm", qt, state["S"], sig(qt))[:, :, : m + 1] / attn.d_sig
            if attn.method != "hash_signal":
                mix = (s * attn.tau[..., 0]).softmax(-1)
            if attn.method != "hash_route":
                feats.append(s.amax(-1))
        if attn.method.startswith("merlin"):
            kr, qr = k_r[:, :, t], q_r[:, :, t]
            state["m1"][:, :, m] += kr
            state["m2"][:, :, m] += kr[..., None] * kr[:, :, None]
            n = count[: m + 1]
            mean = torch.einsum("bhi,bhmi->bhm", qr, state["m1"])[:, :, : m + 1] / n
            var = torch.einsum("bhi,bhmij,bhj->bhm", qr, state["m2"], qr)[:, :, : m + 1] / n - mean**2
            gamma = torch.sigmoid(attn.gamma(x[:, t]))[..., None]
            mix = gamma * (mean * attn.tau[0, ..., 0]).softmax(-1) + (1 - gamma) * (var * attn.tau[1, ..., 0]).softmax(-1)
            if attn.method == "merlin_sig":
                feats += [mean.amax(-1), var.amax(-1)]
        o = (mix[..., None] * o).sum(2)
        norm = o.norm(dim=-1, keepdim=True)
        y = attn.out((o / (norm / attn.d_v**0.5 + 1e-3)).flatten(1))
        if attn.evidence is not None:
            f = torch.stack([*feats, (norm[..., 0] + 1e-3).log()], -1)
            y = y + attn.evidence((f.sign() * f.abs().log1p()).flatten(1))
        ys.append(y)
    return torch.stack(ys, 1)


@pytest.mark.parametrize("method", [m for m in LM_METHODS + ABLATIONS if m != "softmax"])
def test_fast_version_equals_fixed_size_memory(method):
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    try:
        attn = MemoryAttention(method, d=32, heads=2, d_k=8, d_v=8, d_sig=4, d_r=8, segment=6, n_seg=4)
        x = torch.randn(2, 21, 32)  # ends in the middle of the last segment
        with torch.no_grad():
            assert torch.allclose(attn(x), recurrent_reference(attn, x), atol=1e-5)
    finally:
        torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize("method", LM_METHODS + ABLATIONS)
def test_future_words_do_not_leak(method):
    torch.manual_seed(0)
    model = SmallLM(method, 50, d=32, layers=2, heads=2, d_k=8, d_v=8, d_sig=4, d_r=8, segment=8, n_seg=4).eval()
    a = torch.randint(50, (1, 30))
    b = a.clone()
    b[:, 20:] = torch.randint(50, (1, 10))
    with torch.no_grad():
        assert torch.allclose(model(a)[:, :20], model(b)[:, :20], atol=1e-5)


def test_memories_use_about_the_same_storage():
    size = {m: MemoryAttention(m).storage(960) for m in LM_METHODS + ABLATIONS}
    assert size["single"] == size["hash"] == size["hash_route"] == size["hash_signal"]
    assert 1 <= size["merlin"] / size["hash"] < 1.05
    assert size["softmax"] > 5 * size["hash"]


def test_word_lists_have_no_duplicates():
    for words, n in ((FIRST, 64), (LAST, 64), (CITY, 32), (JOB, 32), (THING, 32)):
        assert len(words) == n and len(set(words)) == n


@pytest.mark.parametrize("split", ["train", "test"])
@pytest.mark.parametrize("n_facts", [16, 96])
def test_answers_follow_from_the_text(data, n_facts, split):
    rng = np.random.default_rng(0)
    for _ in range(10):
        tokens, is_fill, kind = data.sample(n_facts, split, rng)
        assert len(tokens) == data.length and len(is_fill) == data.context
        assert is_fill.sum() == data.context - 6 * n_facts
        facts = tokens[: data.context][~is_fill].reshape(-1, 6)
        verb_of = dict(zip(data.rel[:, 0], data.verb))
        known = {(f[0], f[1], verb_of[f[2]]): f[4] for f in facts}
        assert len(known) == n_facts
        people = {k[:2] for k in known}
        firsts, lasts = {p[0] for p in people}, {p[1] for p in people}
        for q, kd in zip(tokens[data.context:].reshape(-1, 12), kind):
            person, answer = (q[4], q[5]), q[10]
            if kd == 0:
                assert known[(*person, q[6])] == answer
            else:
                assert answer == data.ids["unknown"] and (*person, q[6]) not in known
                assert (person in people) == (kd == 2)
                assert person[0] in firsts and person[1] in lasts
        assert (tokens[data.answer_positions()] == tokens[data.context:].reshape(-1, 12)[:, 10]).all()


def test_names_for_evaluation_are_unseen(data):
    assert not set(data.names["train"]) & set(data.names["test"])
