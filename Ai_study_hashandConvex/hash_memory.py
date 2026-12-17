"""Superposed key-value memories that can tell whether a key was ever stored.

Every method stores v_i bound to k_i in one matrix per memory:

    write:  W_m += k_i v_i^T
    read:   o_m  = q^T W_m

They differ only in the extra statistic kept next to W_m, which is used to
(1) choose the memory to read and (2) decide "this key was never stored".

    softmax      keeps every pair (upper bound, storage grows with N)
    single       one big matrix, no extra statistic (equal storage to `hash`)
    mean         sum of keys
    moment       sum + second moment of keys (inspired by the MERLIN abstract,
                 NOT a reproduction of that paper)
    leverage     `moment` plus a whitened score, q^T (M + lam I)^-1 q
    bloom        a plain sum of long hash codes (Bloom-filter-like sketch)
    linear_sig   ablation of `hash`: the signature is a linear map of the key
    hash         OURS: a short hash signature bound to the key like a value
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

METHODS = ("softmax", "single", "mean", "moment", "leverage", "bloom", "linear_sig", "hash")


def hash_signature(k, p1, p2):
    """+-1 code of a key, from fixed random projections p1, p2: [d_sig, d_k].

    The product of two projections is an even function of k, so the signature is
    uncorrelated with the (odd) binding weight k.q of unrelated keys.
    """
    x = (k @ p1.T) * (k @ p2.T) * k.shape[-1]
    soft = torch.tanh(x)
    hard = torch.where(x >= 0, 1.0, -1.0).to(x.dtype)
    return soft + (hard - soft).detach()  # straight-through gradient


class AssocMemory(nn.Module):
    def __init__(self, method, d_k=64, d_v=64, n_mem=4, d_sig=32):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}")
        self.method, self.d_v, self.d_sig = method, d_v, d_sig
        self.n_mem = n_mem
        self.d_k = d_k
        if method == "softmax":
            self.n_mem = 1
            self.log_temp = nn.Parameter(torch.tensor(2.5))
        if method == "single":
            # Same number of stored floats as `hash` with n_mem memories.
            self.n_mem = 1
            self.d_k = n_mem * d_k * (d_v + d_sig) // d_v
        if method == "leverage":
            self.log_lam = nn.Parameter(torch.tensor(-2.0))

        n_code = {"hash": d_sig, "linear_sig": d_sig, "bloom": d_k * d_sig}.get(method, 0)
        if n_code:
            # Fixed random projections: the hash is never trained.
            self.register_buffer("p1", F.normalize(torch.randn(n_code, d_k), dim=-1))
            self.register_buffer("p2", F.normalize(torch.randn(n_code, d_k), dim=-1))

        n_feat = 2 + {"softmax": 1, "single": 0, "mean": 1, "moment": 3, "leverage": 4}.get(method, 1)
        self.score = nn.Sequential(nn.Linear(n_feat, 32), nn.GELU(), nn.Linear(32, 1))
        self.present_scale = nn.Parameter(torch.tensor(1.0))
        self.present_bias = nn.Parameter(torch.tensor(0.0))

    # -- signature ---------------------------------------------------------
    def signature(self, k):
        if self.method == "linear_sig":
            return k @ self.p1.T * self.d_k**0.5
        return hash_signature(k, self.p1, self.p2)

    # -- state -------------------------------------------------------------
    def init_state(self, batch, device=None):
        z = lambda *s: torch.zeros(batch, self.n_mem, *s, device=device)
        state = {"n": z()}
        if self.method == "softmax":
            state["k"] = torch.zeros(batch, 0, self.d_k, device=device)
            state["v"] = torch.zeros(batch, 0, self.d_v, device=device)
            return state
        state["W"] = z(self.d_k, self.d_v)
        if self.method in ("mean", "moment", "leverage"):
            state["m1"] = z(self.d_k)
        if self.method in ("moment", "leverage"):
            state["m2"] = z(self.d_k, self.d_k)
        if self.method in ("hash", "linear_sig"):
            state["S"] = z(self.d_k, self.d_sig)
        if self.method == "bloom":
            state["B"] = z(self.d_k * self.d_sig)
        return state

    def storage(self, n_items):
        """Floats kept per sequence (the symmetric second moment counts once)."""
        dk, dv, ds = self.d_k, self.d_v, self.d_sig
        if self.method == "softmax":
            return n_items * (dk + dv)
        extra = {"mean": dk, "moment": dk + dk * (dk + 1) // 2, "leverage": dk + dk * (dk + 1) // 2}
        extra.update(dict.fromkeys(("bloom", "linear_sig", "hash"), dk * ds))
        return self.n_mem * (dk * dv + extra.get(self.method, 0))

    def write(self, state, k, v, mem):
        """Add pairs. k: [B,N,d_k], v: [B,N,d_v], mem: [N] memory index of each pair.

        Purely additive, so writing one pair at a time gives the same state.
        """
        state = dict(state)
        if self.n_mem == 1:
            mem = torch.zeros_like(mem)
        gate = F.one_hot(mem, self.n_mem).to(k.dtype)  # [N,M]
        state["n"] = state["n"] + gate.sum(0)
        if self.method == "softmax":
            state["k"] = torch.cat([state["k"], k], 1)
            state["v"] = torch.cat([state["v"], v], 1)
            return state
        gk = torch.einsum("nm,bni->bmni", gate, k)
        bind = lambda x: torch.einsum("bmni,bnj->bmij", gk, x)
        state["W"] = state["W"] + bind(v)
        if "m1" in state:
            state["m1"] = state["m1"] + gk.sum(2)
        if "m2" in state:
            state["m2"] = state["m2"] + bind(k)
        if "S" in state:
            state["S"] = state["S"] + bind(self.signature(k))
        if "B" in state:
            state["B"] = state["B"] + torch.einsum("nm,bnd->bmd", gate, self.signature(k))
        return state

    # -- read --------------------------------------------------------------
    def evidence(self, state, q):
        """Method-specific features [B,Q,M,F], each scaled to be O(1)."""
        n = state["n"].clamp(min=1)[:, None]  # [B,1,M]
        if self.method in ("mean", "moment", "leverage"):
            a1 = torch.einsum("bqi,bmi->bqm", q, state["m1"])
            feats = [a1 / n.sqrt() * self.d_k**0.5]
            if "m2" in state:
                a2 = torch.einsum("bqi,bmij,bqj->bqm", q, state["m2"], q)
                var = (a2 / n - (a1 / n) ** 2).clamp(min=0)
                feats += [a2, var * self.d_k]
            if self.method == "leverage":
                lam = self.log_lam.exp()
                eye = torch.eye(self.d_k, device=q.device)
                sol = torch.linalg.solve(state["m2"] + lam * eye, q.transpose(1, 2)[:, None])
                feats.append(1 - lam * torch.einsum("bqi,bmiq->bqm", q, sol))
            return torch.stack(feats, -1)
        if "S" in state:
            sig = torch.einsum("bqi,bmij->bqmj", q, state["S"])
            return (sig * self.signature(q)[:, :, None]).mean(-1, keepdim=True)
        if "B" in state:
            s = self.signature(q)
            return (torch.einsum("bqd,bmd->bqm", s, state["B"]) / s.shape[-1])[..., None]
        return None

    def read(self, state, q):
        """q: [B,Q,d_k] -> value [B,Q,d_v], presence logit [B,Q], weights [B,Q,M]."""
        if self.method == "softmax":
            sim = q @ state["k"].transpose(1, 2)
            o = ((sim * self.log_temp.exp()).softmax(-1) @ state["v"])[:, :, None]
            extra = sim.max(-1).values[..., None, None]
        else:
            o = torch.einsum("bqi,bmij->bqmj", q, state["W"])
            extra = self.evidence(state, q)
        log_n = (state["n"].clamp(min=1).log() / 6)[:, None].expand(o.shape[:3])
        feats = [o.norm(dim=-1)[..., None], log_n[..., None]]
        if extra is not None:
            feats.append(extra)
        e = self.score(torch.cat(feats, -1)).squeeze(-1)  # [B,Q,M]
        weights = e.softmax(-1)
        value = torch.einsum("bqm,bqmj->bqj", weights, o)
        present = self.present_scale * e.logsumexp(-1) + self.present_bias
        return value, present, weights


class RecallModel(nn.Module):
    """Encodes two-part keys, stores the pairs, answers queries or says "absent"."""

    def __init__(self, method, n_a=64, n_b=64, n_val=256, d_emb=128, d_k=64, d_v=64,
                 n_mem=4, d_sig=32, encoder="linear"):
        super().__init__()
        self.memory = AssocMemory(method, d_k, d_v, n_mem, d_sig)
        self.n_split = n_mem
        dk = self.memory.d_k
        self.emb_a = nn.Embedding(n_a, d_emb)
        self.emb_b = nn.Embedding(n_b, d_emb)
        if encoder == "linear":  # like the key projection of ordinary attention
            self.to_key = nn.Linear(2 * d_emb, dk, bias=False)
        elif encoder == "mlp":
            self.to_key = nn.Sequential(nn.Linear(2 * d_emb, 256), nn.GELU(), nn.Linear(256, dk))
        else:
            raise ValueError(f"unknown encoder {encoder!r}")
        self.emb_v = nn.Embedding(n_val, d_v)
        self.log_scale = nn.Parameter(torch.tensor(2.5))

    def key(self, a, b):
        return F.normalize(self.to_key(torch.cat([self.emb_a(a), self.emb_b(b)], -1)), dim=-1)

    def forward(self, a, b, val, qa, qb):
        codebook = F.normalize(self.emb_v.weight, dim=-1)
        n = a.shape[1]
        # Consecutive segments go to separate memories.
        mem = torch.arange(n, device=a.device) * self.n_split // n
        state = self.memory.init_state(a.shape[0], a.device)
        state = self.memory.write(state, self.key(a, b), codebook[val], mem)
        value, present, weights = self.memory.read(state, self.key(qa, qb))
        return value @ codebook.T * self.log_scale.exp(), present, weights
