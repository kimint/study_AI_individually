"""A small language model whose attention is replaced by fixed-size memories.

Each head splits the text into segments and compresses each one into

    W_m = sum_i g_i k_i v_i^T        (g_i: learned write gate)

A token reads W_m^T q from every segment seen so far and mixes the results.

    softmax     ordinary attention (upper bound, storage grows with the text)
    single      one state per head, enlarged to the same storage as `hash`
    merlin      segments mixed with Eq. 7-9 of arXiv 2610.37645, on a plain gated
                linear-attention state instead of Gated DeltaNet / Mamba-2
    merlin_sig  the same, and its scores are also passed on to the next layer,
                so it gets the same chance as `hash` to notice a missing key
    hash        OURS: sum_i g_i (q.k_i) <s(q), s(k_i)>, from a hash signature s
                bound to the key in the state, mixes the segments and is passed on

`hash` uses its score twice. The ablations remove one use each, nothing else:

    hash_route   the score mixes the segments but is not passed on
    hash_signal  the score is passed on but segments are simply added up

Finished segments are read from their state. Inside the current segment, training
uses token-by-token similarities because that is fast on a GPU; test_lm.py checks
that the result equals updating the fixed-size state one token at a time.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from hash_memory import hash_signature

LM_METHODS = ("softmax", "single", "merlin", "merlin_sig", "hash")
ABLATIONS = ("hash_route", "hash_signal")


class MemoryAttention(nn.Module):
    def __init__(self, method, d=256, heads=4, d_k=32, d_v=32, d_sig=16, d_r=32, segment=192, n_seg=5):
        super().__init__()
        if method not in LM_METHODS + ABLATIONS:
            raise ValueError(f"unknown method {method!r}")
        self.method, self.heads, self.segment, self.n_seg = method, heads, segment, n_seg
        if method == "softmax":
            d_k = d_v = d // heads
        if method == "single":
            d_k = n_seg * d_k * (d_v + d_sig) // d_v
            self.segment, self.n_seg = segment * n_seg, 1
        self.d_k, self.d_v, self.d_sig, self.d_r = d_k, d_v, d_sig, d_r
        self.q = nn.Linear(d, heads * d_k, bias=False)
        self.k = nn.Linear(d, heads * d_k, bias=False)
        self.v = nn.Linear(d, heads * d_v, bias=False)
        self.out = nn.Linear(heads * d_v, d, bias=False)
        # Start with "same content, same key". The two are free to separate later.
        # Without this the memories take thousands of steps to start learning.
        self.q.weight.data.copy_(self.k.weight.data)
        if method == "softmax":
            return
        self.write_gate = nn.Linear(d, heads)
        if method.startswith("merlin"):
            self.q_r = nn.Linear(d, heads * d_r, bias=False)
            self.k_r = nn.Linear(d, heads * d_r, bias=False)
            self.q_r.weight.data.copy_(self.k_r.weight.data)
            self.gamma = nn.Linear(d, heads)
            self.tau = nn.Parameter(torch.ones(2, heads, 1, 1))
        if method.startswith("hash"):
            self.register_buffer("p1", F.normalize(torch.randn(d_sig, d_k), dim=-1))
            self.register_buffer("p2", F.normalize(torch.randn(d_sig, d_k), dim=-1))
            self.tau = nn.Parameter(torch.full((heads, 1, 1), 4.0))
        n_feat = {"single": 1, "merlin": 0, "merlin_sig": 3, "hash": 2, "hash_route": 1, "hash_signal": 2}[method]
        self.evidence = nn.Linear(heads * n_feat, d, bias=False) if n_feat else None

    def storage(self, length):
        """Floats kept per layer after reading `length` tokens."""
        if self.method == "softmax":
            return length * self.heads * (self.d_k + self.d_v)
        extra = self.d_k * self.d_sig if self.method.startswith("hash") else 0
        if self.method.startswith("merlin"):
            extra = self.d_r + self.d_r * (self.d_r + 1) // 2
        return self.heads * self.n_seg * (self.d_k * self.d_v + extra)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)  # [B,H,T,d]

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))
        if self.method == "softmax":
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.out(o.transpose(1, 2).flatten(2))
        if T > self.segment * self.n_seg:
            raise ValueError(f"text of {T} tokens does not fit {self.n_seg} segments of {self.segment}")

        S = self.segment
        M = -(-T // S)
        pos = torch.arange(T, device=x.device)
        current = F.one_hot(pos // S, M).bool()  # [T,M]: the segment a token is in
        visible = pos[:, None] // S >= torch.arange(M, device=x.device)
        causal = torch.ones(S, S, dtype=torch.bool, device=x.device).tril()
        cut = lambda a: F.pad(a, (0, 0, 0, M * S - T)).unflatten(2, (M, S))  # [B,H,M,S,d]
        # Takes the running value inside the current segment, the final one elsewhere.
        pick = lambda full, local: torch.where(current, local.flatten(2, 3)[:, :, :T, None], full)

        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        gate = torch.sigmoid(self.write_gate(x)).transpose(1, 2)[..., None]  # [B,H,T,1]
        gk = cut(gate * k).transpose(-1, -2)  # [B,H,M,d_k,S]
        sim = (cut(q) @ gk) * causal  # [B,H,M,S,S]
        read_full = torch.einsum("bhti,bhmij->bhtmj", q, gk @ cut(v))
        read_local = (sim @ cut(v)).flatten(2, 3)[:, :, :T, None]
        read = torch.where(current[..., None], read_local, read_full)  # [B,H,T,M,d_v]

        feats = []
        route = lambda r, tau: (r * tau).masked_fill(~visible, -torch.inf).softmax(-1)
        best = lambda r: r.masked_fill(~visible, -torch.inf).amax(-1)
        if self.method == "single":
            mix = torch.ones_like(read[..., 0])
        elif self.method.startswith("hash"):
            sq, sk = hash_signature(q, self.p1, self.p2), hash_signature(k, self.p1, self.p2)
            full = (torch.einsum("bhti,bhmij->bhtmj", q, gk @ cut(sk)) * sq[:, :, :, None]).sum(-1)
            local = (sim * (cut(sq) @ cut(sk).transpose(-1, -2))).sum(-1)
            score = pick(full, local) / self.d_sig
            mix = visible.to(score.dtype).expand_as(score) if self.method == "hash_signal" else route(score, self.tau)
            if self.method != "hash_route":
                feats.append(best(score))
        else:
            q_r, k_r = self.split(self.q_r(x)) / self.d_r**0.5, self.split(self.k_r(x))
            kc = cut(k_r)
            count = pos % S + 1
            full1 = q_r @ kc.mean(3).transpose(-1, -2)
            full2 = torch.einsum("bhtmj,bhtj->bhtm", torch.einsum("bhti,bhmij->bhtmj", q_r, kc.transpose(-1, -2) @ kc / S), q_r)
            s = (cut(q_r) @ kc.transpose(-1, -2)) * causal
            n = F.pad(count, (0, M * S - T), value=1).view(M, S)
            mean = pick(full1, s.sum(-1) / n)
            var = pick(full2, s.square().sum(-1) / n) - mean.square()
            gamma = torch.sigmoid(self.gamma(x)).transpose(1, 2)[..., None]
            mix = gamma * route(mean, self.tau[0]) + (1 - gamma) * route(var, self.tau[1])
            if self.method == "merlin_sig":
                feats += [best(mean), best(var)]

        o = (mix[..., None] * read).sum(3)
        norm = o.float().norm(dim=-1, keepdim=True)
        o = o / (norm / self.d_v**0.5 + 1e-3)
        y = self.out(o.transpose(1, 2).flatten(2).to(x.dtype))
        if self.evidence is not None:
            feats.append((norm[..., 0] + 1e-3).log())
            f = torch.stack([a.float() for a in feats], -1)
            f = f.sign() * f.abs().log1p()
            y = y + self.evidence(f.transpose(1, 2).flatten(2).to(x.dtype))
        return y


class Block(nn.Module):
    def __init__(self, method, d, heads, kernel=8, dropout=0.1, **kw):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.kernel = kernel
        self.conv = nn.Conv1d(d, d, kernel, groups=d)  # last 8 words, same for every method
        self.attn = MemoryAttention(method, d, heads, **kw)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.pad(self.norm1(x).transpose(1, 2), (self.kernel - 1, 0))
        x = x + self.drop(self.conv(h).transpose(1, 2))
        x = x + self.drop(self.attn(self.norm2(x)))
        return x + self.drop(self.mlp(self.norm3(x)))


class SmallLM(nn.Module):
    def __init__(self, method, vocab, d=256, layers=4, heads=4, **kw):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(method, d, heads, **kw) for _ in range(layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, tokens, at=None):
        """Next-word scores, at every position or only at the positions `at`."""
        x = self.emb(tokens)
        for block in self.blocks:
            x = block(x)
        if at is not None:
            x = x[:, at]
        return self.norm(x) @ self.emb.weight.T
