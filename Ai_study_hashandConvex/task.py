"""Associative recall with questions whose answer was never stored.

A key has two parts (a, b), like a first and a last name. The context holds N
distinct keys with random values. Half of the queries are stored keys. The other
half are recombinations: `a` and `b` each occur in the context, but never together.
"""

import torch


class RecallTask:
    def __init__(self, n_a=64, n_b=64, n_val=256, held_out=0.2, device="cpu", split_seed=0):
        self.n_a, self.n_b, self.n_val, self.device = n_a, n_b, n_val, device
        total = n_a * n_b
        perm = torch.randperm(total, generator=torch.Generator().manual_seed(split_seed))
        n_test = int(total * held_out)
        # Key combinations used for evaluation never appear in training.
        self.keys = {"test": perm[:n_test].to(device), "train": perm[n_test:].to(device)}

    def batch(self, batch_size, n_items, n_query, split="train"):
        pool, dev = self.keys[split], self.device
        half = n_query // 2
        pick = torch.rand(batch_size, len(pool), device=dev).topk(n_items, -1).indices
        stored = pool[pick]
        val = torch.randint(self.n_val, stored.shape, device=dev)
        row = torch.arange(batch_size, device=dev)[:, None]

        idx = torch.randint(n_items, (batch_size, half), device=dev)
        q_present = stored[row, idx]
        target = val[row, idx]

        has_a = torch.zeros(batch_size, self.n_a, dtype=torch.bool, device=dev)
        has_b = torch.zeros(batch_size, self.n_b, dtype=torch.bool, device=dev)
        has_a[row, stored // self.n_b] = True
        has_b[row, stored % self.n_b] = True
        ok = has_a[:, pool // self.n_b] & has_b[:, pool % self.n_b]
        ok[row, pick] = False
        if (ok.sum(-1) < half).any():
            raise ValueError(f"not enough recombined keys for n_items={n_items}, split={split}")
        noise = torch.rand(ok.shape, device=dev).masked_fill(~ok, -1.0)
        q_absent = pool[noise.topk(half, -1).indices]

        query = torch.cat([q_present, q_absent], 1)
        return {
            "a": stored // self.n_b, "b": stored % self.n_b, "val": val,
            "qa": query // self.n_b, "qb": query % self.n_b,
            "target": target,  # values of the first `half` queries
            "half": half,
        }
