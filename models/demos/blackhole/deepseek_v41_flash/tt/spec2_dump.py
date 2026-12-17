# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host store of the DSV41_SPEC2_DUMP measurement (no device code; SpecRunner hands it host tensors).

Per round it keeps the verify block (inputs X [B, n], target draws a [B, n], accept counts m [B], positions base [B], force), the request
sampling parameters of every row, and the top-32 candidates (bf16 values, global token ids) of every verify row's target logits. Per draft
pass it keeps the drafts [B, 5] and the top-32 candidates of the drafter's markov-biased logits for every draft position. Records go to
``<dir>/spec2_<pid>_<chunk>.pt`` (torch.save of the record lists; shapes vary with k) every ``DSV41_SPEC2_DUMP_EVERY`` rounds (default 256), at most ``DSV41_SPEC2_DUMP_MAX`` rounds (default 20000).
tools/spec2_dump_eval.py pairs a round's drafts X[:, 1:] with the previous draft pass of the same row and computes the acceptance of each rule.
"""

import atexit
import os

import numpy as np
import torch

_STORE = None


def store(path):
    """One store per process: the k = 3 and k = 5 runners write into the same record stream (a round's drafts may come from the other runner)."""
    global _STORE
    if _STORE is None:
        _STORE = Spec2Dump(path)
        atexit.register(_STORE.flush)
    return _STORE


def merge_column_topk(col_vals, col_ids, shard, K):
    """Per mesh column c: values / column-local ids [..., R, K] of that column's vocab shard [c * shard, (c + 1) * shard) -> the global top-K
    (values [R, K] fp32 descending, global ids [R, K] int64). Column-local ids may come back as int16 / uint16: masked to 16 bits.
    """
    v = torch.cat([x.float().reshape(-1, K) for x in col_vals], dim=1)
    i = torch.cat([(x.to(torch.int64) & 0xFFFF).reshape(-1, K) + c * shard for c, x in enumerate(col_ids)], dim=1)
    top = torch.topk(v, K, dim=1)
    return top.values, torch.gather(i, 1, top.indices)


def _rows(x, B, fill):
    if x is None:
        return np.full(B, fill, dtype=np.float32)
    if isinstance(x, (list, tuple)):
        return np.asarray([fill if v is None else float(v) for v in x], dtype=np.float32)
    if torch.is_tensor(x):
        return (
            x.reshape(-1).float().numpy().astype(np.float32)
            if x.numel() == B
            else np.full(B, float(x.reshape(-1)[0]), np.float32)
        )
    return np.full(B, float(x), dtype=np.float32)


class Spec2Dump:
    def __init__(self, path):
        self.path = path
        os.makedirs(path, exist_ok=True)
        self.every = int(os.environ.get("DSV41_SPEC2_DUMP_EVERY", "256"))
        self.max = int(os.environ.get("DSV41_SPEC2_DUMP_MAX", "20000"))
        self.rounds, self.chunk, self.seq = 0, 0, 0
        self.ver, self.dra = [], []

    def full(self):
        return self.rounds >= self.max

    def add_verify(self, X, base, force, a, m, cfg, tv, ti):
        if self.full():
            return
        B = X.shape[0]
        c = cfg or {}
        self.ver.append(
            dict(
                seq=self._next(),
                X=X.numpy().astype(np.int64),
                base=base.reshape(-1).numpy().astype(np.int64),
                force=_rows(force, B, -1.0),
                a=a.numpy().astype(np.int64),
                m=m.numpy().astype(np.int64),
                temp=_rows(c.get("temperature"), B, 0.0),
                top_k=_rows(c.get("top_k"), B, 0.0),
                top_p=_rows(c.get("top_p"), B, 1.0),
                tv=tv.numpy().astype(np.float32),
                ti=ti.numpy().astype(np.int64),
            )
        )
        self.rounds += 1
        if len(self.ver) >= self.every or self.full():
            self.flush()

    def add_draft(self, d, dv, di):
        if self.full():
            return
        self.dra.append(
            dict(
                seq=self._next(),
                d=d.numpy().astype(np.int64),
                dv=dv.numpy().astype(np.float32),
                di=di.numpy().astype(np.int64),
            )
        )

    def _next(self):
        self.seq += 1
        return self.seq

    def flush(self):
        if not self.ver and not self.dra:
            return
        torch.save(
            dict(ver=self.ver, dra=self.dra), os.path.join(self.path, f"spec2_{os.getpid()}_{self.chunk:05d}.pt")
        )
        self.chunk += 1
        self.ver, self.dra = [], []
