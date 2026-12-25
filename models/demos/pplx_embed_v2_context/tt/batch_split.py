# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Text batches above MAX_ROWS packed rows (batch x padded length) run as sub-batches of <= MAX_ROWS rows.

Every fast path of the text stack is sized for <= 16,384 rows (residual stream in L1, fused add+RMSNorm prologues,
L1 buffers and matmul blocks); past that the forward falls back to slower DRAM paths (1024x16 44.8 ms but
1024x32 129.5 ms). Documents are independent, so a batch of B rows padded to S is split into the fewest equal-ish
groups of CONTIGUOUS rows with g * S_pad <= MAX_ROWS; each group runs the unchanged forward, and the outputs are
concatenated on device along the batch axis in the original row order (one forward, one trace).

Host side (prepare, untimed): only the features are sliced per group (rows; the sequence and chunk dimensions are
kept as they are, so the two document sets that tests/perf/bench.py alternates get identical group shapes and share one trace shape
key); each group goes through the model's plain prepare. The hook sits AFTER the per-row precise routing: only the
fast rows of a batch are split. Rows longer
than max_seq tokens are never split. No model math on host.

The split inputs are a linked pair (head group, rest) so the model's trace helpers (_walk_inputs / _rebuild, which
recurse into dataclass fields) pin and replay every group's tensors unchanged.

PPLX_BSPLIT=0 disables it; PPLX_BSPLIT_ROWS overrides the row budget (read per call, so one process can compare settings).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

import ttnn

DEFAULT_ROWS = 16384


def enabled() -> bool:
    return os.environ.get("PPLX_BSPLIT", "1") != "0"


def max_rows() -> int:
    return int(os.environ.get("PPLX_BSPLIT_ROWS", str(DEFAULT_ROWS)))


# Longest padded row that is split. Rows above 2048 tokens stay unsplit: 3x8000 unsplit 547.7 ms
# vs split [2, 1] 892.0 ms; the 16k-row fast path is measured only up to 2048.
def max_seq() -> int:
    return int(os.environ.get("PPLX_BSPLIT_MAX_S", "2048"))


@dataclass
class BatchSplitInputs:
    """Rows [0, head.B) on `head`, the remaining rows on `rest` (a ModelInputs or another BatchSplitInputs)."""

    task: str
    head: object  # ModelInputs
    rest: object  # ModelInputs | BatchSplitInputs
    chunk_mask: torch.Tensor  # [B, C] of the whole batch (to_torch's generic path)
    vision = None
    is_batch_split = True

    def groups(self) -> list:
        out, x = [], self
        while getattr(x, "is_batch_split", False):
            out.append(x.head)
            x = x.rest
        out.append(x)
        return out

    def deallocate(self) -> None:
        for g in self.groups():
            g.deallocate()


def plan_groups(batch: int, seq_len: int, budget: int | None = None) -> list[int] | None:
    """Group sizes (in row order) or None when no split is needed / possible. Every group's padded rows
    (text_model.spad_for(g, seq_len) * g) must fit the budget; groups are as equal as possible."""
    from models.demos.pplx_embed_v2_context.tt.text_model import spad_for

    budget = budget or max_rows()
    if batch <= 1 or batch * spad_for(batch, seq_len) <= budget or spad_for(1, seq_len) > max_seq():
        return None
    for k in range(2, batch + 1):
        base, extra = divmod(batch, k)
        sizes = [base + 1] * extra + [base] * (k - extra)
        if all(g * spad_for(g, seq_len) <= budget for g in set(sizes)):
            return sizes
    return None  # a single row exceeds the budget: the long-context path handles it unsplit


def _rows(features: dict, lo: int, hi: int) -> dict:
    batch = features["input_ids"].shape[0]
    out = {}
    for k, v in features.items():
        if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] == batch:
            out[k] = v[lo:hi].contiguous()
        elif isinstance(v, torch.Tensor) and k == "position_ids" and v.dim() == 3 and v.shape[1] == batch:
            out[k] = v[:, lo:hi].contiguous()
        else:
            out[k] = v
    return out


def split_prepare(model, features: dict, task: str):
    """BatchSplitInputs for a text batch above the row budget, else None (the caller prepares it unsplit)."""
    if not enabled() or task == "image":
        return None
    batch, seq_len = features["input_ids"].shape
    sizes = plan_groups(int(batch), int(seq_len))
    if sizes is None:
        return None
    if task == "query":
        chunk_mask = torch.ones(batch, 1, dtype=torch.bool)
    else:
        chunk_mask = features["chunk_mask"].bool().clone()
    parts, lo = [], 0
    for g in sizes:
        parts.append(model.prepare(_rows(features, lo, lo + g), task))
        lo += g
    node = parts[-1]
    for p in reversed(parts[:-1]):
        node = BatchSplitInputs(task, p, node, chunk_mask)
    return node


def forward_groups(model, inputs: BatchSplitInputs, normalize: bool, return_projected: bool):
    """Each group's forward body (model._impl: the group may itself be a precise split), then one concat per output
    along the batch axis. Runs inside the caller's trace capture."""
    outs = []
    for g in inputs.groups():
        o = model._impl(g, normalize, return_projected)
        outs.append(o if isinstance(o, tuple) else (o,))
    cat = []
    for i in range(len(outs[0])):
        pieces = [o[i] for o in outs]
        dt = pieces[0].dtype
        pieces = [p if p.dtype == dt else ttnn.typecast(p, dt) for p in pieces]
        cat.append(ttnn.concat(pieces, dim=1))
        for o in outs:
            ttnn.deallocate(o[i])
        for p in pieces:
            if p.is_allocated():
                ttnn.deallocate(p)
    return tuple(cat) if return_projected else cat[0]
