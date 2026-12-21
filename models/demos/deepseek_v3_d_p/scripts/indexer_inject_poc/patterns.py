# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Forced DSA top-k selections ("avg" and "hot") and their per-chip load.

Indices follow the device contract of ttMLA.forward(indexer_indices=...): one row per query of the chunk,
``topk`` global (natural) KV positions per row, causal (no position past the query's own), and
``SENTINEL`` in slots the row cannot fill. That is what the real indexer emits for a row with fewer causal
keys than ``topk``; sparse attention drops sentinel slots.
"""

from dataclasses import dataclass

import torch

from .layout import GLM53_8X4, StageLayout

SENTINEL = 0xFFFFFFFF


def water_fill(pool_sizes: list[int], k: int) -> list[int]:
    """Split ``k`` picks over pools as evenly as their sizes allow (a small pool gives all it has)."""
    quota = [0] * len(pool_sizes)
    left = min(k, sum(pool_sizes))
    open_ = [i for i, n in enumerate(pool_sizes) if n > 0]
    while left > 0 and open_:
        share, extra = divmod(left, len(open_))
        nxt = []
        for rank, i in enumerate(open_):
            want = share + (1 if rank < extra else 0)
            take = min(want, pool_sizes[i] - quota[i])
            quota[i] += take
            left -= take
            if quota[i] < pool_sizes[i]:
                nxt.append(i)
        open_ = nxt
    return quota


def _chip_pool(layout: StageLayout, chip: int, end: int) -> torch.Tensor:
    return torch.cat(
        [torch.arange(r.start, r.stop) for r in layout.chip_positions(chip, end)] or [torch.empty(0, dtype=torch.long)]
    )


@dataclass
class Selection:
    indices: torch.Tensor  # [S, topk] int64, SENTINEL-padded
    self_fallback_rows: int  # rows whose target chips own no causal key: they attend to their own position only
    short_rows: int  # rows with fewer than topk valid slots


def make_selection(
    kind: str,
    *,
    start: int,
    rows: int,
    topk: int = 2048,
    layout: StageLayout = GLM53_8X4,
    targets: list[int] | None = None,
    seed: int = 0,
) -> Selection:
    """``kind``: "avg" spreads each row's picks evenly over every chip's causal keys; "hot" takes them only
    from ``targets`` (one chip, or one UBB's chips), spread evenly over those chips.

    A "hot" row whose targets own no key at or before it cannot be all-sentinel (softmax over nothing), so it
    attends to its own position, which its own chip holds. Only no-prefix chunks have such rows."""
    assert kind in ("avg", "hot")
    chips = list(range(layout.num_chips)) if kind == "avg" else sorted(targets)
    end = start + rows
    pools = {c: _chip_pool(layout, c, end) for c in chips}
    g = torch.Generator().manual_seed(seed)
    out = torch.full((rows, topk), SENTINEL, dtype=torch.long)
    self_rows = short = 0
    for t in range(rows):
        q = start + t
        avail = {c: int(torch.searchsorted(pools[c], q, right=True)) for c in chips}
        quota = water_fill([avail[c] for c in chips], topk)
        picks = []
        for c, m in zip(chips, quota):
            if m == 0:
                continue
            n = avail[c]
            sel = torch.randperm(n, generator=g)[:m] if m < n else torch.arange(n)
            picks.append(pools[c][sel])
        if not picks:
            picks = [torch.tensor([q])]
            self_rows += 1
        row = torch.cat(picks).sort().values
        out[t, : row.numel()] = row
        short += row.numel() < topk
    return Selection(out, self_rows, short)


def owners(indices: torch.Tensor, layout: StageLayout = GLM53_8X4) -> torch.Tensor:
    """Owner chip per slot, -1 for sentinel slots."""
    valid = indices != SENTINEL
    return torch.where(valid, layout.owner_chip(torch.where(valid, indices, 0)), -1)


def per_chip_counts(indices: torch.Tensor, layout: StageLayout = GLM53_8X4) -> torch.Tensor:
    """Selected KV slots per owner chip over the whole chunk: what the sparse attention reads from each chip."""
    own = owners(indices, layout)
    return torch.bincount(own[own >= 0].flatten(), minlength=layout.num_chips)


def dispatch_rows(indices: torch.Tensor, layout: StageLayout = GLM53_8X4) -> tuple[torch.Tensor, torch.Tensor]:
    """KV rows sparse_kv_dispatch moves across the fabric: (sent per owner chip, received per requester chip).

    A requester is the chip whose query rows hold the indices; it needs each distinct remote row once, however
    many of its queries select it. Rows a chip owns itself are not sent."""
    n = layout.num_chips
    sent = torch.zeros(n, dtype=torch.long)
    recv = torch.zeros(n, dtype=torch.long)
    for r in range(n):
        q = layout.query_rows(r)
        idx = indices[q.start : q.stop].flatten()
        idx = torch.unique(idx[idx != SENTINEL])
        own = layout.owner_chip(idx)
        remote = own[own != r]
        cnt = torch.bincount(remote, minlength=n)
        sent += cnt
        recv[r] = remote.numel()
    return sent, recv


def containment(indices: torch.Tensor, targets: list[int], layout: StageLayout = GLM53_8X4) -> float:
    own = owners(indices, layout)
    valid = own >= 0
    return float(torch.isin(own[valid], torch.tensor(targets)).float().mean())


def is_causal(indices: torch.Tensor, start: int) -> bool:
    q = torch.arange(start, start + indices.shape[0]).unsqueeze(1)
    valid = indices != SENTINEL
    return bool(((indices <= q) | ~valid).all())


def to_reference_topk(indices: torch.Tensor, end: int) -> torch.Tensor:
    """The same selection without sentinels, for the CPU reference's dense-mask path (``indexer_topk``): a
    sentinel slot repeats the row's first valid index, which selects nothing new. That path's top-k is
    min(topk, end) wide; the narrower slots are sentinels anyway (a row has at most end causal keys)."""
    width = min(indices.shape[1], end)
    assert bool((indices[:, width:] == SENTINEL).all())
    idx = indices[:, :width]
    return torch.where(idx == SENTINEL, idx[:, :1], idx)
