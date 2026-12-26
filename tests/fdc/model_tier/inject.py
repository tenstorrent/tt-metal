# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Forced DSA top-k selections for a GLM-5.3 shared layer, and the device tensor that carries them.

Copied from models/demos/deepseek_v3_d_p/scripts/indexer_inject_poc (layout.py, patterns.py, tt_glue.py) @ 75c1b4524a1,
which is not on main. SP is on mesh axis 0: the chip at SP position s, TP position t holds KV stripe s * tp + t of
every chunk and runs sparse attention for the same query rows.

Indices follow ttMLA.forward(indexer_indices=...): one row per query of the chunk, topk global KV positions per row,
causal, SENTINEL in slots the row cannot fill. Host builders need only torch; to_device imports ttnn.
"""

from dataclasses import dataclass

import torch

SENTINEL = 0xFFFFFFFF


@dataclass(frozen=True)
class StageLayout:
    sp: int
    tp: int
    chunk: int

    def __post_init__(self):
        assert self.chunk % (self.sp * self.tp) == 0, "a chunk must split into whole stripes"

    @property
    def num_chips(self) -> int:
        return self.sp * self.tp

    @property
    def stripe_rows(self) -> int:
        return self.chunk // (self.sp * self.tp)

    def owner_chip(self, pos):
        """Chip holding KV position ``pos`` (int or tensor), for chunks written at multiples of ``chunk``."""
        return (pos % self.chunk) // self.stripe_rows

    def coord(self, chip: int) -> tuple[int, int]:
        return divmod(chip, self.tp)

    def query_rows(self, chip: int) -> range:
        return range(chip * self.stripe_rows, (chip + 1) * self.stripe_rows)

    def chip_positions(self, chip: int, end: int) -> list[range]:
        """Every KV position below ``end`` that ``chip`` owns, as one range per chunk."""
        out, r = [], self.stripe_rows
        for c0 in range(0, end, self.chunk):
            lo = c0 + chip * r
            hi = min(lo + r, end)
            if lo < hi:
                out.append(range(lo, hi))
        return out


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
    indices: torch.Tensor  # [rows, topk] int64, SENTINEL-padded
    self_fallback_rows: int  # rows whose target chips own no causal key: they attend to their own position only
    short_rows: int  # rows with fewer than topk valid slots


def make_selection(
    kind: str, *, start: int, rows: int, topk: int, layout: StageLayout, targets: list[int] | None = None, seed: int = 0
) -> Selection:
    """``kind``: "avg" spreads each row's picks evenly over every chip's causal keys; "hot" takes them only from
    ``targets`` (KV stripes), spread evenly over those chips.

    A "hot" row whose targets own no key at or before it cannot be all-sentinel (softmax over nothing), so it attends
    to its own position, which its own chip holds."""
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


def per_chip_counts(indices: torch.Tensor, layout: StageLayout) -> torch.Tensor:
    """Selected KV slots per owner chip (KV stripe) over the whole chunk."""
    valid = indices[indices != SENTINEL]
    return torch.bincount(layout.owner_chip(valid).flatten(), minlength=layout.num_chips)


def to_global_host(indices: torch.Tensor, layout: StageLayout) -> torch.Tensor:
    """[chunk, k] selection -> [1, 1, sp * rows, tp * k] in mesh order: chip (s, t) gets its own query rows."""
    S, k = indices.shape
    assert S == layout.chunk, f"one chunk of {layout.chunk} rows, got {S}"
    r = layout.stripe_rows
    out = torch.empty(1, 1, layout.sp * r, layout.tp * k, dtype=torch.int64)
    for chip in range(layout.num_chips):
        s, t = layout.coord(chip)
        q = layout.query_rows(chip)
        out[0, 0, s * r : (s + 1) * r, t * k : (t + 1) * k] = indices[q.start : q.stop]
    return out


def check_device_contract(indices: torch.Tensor, start: int) -> None:
    """What the device path relies on and does not check itself: in-range uint32, causal, no empty row."""
    valid = indices != SENTINEL
    assert int(indices.min()) >= 0 and int(indices.max()) <= SENTINEL, "uint32 range"
    q = torch.arange(start, start + indices.shape[0]).unsqueeze(1)
    assert bool(((indices <= q) | ~valid).all()), "a selected position is past its query"
    assert bool(valid.any(dim=1).all()), "an all-sentinel row: softmax over no keys"


def to_device(indices: torch.Tensor, mesh_device, start: int, layout: StageLayout):
    """uint32 ROW_MAJOR DRAM tensor for forward(indexer_indices=...), built before trace capture."""
    import ttnn

    check_device_contract(indices, start)
    assert tuple(mesh_device.shape) == (layout.sp, layout.tp), "SP on mesh axis 0"
    return ttnn.from_torch(
        to_global_host(indices, layout),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(layout.sp, layout.tp), dims=(2, 3)),
    )
