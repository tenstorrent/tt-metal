# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host model of the selection of a DFly2 draft row on the device: "source row + own block" (spec
hy4_specs/dfly2_device_spec.md 3.5, WP4; kernels: fused/sparse_mla/kernels/sm_common.hpp source_list, sm_dm.hpp
read_source, sm_reader.cpp SM_SOURCE).

Pure Python / torch, no device. Per chip, token row u of a draft block (first position ``start``, its own position
``top``) reads

    list(u) = table[1 + src[u]][0 : hist]                 the source row's picks on this chip (the snapshot's order)
              ++ stripe rows on this chip of start .. top    its block's own positions, ascending

``table`` is the snapshot a backbone layer's Cut left for the source pass (row 0: counts, row 1 + s: source row s's
stripe rows on the chip, best first; fused/indexer_scan Cut). ``hist`` is the table's count, clamped to topk; it is 0
when src names no row of the table (NONE). A chip's list holds at most topk entries: if the two parts do not fit, the
history's TAIL is dropped and the block's own rows are kept (the overflow rule; the kernel counts the rows cut).

``reuse_rows`` is the same selection as vLLM builds it (reference/dfly2.py reuse_indices, the transcription of
``_build_dfly_reuse_indices_kernel``) taken apart by chip, the form the tests compare the two in.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames

TOPK = 2048  # sparse_mla COUNT_CAP: entries a chip's list holds
NONE = 0xFFFFFFFF  # a source page word: no source row (sm_common.hpp SOURCE_NONE)
IDLE_FROM = 1 << 27  # a position from here on is an idle row (sm_common.hpp RANGE_IDLE)
CHIPS = kv_frames.CHIPS


@dataclass
class ChipList:
    """One token row's list on one chip, as the row reader assembles it."""

    ids: list  # stripe rows, in list order
    hist: int  # entries taken from the source row's table row
    dropped: int  # history entries cut by the overflow rule


def chip_table(picks, chip: int, users: int = 8, topk: int = TOPK) -> torch.Tensor:
    """The snapshot table of one chip for one backbone layer: picks[s] (positions, best first, negative = unused) is
    source row s's selection in the source pass. Returns int64 [1 + users, topk]: row 0 the counts, row 1 + s the
    stripe rows of the picks this chip owns, in the picks' order (what the Cut writes)."""
    assert len(picks) <= users
    table = torch.zeros(1 + users, topk, dtype=torch.int64)
    for s, p in enumerate(picks):
        held = [int(x) for x in torch.as_tensor(p).reshape(-1).tolist() if x >= 0 and kv_frames.chip_of(int(x)) == chip]
        rows = [kv_frames.stripe_row(x) for x in held]
        assert len(rows) <= topk
        table[0, s] = len(rows)
        table[1 + s, : len(rows)] = torch.tensor(rows, dtype=torch.int64)
    return table


def own_rows(top: int, start: int, chip: int, cap: int = TOPK) -> list:
    """Stripe rows on ``chip`` of the block's positions max(start, top + 1 - cap) .. top, position by position (empty
    for an idle row or start > top). A block has at most 7 rows, so the cap never bites at topk."""
    if top >= IDLE_FROM or start > top:
        return []
    lo = max(start, top + 1 - cap)
    return [kv_frames.stripe_row(p) for p in range(lo, top + 1) if kv_frames.chip_of(p) == chip]


def source_list(table, src: int, top: int, start: int, chip: int, users: int = 8, cap: int = TOPK) -> ChipList:
    """Token row's list on ``chip`` (the device's rule, written independently of the kernel's arithmetic)."""
    if top >= IDLE_FROM:
        return ChipList([], 0, 0)
    own = own_rows(top, start, chip, cap)
    hist = min(int(table[0, src]), cap) if src < users else 0
    dropped = max(0, hist + len(own) - cap)
    hist -= dropped
    history = [int(v) for v in table[1 + src, :hist].tolist()] if hist else []
    return ChipList(history + own, hist, dropped)


def source_lists(table, srcs, tops, starts, chip: int, cap: int = TOPK):
    """Every token row's ChipList on one chip; srcs / tops / starts: one word a token row (the source page, the
    positions page, the starts page's words 8 .. 15)."""
    users = int(table.shape[0]) - 1
    return [source_list(table, int(s), int(t), int(a), chip, users, cap) for s, t, a in zip(srcs, tops, starts)]


def positions(ids, chip: int) -> list:
    """Stripe rows of a chip -> positions."""
    return [kv_frames.position_of(chip, int(r)) for r in ids]


def device_positions(tables, srcs, tops, starts, cap: int = TOPK):
    """Over all chips: per token row the SET of positions it reads, and per token row the history entries dropped
    on each chip. tables[c]: chip c's snapshot table."""
    rows = len(srcs)
    sets, dropped = [set() for _ in range(rows)], [[0] * len(tables) for _ in range(rows)]
    for c, table in enumerate(tables):
        for u, l in enumerate(source_lists(table, srcs, tops, starts, c, cap)):
            got = positions(l.ids, c)
            assert len(got) == len(set(got)), f"chip {c} row {u}: a position twice in one list"
            assert not (sets[u] & set(got)), f"chip {c} row {u}: a position on two chips"
            sets[u] |= set(got)
            dropped[u][c] = l.dropped
    return sets, dropped
