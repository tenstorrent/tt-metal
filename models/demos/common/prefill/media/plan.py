# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The media embedding rows a packed forward writes over its image positions, laid out like its tokens."""

import math
from dataclasses import dataclass
from typing import Callable, NamedTuple

import numpy as np
import torch

from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk


def _positions(chunk_start: int, sp: int, chunk_local: int) -> torch.Tensor:
    """rotated_chunk_positions(chunk_start, sp, chunk_local) as an [sp, chunk_local] tensor."""
    chunk_global = sp * chunk_local
    chip = torch.arange(sp).unsqueeze(1)
    boundary = (chunk_start // chunk_local) % sp
    first = (chunk_start // chunk_global + (chip < boundary)) * chunk_local + (chip == boundary) * (
        chunk_start % chunk_local
    )
    local_row = first + torch.arange(chunk_local)
    return (local_row // chunk_local) * chunk_global + chip * chunk_local + local_row % chunk_local


class Run(NamedTuple):
    sp_row: int
    slot: int  # first table slot; slot 0 is the zero row
    rows: np.ndarray  # consecutive media rows, a view into the fetched value


@dataclass(frozen=True)
class SplicePlan:
    lookup: torch.Tensor  # [sp, s_total] (2D) or [sp, s_local] (1D) int32, uploaded as uint32; 0 = keep the token
    is_img: torch.Tensor  # [s_total] bool
    runs: list[Run]


def plan_media_splice(
    refs: list[MediaRef],
    chunks: list[PrefillChunk],
    rows_of: Callable[[MediaRef], np.ndarray],
    sp: int,
    chunk_local: int,
    by_position: bool = False,
) -> SplicePlan:
    """Where each image row of a forward goes: runs of consecutive rows from rows_of at table slots 1.. of an SP
    row, and a lookup into them (0 = keep the token), in the forward's chip-major token order (_positions).

    2D (vocab sharded over SP): each image row goes to one SP row, and the reduce-scatter sums it into place.
    by_position (1D, no reduce-scatter): each image row goes to the SP row holding its position, and lookup is
    [sp, s_local].
    """
    positions = torch.cat([_positions(c.actual_start, sp, chunk_local) for c in chunks], dim=1)
    ends = torch.tensor([c.actual_end for c in chunks]).repeat_interleave(chunk_local)
    chunk_of = torch.arange(len(chunks)).repeat_interleave(chunk_local).expand(sp, -1)
    return _plan(refs, rows_of, torch.where(positions < ends, positions, -1), chunk_of, by_position)


def plan_media_splice_at(refs: list[MediaRef], positions: torch.Tensor, rows_of: Callable) -> SplicePlan:
    """plan_media_splice by position over the caller's [sp, rows] grid of positions (-1 = keep the token), for one
    chunk's refs."""
    return _plan(refs, rows_of, positions, None, by_position=True)


def _plan(refs, rows_of, positions, chunk_of, by_position) -> SplicePlan:
    """The plan over ``positions`` (-1 = keep the token). With ``chunk_of``, a ref covers only its chunk's columns."""
    sp = positions.shape[0]
    flat_pos = positions.flatten()

    ref_rows = [rows_of(ref) for ref in refs]
    flats, ref_id, row_in_ref = [], [], []
    for j, ref in enumerate(refs):
        if len(ref_rows[j]) != ref.num_tokens:
            raise ValueError(f"{ref}: rows_of returned {len(ref_rows[j])} rows")
        covered = (positions >= ref.start_pos) & (positions < ref.end_pos)
        if chunk_of is not None:
            covered &= chunk_of == ref.chunk_index
        sel = covered.flatten().nonzero().flatten()
        flats.append(sel)
        ref_id.append(torch.full_like(sel, j))
        row_in_ref.append(flat_pos[sel] - ref.start_pos)
    cat = lambda ts: torch.cat(ts) if ts else torch.zeros(0, dtype=torch.long)
    flats, ref_id, row_in_ref = cat(flats), cat(ref_id), cat(row_in_ref)

    # Slot 0 of every row stays zero. Each SP row's slots are 1..count in order, so consecutive media rows fill
    # consecutive slots and a run is one copy rather than a strided scatter.
    order = torch.arange(flats.numel())
    s_total = positions.numel()
    if by_position:
        # Each image row goes to the SP row holding its position.
        sp_row, by_row = (flats // (s_total // sp)).sort(stable=True)
        flats, ref_id, row_in_ref = flats[by_row], ref_id[by_row], row_in_ref[by_row]
        counts = torch.bincount(sp_row, minlength=sp)
        slot = order - (counts.cumsum(0) - counts)[sp_row] + 1
    else:
        # Each image row goes to exactly one SP row, the n-th to row n // per_row, so the reduce-scatter that
        # already runs sums it into place: adding the other rows' zeros is exact in bf16.
        per_row = max(1, math.ceil(flats.numel() / sp))
        sp_row, slot = order // per_row, order % per_row + 1

    lookup = torch.zeros(sp, s_total // sp if by_position else s_total, dtype=torch.int32)
    is_img = torch.zeros(s_total, dtype=torch.bool)
    if by_position:
        lookup.view(-1)[flats] = slot.to(torch.int32)
    else:
        lookup[sp_row, flats] = slot.to(torch.int32)
    is_img[flats] = True

    # A run breaks where the SP row or the ref changes, or the media rows stop being consecutive.
    brk = torch.ones(flats.numel(), dtype=torch.bool)
    brk[1:] = (ref_id[1:] != ref_id[:-1]) | (sp_row[1:] != sp_row[:-1]) | (row_in_ref[1:] != row_in_ref[:-1] + 1)
    starts = brk.nonzero().flatten().tolist()
    runs = []
    for a, b in zip(starts, starts[1:] + [flats.numel()]):
        first = int(row_in_ref[a])
        runs.append(Run(int(sp_row[a]), int(slot[a]), ref_rows[int(ref_id[a])][first : first + b - a]))
    return SplicePlan(lookup, is_img, runs)
