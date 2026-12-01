# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Test-side checks for the Kimi image splice: where a ref's placeholder tokens sit, in natural order and in the
chip-major order the first rank's id block uses."""

from __future__ import annotations

from typing import Sequence

import torch

from models.demos.common.prefill.chunk_layout import rotated_chunk_positions

# <|media_pad|>: config.json's media_placeholder_token_id, the MoonViT-V2 encoder's default. Kimi-K3 uses the same id.
PLACEHOLDER_TOKEN_ID = 163605


def chip_major_positions(chunks, sp: int, chunk_local: int) -> torch.Tensor:
    """``[sp, n * chunk_local]``: the global position of each SP rank's local row, chunk after chunk."""
    return torch.cat([torch.tensor(rotated_chunk_positions(c.actual_start, sp, chunk_local)) for c in chunks], dim=1)


def assert_placeholder_positions(token_ids: Sequence[int], refs, chunks, placeholder_id: int = PLACEHOLDER_TOKEN_ID):
    """Every position a ref covers inside its chunk is ``placeholder_id`` in ``token_ids`` (natural order, indexed by
    absolute position). A ref may name a wider span than its chunk; only the overlap is checked."""
    ids = list(token_ids)
    for ref in refs:
        chunk = chunks[ref.chunk_index]
        for pos in range(max(ref.start_pos, chunk.actual_start), min(ref.end_pos, chunk.actual_end)):
            got = ids[pos] if 0 <= pos < len(ids) else None
            if got != placeholder_id:
                raise ValueError(
                    f"{ref} covers position {pos}, token {got}, not the media placeholder {placeholder_id}"
                )


def assert_chip_major_placeholders(rows: torch.Tensor, chunks, refs, placeholder_id: int = PLACEHOLDER_TOKEN_ID):
    """``rows`` ``[sp, n * chunk_local]`` is the chip-major id block. Every position a ref covers inside its chunk
    must be ``placeholder_id``."""
    sp, width = rows.shape
    n = len(chunks)
    if n == 0 or width % n:
        raise ValueError(f"token rows {tuple(rows.shape)} do not split into {n} chunks")
    chunk_local = width // n
    positions = chip_major_positions(chunks, sp, chunk_local)
    chunk_of = torch.arange(n).repeat_interleave(chunk_local).expand(sp, -1)
    ids = rows.to(torch.int64)
    for ref in refs:
        chunk = chunks[ref.chunk_index]
        lo, hi = max(ref.start_pos, chunk.actual_start), min(ref.end_pos, chunk.actual_end)
        sel = (chunk_of == ref.chunk_index) & (positions >= lo) & (positions < hi)
        if int(sel.sum()) == 0:
            raise ValueError(f"{ref} covers no token of its chunk")
        got = ids[sel]
        bad = got != placeholder_id
        if bool(bad.any()):
            raise ValueError(f"{ref} covers token {int(got[bad][0])}, not the media placeholder {placeholder_id}")
