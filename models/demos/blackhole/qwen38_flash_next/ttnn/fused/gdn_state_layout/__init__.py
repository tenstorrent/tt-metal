# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_state_layout``: the GDN recurrent state between the tile layout ``[1,12,128,128]`` fp32 TILE and the slice
order ``[1,1,192,1024]`` fp32 ROW_MAJOR (gdn_sfpu_rows.to_sfpu_layout per device), one data-movement program per
direction (48 cores, one (head, block) slice each, the two RISCs one half of its key rows each). The model's decode
keeps the slice order (gdn_step's SFPU recurrence); the chunked-rows paths convert at their boundaries."""

from __future__ import annotations

import ttnn

from .. import program as fp

NAME = "gdn_state_layout"
CONVERT = fp.kernel_source(NAME, "convert.cpp")
HEADS, BLOCKS, HEAD_DIM = 12, 4, 128
TILE_SHAPE = (1, HEADS, HEAD_DIM, HEAD_DIM)
SLICE_SHAPE = (1, 1, 192, 1024)


def _run(src, dst, *, to_slice: bool) -> None:
    mesh = src.device()
    items = [(head, block) for head in range(HEADS) for block in range(BLOCKS)]
    work = fp.split_work(len(items), mesh)
    cores = fp.core_rectangle(work, mesh)
    cta_tail = [*fp.accessor_args(src), *fp.accessor_args(dst)]
    args = [
        (
            w.core,
            [
                src.buffer_address(),
                dst.buffer_address(),
                w.count,
                *[v for it in items[w.start : w.start + w.count] for v in it],
            ],
        )
        for w in work
    ]
    kernels = [
        fp.reader_kernel(CONVERT, cores, [int(to_slice), 0, *cta_tail], args),
        fp.writer_kernel(CONVERT, cores, [int(to_slice), 1, *cta_tail], args),
    ]
    cbs = [fp.cb_descriptor(index, ttnn.float32, fp.TILE_BYTES[ttnn.float32], 2, cores) for index in range(4)]
    meta = fp.program_meta(NAME, "to_slice" if to_slice else "to_tile", outputs=((dst, 1),))
    fp.run_program([src, dst], fp.program_descriptor(kernels, cbs), meta=meta)


def tile_to_slice(tile, slice_):
    """``slice_`` = ``tile`` in the slice order (both device tensors of the per-device shapes above)."""

    if tuple(tile.shape) != TILE_SHAPE or tuple(slice_.shape) != SLICE_SHAPE:
        raise ValueError(f"{NAME}: tile {TILE_SHAPE} -> slice {SLICE_SHAPE}, got {tile.shape} -> {slice_.shape}")
    _run(tile, slice_, to_slice=True)
    return slice_


def slice_to_tile(slice_, tile):
    """``tile`` = ``slice_`` in the tile layout."""

    if tuple(tile.shape) != TILE_SHAPE or tuple(slice_.shape) != SLICE_SHAPE:
        raise ValueError(f"{NAME}: slice {SLICE_SHAPE} -> tile {TILE_SHAPE}, got {slice_.shape} -> {tile.shape}")
    _run(slice_, tile, to_slice=False)
    return tile
