# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Rows picked from the token embeddings and the merged vision rows, one ttnn.generic_op without a compute kernel:

    out[r] = table[idx[r]], table = rows of `embeds` (row major), then those of the `images` (tiles), bf16 -> bf16 tiles

The same as untilize, concat and ttnn.embedding. Consecutive rows of an image are consecutive in a tile face too, so an output tile is
put together from a few pieces of two tiles. Both data movement cores do the same work, each on half of the output tiles of the core.
Kernel: tt/vision/kernels/merge_rows/."""

from __future__ import annotations

from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _accessor, _cb, _split_rows

TILE = 32
KERNEL = Path(__file__).resolve().parent / "kernels" / "merge_rows" / "merge_rows.cpp"
COLS = 8  # tiles of an output row built at a time
SLOTS = 3  # tile rows of the images held at a time
MAX_IMAGES = 32


def supported(embeds, images, idx) -> bool:
    return (
        embeds.dtype == ttnn.bfloat16
        and embeds.layout == ttnn.ROW_MAJOR_LAYOUT
        and not embeds.is_sharded()
        and embeds.shape[-1] % TILE == 0
        and idx.shape[-1] % TILE == 0
        and 0 < len(images) <= MAX_IMAGES
        and all(
            t.dtype == ttnn.bfloat16
            and t.layout == ttnn.TILE_LAYOUT
            and t.shape[-2] % TILE == 0
            and t.shape[-1] == embeds.shape[-1]
            and t.memory_config() == images[0].memory_config()
            for t in images
        )
    )


def merge_rows(embeds, images, idx, out):
    """embeds [1, 1, E, D], images [1, 1, N_i, D] each, idx uint32 [1, T] row major, out [1, T, D] tiles, written."""
    device, kt = embeds.device(), embeds.shape[-1] // TILE
    cores, work = _split_rows(device, idx.shape[-1] // TILE * kt)
    ends, table = embeds.shape[-2], []
    for t in images:
        ends += t.shape[-2]
        table += [t.buffer_address(), ends]
    common = [embeds.buffer_address(), embeds.shape[-2], idx.buffer_address(), out.buffer_address(), *table]
    accessors = [v for t in (embeds, images[0], idx, out) for v in _accessor(t)]

    def kernel(cb, half, config):
        rt = []
        for c, n, start in work:
            first = n - n // 2
            rt.append((c, [n // 2, start + first, *common] if half else [first, start, *common]))
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[cb, kt, COLS, SLOTS, len(images), *accessors],
            runtime_args=rt,
            config=config,
        )

    pages = (SLOTS + 1) * COLS + COLS + 1  # image tiles, output tiles, rows of embeds, rows of idx
    ttnn.generic_op(
        [embeds, *images, idx, out],
        ttnn.ProgramDescriptor(
            kernels=[kernel(0, 0, ttnn.ReaderConfigDescriptor()), kernel(1, 1, ttnn.WriterConfigDescriptor())],
            cbs=[_cb(0, pages, ttnn.bfloat16, cores), _cb(1, pages, ttnn.bfloat16, cores)],
        ),
    )
    return out
