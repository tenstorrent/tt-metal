# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tilize of a row-major matrix that arrives in pieces, as one ttnn.generic_op (kernels: tt/vision/kernels/tilize_pieces/).

    x = tilize_pieces([p0, p1, ...], rows, memory_config)

pieces  [1, 1, R, W] ROW_MAJOR interleaved, one page per row; all have the same R (a multiple of 32). bf16, or
        uint8 pixels p: the output is then (p - 127.5) / 127.5, the normalization of the image processor
out     [1, 1, rows, W] TILE bf16: the first `rows` rows of the pieces (a multiple of 32)
The pixels of an image are uploaded piece by piece while the host still converts the next ones."""

from __future__ import annotations

from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _accessor, _cb, _split_rows

TILE = 32
KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "tilize_pieces"


def tilize_pieces(pieces, total: int, memory_config=None):
    pieces = list(pieces)
    rows, width = pieces[0].shape[-2], pieces[0].shape[-1]
    if (
        rows % TILE
        or width % TILE
        or total % TILE
        or total > rows * len(pieces)
        or any(tuple(p.shape) != tuple(pieces[0].shape) for p in pieces)
    ):
        raise ValueError(f"tilize_pieces: {[tuple(p.shape) for p in pieces]}")
    device, wt = pieces[0].device(), width // TILE
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, total, width]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        memory_config or ttnn.DRAM_MEMORY_CONFIG,
    )
    cores, work = _split_rows(device, total // TILE)
    cbs = [_cb(16, 2 * wt, ttnn.bfloat16, cores)]
    as_bytes = pieces[0].dtype == ttnn.uint8
    if as_bytes:
        cbs += [
            ttnn.CBDescriptor(
                total_size=n * wt * TILE * TILE,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint8, page_size=TILE * TILE)
                ],
            )
            for i, n in ((0, 2), (1, 1))
        ]
    else:
        cbs.append(_cb(0, 2 * wt, ttnn.bfloat16, cores))

    def kernel(name, ct, rt, config):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / name),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=config,
        )

    addr = [p.buffer_address() for p in pieces]
    kernels = [
        kernel(
            "reader.cpp",
            [wt, width * (1 if as_bytes else 2), rows, *_accessor(pieces[0])],
            [((c.x, c.y), [n, start, *addr]) for c, n, start in work],
            ttnn.ReaderConfigDescriptor(),
        ),
        kernel(
            "writer.cpp",
            [wt, *_accessor(out)],
            [((c.x, c.y), [n, start, out.buffer_address()]) for c, n, start in work],
            ttnn.WriterConfigDescriptor(),
        ),
        kernel(
            "compute.cpp",
            [wt, int(as_bytes)],
            [((c.x, c.y), [n]) for c, n, _ in work],
            ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=as_bytes),
        ),
    ]
    ttnn.generic_op([*pieces, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return out
