# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Allocate distinct DRAM pages for the repeated 1M-prefix kernel diagnostics."""


def transfer(src, dst, count, total, repeat=0, *, paired=False):
    """Copy the compact pages in both directions. Fill any extension from one immutable page."""
    import ttnn

    from ..layer import buffer, kernel, workers

    if not 0 <= repeat < count <= total:
        raise ValueError((count, total, repeat))
    terms = 2 if paired else 1
    if src.shape[0] < 4 * terms * count or dst.shape[0] < 4 * terms * total:
        raise ValueError((src.shape, dst.shape, count, total, terms))
    coords, cores = workers(64)
    args = [(c, [src.buffer_address(), dst.buffer_address(), i, count, total, repeat]) for i, c in enumerate(coords)]
    desc = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "../attention/spread.cpp",
                cores,
                [src, dst],
                ttnn.WriterConfigDescriptor(),
                args,
                defines=[("INK_PAIRED_ATTN", "1")] if paired else [],
            )
        ],
        cbs=[buffer(cores, 0, ttnn.bfloat16, 1)],
        semaphores=[],
    )
    ttnn.generic_op([src, dst], desc)


def expand(mesh, compact, count, total, repeat, *, paired=False):
    """The suffix and the preceding page retain the compact IDs used by the raw ring."""
    import ttnn

    large = ttnn.allocate_tensor_on_device(
        ttnn.Shape([total * (8 if paired else 4), 128, 128]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        mesh,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    transfer(compact, large, count, total, repeat, paired=paired)
    return large
