# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Allocate distinct DRAM pages for the repeated 1M-prefix kernel diagnostics."""


def transfer(src, dst, count, total, repeat=0, *, paired=False, byte_kv=False):
    """Copy the compact pages in both directions. Fill any extension from one immutable page."""
    import ttnn

    from ..layer import buffer, kernel, workers

    if not 0 <= repeat < count <= total:
        raise ValueError((count, total, repeat))
    if byte_kv and not paired:
        raise ValueError("Compact pages only exist in paired diagnostics")
    planes = 6 if byte_kv else 8 if paired else 4
    if src.shape[0] < planes * count or dst.shape[0] < planes * total:
        raise ValueError((src.shape, dst.shape, count, total, planes))
    defines = [("INK_PAIRED_ATTN", "1")] if paired else []
    if byte_kv:
        defines.append(("INK_COMPACT_SPREAD", "1"))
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
                defines=defines,
            )
        ],
        cbs=[buffer(cores, 0, ttnn.bfloat16, 1)],
        semaphores=[],
    )
    ttnn.generic_op([src, dst], desc)


def expand(mesh, compact, count, total, repeat, *, paired=False, byte_kv=False):
    """The suffix and the preceding page retain the compact IDs used by the raw ring."""
    import ttnn

    large = ttnn.allocate_tensor_on_device(
        ttnn.Shape([total * (6 if byte_kv else 8 if paired else 4), 128, 128]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        mesh,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    transfer(compact, large, count, total, repeat, paired=paired, byte_kv=byte_kv)
    return large
