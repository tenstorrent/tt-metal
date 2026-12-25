# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Joins every F consecutive rows of tiled tensors, one ttnn.generic_op: [1, 1, N_i, K] each -> [1, 1, sum N_i / F, F K], bf16. The same as
concat, untilize, reshape and tilize, but the row-major form stays in the L1 of one core and only tiles cross the NOC.

A tile column over F tile rows holds 32 F rows of 32 values; the rows r F + f (f < F) form the 32 F values that row r of the output has
in the columns c + f K. So every tile column of every F tile rows is a unit of its own. Kernels: tt/vision/kernels/join_rows/."""

from __future__ import annotations

from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _accessor, _cb, _split_rows

TILE = 32
KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "join_rows"


def supported(xs, factor: int) -> bool:
    return all(
        x.dtype == ttnn.bfloat16
        and x.shape[-1] % TILE == 0
        and x.shape[-2] % (TILE * factor) == 0
        and x.shape[-1] == xs[0].shape[-1]
        and x.memory_config() == xs[0].memory_config()
        for x in xs
    )


def join_rows(xs, factor: int, memory_config=None):
    """xs: tensors of the same width and memory config"""
    device, n, k = xs[0].device(), sum(x.shape[-2] for x in xs), xs[0].shape[-1]
    table, end = [], 0  # address, end of its groups of F tile rows
    for x in xs:
        end += x.shape[-2] // (TILE * factor)
        table += [x.buffer_address(), end]
    kt = k // TILE
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n // factor, k * factor]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        memory_config or ttnn.DRAM_MEMORY_CONFIG,
    )
    cores, work = _split_rows(device, n // (TILE * factor) * kt)

    def kernel(name, ct, rt, config):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / name),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=config,
        )

    kernels = [
        kernel(
            "reader.cpp",
            [kt, factor, *_accessor(xs[0])],
            [(c, [m, s, *table]) for c, m, s in work],
            ttnn.ReaderConfigDescriptor(),
        ),
        kernel(
            "writer.cpp",
            [kt, factor, *_accessor(y)],
            [(c, [m, s, y.buffer_address()]) for c, m, s in work],
            ttnn.WriterConfigDescriptor(),
        ),
        kernel(
            "compute.cpp",
            [factor],
            [(c, [m]) for c, m, _ in work],
            ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False),
        ),
    ]
    most = max(m for _, m, _ in work) * factor
    cbs = [
        _cb(0, 2 * factor, ttnn.bfloat16, cores),
        _cb(1, most, ttnn.bfloat16, cores),
        _cb(16, 2 * factor, ttnn.bfloat16, cores),
    ]
    ttnn.generic_op([*xs, y], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return y
