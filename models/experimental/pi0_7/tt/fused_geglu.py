# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused geglu for the expert MLP: [M, 2F] [up | gate] -> up * gelu_tanh(gate), [M, F], in one ttnn.generic_op.

Replaces ttnn.geglu (2 slices + fast-approximate gelu + multiply); uses the tanh GELU the expert is defined with."""

from __future__ import annotations

from pathlib import Path

import ttnn

_K = Path(__file__).resolve().parent / "kernels"


def fused_geglu(x, tiles_per_core=3, memory_config=None):
    dev = x.device()
    M, W = int(x.shape[-2]), int(x.shape[-1])
    assert M % 32 == 0 and W % 64 == 0
    fh = W // 64  # F in tiles
    total = (M // 32) * fh
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, M, W // 2]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, memory_config or ttnn.L1_MEMORY_CONFIG
    )
    g = dev.compute_with_storage_grid_size()
    ncores = -(-total // tiles_per_core)
    assert ncores <= g.x * g.y, (ncores, total)
    cores = [(i % g.x, i // g.x) for i in range(ncores)]
    # merged rectangles, not one range per core: binaries and CB configs then go out by multicast
    core_set = ttnn.num_cores_to_corerangeset(len(cores), g, True)
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (a, b) in enumerate(cores):
        t0 = i * tiles_per_core
        n = min(tiles_per_core, total - t0)
        rd[a][b] = [x.buffer_address(), t0, n]
        wr[a][b] = [out.buffer_address(), t0, n]
        cp[a][b] = [n]
    tb = 2048

    def cb(idx, n):
        return ttnn.CBDescriptor(
            total_size=n * tb,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=tb)],
        )

    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    desc = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "geglu_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[fh, *ta(x)],
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "geglu_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=ta(out),
                runtime_args=wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "geglu_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[],
                runtime_args=cp,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
                ),
            ),
        ],
        cbs=[cb(0, tiles_per_core), cb(1, tiles_per_core), cb(16, 2), cb(24, tiles_per_core)],
        semaphores=[],
    )
    ttnn.generic_op([x, out], desc)
    return out
