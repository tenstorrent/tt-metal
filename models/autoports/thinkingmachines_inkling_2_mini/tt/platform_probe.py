# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Read bandwidth including program launch under trace. No model or checkpoint needed."""

from pathlib import Path
from statistics import median
from time import perf_counter

import ttnn


def traced_us(mesh, launch, *, repeats=64):
    if repeats < 8 or repeats % 8:
        raise ValueError("Trace measurements require a positive multiple of eight replays")
    launch()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(8):
            launch()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    times = []
    try:
        for _ in range(4):
            t0 = perf_counter()
            for _ in range(repeats // 8):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            times.append((perf_counter() - t0) * 1e6 / repeats)
        return median(times[1:])
    finally:
        ttnn.release_trace(mesh, trace)


def probe(mesh):
    grid = mesh.compute_with_storage_grid_size()
    print("mesh", mesh.shape, "grid", grid)
    weights = ttnn.allocate_tensor_on_device(
        ttnn.Shape([16384, 2048]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    result = ttnn.allocate_tensor_on_device(
        ttnn.Shape([110 * 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    for n in (8, 24, 32, 48, 72, 110):
        coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(n)]
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cb = ttnn.CBDescriptor(
            total_size=32768,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        )
        for batch in (4, 8, 16):
            pages = (32768 // n - 16) // 16 * 16
            for cfg in (ttnn.ReaderConfigDescriptor, ttnn.WriterConfigDescriptor):
                kernel = ttnn.KernelDescriptor(
                    kernel_source=str(Path(__file__).with_name("kernels") / "read.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=cores,
                    compile_time_args=list(ttnn.TensorAccessorArgs(weights).get_compile_time_args())
                    + list(ttnn.TensorAccessorArgs(result).get_compile_time_args()),
                    config=cfg(),
                    runtime_args=[
                        (c, [weights.buffer_address(), i * pages + i % 8, pages, batch, result.buffer_address(), i])
                        for i, c in enumerate(coords)
                    ],
                )
                program = ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[])
                us = traced_us(mesh, lambda: ttnn.generic_op([weights, result], program))
                clocks = [p.read_text().strip() for p in Path("/sys/class/tenstorrent").glob("*/tt_aiclk")]
                print(
                    n, batch, cfg.__name__, round(us, 2), "us", round(n * pages * 2048 / us / 1000, 2), "GB/s", clocks
                )


if __name__ == "__main__":
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        probe(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
