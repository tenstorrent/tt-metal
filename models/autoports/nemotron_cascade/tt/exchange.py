# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare all-gather patterns for the active rows on a 10-by-10 grid."""

import argparse
import statistics
import time

import ttnn

from .layer import KERNELS


def measure(mesh, arg, side, width, mode, size):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 9))])

    def xy(i):
        coord = mesh.worker_core_from_logical_core(ttnn.CoreCoord(i, i))
        return coord.x + 256 * coord.y

    coords = list(map(xy, range(10)))
    rt = ttnn.RuntimeArgs()
    for i in range(100):
        rt[i % 10][i // 10] = [i, width, mode, size, 0, 0, coords[0], coords[-1]]
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)
    cb = ttnn.CBDescriptor(total_size=101 * 2048, core_ranges=grid, format_descriptors=[fmt])
    cfg = ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0, noc=(ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)[side]
    )
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNELS / "exchange.cpp"),
        core_ranges=grid,
        runtime_args=rt,
        compile_time_args=coords,
        config=cfg,
    )
    sem = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, grid, 0) for i in range(3)]
    desc = ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=sem)
    ttnn.generic_op([arg, arg], desc)
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(4):
            ttnn.generic_op([arg, arg], desc)
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    samples = []
    for _ in range(5):
        tic = time.perf_counter()
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        samples.append((time.perf_counter() - tic) * 1e6 / 80)
    ttnn.release_trace(mesh, trace)
    print("exchange", side, width, mode, size, round(statistics.median(samples), 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lines", action="store_true")
    args = parser.parse_args()
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=16000000)
    try:
        data = ttnn.allocate_tensor_on_device(
            ttnn.Shape([32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        for side in range(2):
            for width in [84, 100]:
                for mode in [1, 4, 6, 7, 8] if args.lines else range(3):
                    for size in [2048] if args.lines else [0, 32, 64, 544, 1024, 2048]:
                        measure(dev, data, side, width, mode, size)
    finally:
        ttnn.close_mesh_device(dev)
