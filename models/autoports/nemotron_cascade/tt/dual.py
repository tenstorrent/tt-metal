# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Probe split reads across both NoCs for the projection shapes."""

import statistics
import time

import ttnn

from .layer import KERNELS


def probe(device, data, width, k, waves, layout, span, axis, split):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 9))])
    rt = ttnn.RuntimeArgs()
    for i in range(100):
        rt[i % 10][i // 10] = [i, width, k, waves, layout, span, axis, split, data.buffer_address()]
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)
    cb = ttnn.CBDescriptor(total_size=2 * 24 * 2048, core_ranges=grid, format_descriptors=[fmt])
    kernels = []
    for side in (0, 1):
        cfg = ttnn.DataMovementConfigDescriptor(
            processor=[ttnn.DataMovementProcessor.RISCV_1, ttnn.DataMovementProcessor.RISCV_0][side],
            noc=[ttnn.NOC.NOC_0, ttnn.NOC.NOC_1][side],
        )
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / "dual.cpp"), core_ranges=grid, runtime_args=rt, config=cfg
            )
        )
    desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=[cb], semaphores=[])
    ttnn.generic_op([data, data], desc)
    ttnn.synchronize_device(device)
    trace = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        for _ in range(10):
            ttnn.generic_op([data, data], desc)
    finally:
        ttnn.end_trace_capture(device, trace, cq_id=0)
    samples = []
    for _ in range(5):
        tic = time.perf_counter()
        for _ in range(3):
            ttnn.execute_trace(device, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(device)
        samples.append((time.perf_counter() - tic) * 1e6 / 30)
    ttnn.release_trace(device, trace)
    us = statistics.median(samples)
    print(
        "dual",
        width,
        k,
        waves,
        layout,
        span,
        axis,
        split,
        round(us, 2),
        round(width * k * waves * 2.048 / us, 2),
        flush=True,
    )


if __name__ == "__main__":
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=16000000)
    try:
        data = ttnn.allocate_tensor_on_device(
            ttnn.Shape([10240, 8192]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        for width, k, waves, layout in (
            (90, 84, 1, 2),
            (84, 15, 6, 0),
            (81, 84, 1, 0),
            (100, 84, 9, 0),
            (90, 84, 9, 2),
        ):
            for span in [5, 15] if k == 15 else [6, 12, 21]:
                for axis in range(3):
                    for split in range(0 if not axis else 1, 8 if not axis else 7):
                        probe(dev, data, width, k, waves, layout, span, axis, split)
    finally:
        ttnn.close_mesh_device(dev)
