# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure the three interleaving patterns used for projection weights."""

import statistics
import time

import ttnn

from .layer import KERNELS


def probe(device, data, width, k, waves, packet, span, layout):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 9))])
    rt = ttnn.RuntimeArgs()
    for i in range(100):
        rt[i % 10][i // 10] = [i, width, k, waves, packet, span, layout, data.buffer_address()]
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)
    cb = ttnn.CBDescriptor(total_size=48 * 2048, core_ranges=grid, format_descriptors=[fmt])
    cfg = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default)
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNELS / "streams.cpp"), core_ranges=grid, runtime_args=rt, config=cfg
    )
    desc = ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[])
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
        "stream",
        width,
        k,
        waves,
        layout,
        packet,
        span,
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
        for width, k, waves, layout in ((90, 84, 1, 2), (84, 15, 6, 0), (81, 84, 1, 0), (100, 84, 9, 0)):
            for order in [layout, 1]:
                for packet in [1, 3] if k == 15 else [1, 2, 4]:
                    for size in [5, 15] if k == 15 else [4, 12, 24, 42]:
                        if size % packet == 0:
                            probe(dev, data, width, k, waves, packet, size // packet, order)
    finally:
        ttnn.close_mesh_device(dev)
