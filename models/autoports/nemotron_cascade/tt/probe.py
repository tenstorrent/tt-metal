# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
import statistics
import time
from pathlib import Path

import ttnn


def measure(device, data, width, height, pages):
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(width - 1, height - 1))])
    cb = ttnn.CBDescriptor(
        total_size=32768,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
    )
    runtime = ttnn.RuntimeArgs()
    per = pages // (width * height * 16) * 16
    for i in range(width * height):
        runtime[i % width][i // width] = [data.buffer_address(), i * per, per]
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).parent / "kernels/bandwidth.cpp"),
        core_ranges=cores,
        runtime_args=runtime,
        config=ttnn.ReaderConfigDescriptor(),
    )
    desc = ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[])
    ttnn.generic_op([data, data], desc)
    ttnn.synchronize_device(device)
    trace = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        for _ in range(40):
            ttnn.generic_op([data, data], desc)
    finally:
        ttnn.end_trace_capture(device, trace, cq_id=0)
    times = []
    for _ in range(7):
        start = time.perf_counter()
        for _ in range(5):
            ttnn.execute_trace(device, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(device)
        times.append((time.perf_counter() - start) * 1e6 / 200)
    ttnn.release_trace(device, trace)
    us = statistics.median(times)
    print(
        "cores",
        width * height,
        "pages/core",
        per,
        "us",
        round(us, 3),
        "GB/s",
        round(per * width * height * 2.048 / us, 2),
    )


if __name__ == "__main__":
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=16000000)
    try:
        print(dev.shape, dev.compute_with_storage_grid_size())
        data = ttnn.allocate_tensor_on_device(
            ttnn.Shape([32768, 1024]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        for w, h in [(8, 4), (10, 8), (11, 10)]:
            for size in [0, 32768]:
                measure(dev, data, w, h, size)
    finally:
        ttnn.close_mesh_device(dev)
