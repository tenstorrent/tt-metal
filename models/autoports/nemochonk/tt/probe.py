"""Measure steady mesh dispatch and per-rank DRAM bandwidth over traced groups."""

import statistics
import time
from pathlib import Path

import ttnn

TILES = 49152
KERNELS = Path(__file__).resolve().parent / "kernels"


def traced_us(mesh, op, group=16):
    op()
    ttnn.synchronize_device(mesh)
    mesh.set_program_cache_misses_allowed(False)
    try:
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            for _ in range(group):
                op()
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
    finally:
        mesh.set_program_cache_misses_allowed(True)
    times = []
    try:
        for _ in range(6):
            start = time.perf_counter()
            for _ in range(8):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            times.append(1e6 * (time.perf_counter() - start) / (group * 8))
    finally:
        ttnn.release_trace(mesh, trace)
    return statistics.median(times[1:])


def stream(mesh, x, n, depth):
    cores = [ttnn.CoreCoord(i % 11, i // 11) for i in range(n)]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [x.buffer_address(), i * (TILES // n), TILES // n if depth else 0, depth]
    cb = ttnn.CBDescriptor(
        total_size=32 * 2048,
        core_ranges=grid,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
    )
    read = ttnn.KernelDescriptor(
        kernel_source=str(KERNELS / "stream.cpp"),
        core_ranges=grid,
        compile_time_args=ttnn.TensorAccessorArgs(x).get_compile_time_args(),
        runtime_args=rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    program = ttnn.ProgramDescriptor(kernels=[read], semaphores=[], cbs=[cb])
    return traced_us(mesh, lambda: ttnn.generic_op([x, x], program))


def main():
    assert ttnn.get_num_devices() == 4
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        print(mesh.compute_with_storage_grid_size())
        x = ttnn.allocate_tensor_on_device(
            ttnn.Shape([12288, 4096]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        for n in (24, 32, 48, 96):
            for depth in (0, 4, 8, 16, 32):
                us = stream(mesh, x, n, depth)
                clocks = [p.read_text().strip() for p in sorted(Path("/sys/class/tenstorrent").glob("*/tt_aiclk"))]
                print(n, depth, round(us, 3), "us", round(TILES * 2.048 / us, 2) if depth else 0, "GB/s", clocks)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
