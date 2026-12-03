"""Probe the per-core NoC node ids and DRAM bank coordinates on both NoCs (no perf)."""
from pathlib import Path
import ttnn

HERE = Path(__file__).parent


def test_coord_probe(device):
    import torch

    grid = device.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for x in range(grid.x) for y in range(grid.y)]
    out = ttnn.from_torch(
        torch.zeros(len(cores), 64, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [i]
    nb = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    k = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "kernels" / "coord_probe.cpp"),
        core_ranges=crs,
        compile_time_args=[nb, *ttnn.TensorAccessorArgs(out).get_compile_time_args()],
        runtime_args=rt,
        common_runtime_args=[out.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    cb = ttnn.CBDescriptor(
        total_size=256,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=256)],
    )
    ttnn.generic_op([out, out], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))
    r = ttnn.to_torch(out).to(torch.int64) & 0xFFFFFFFF
    print("NUM_BANKS", nb, "GRID", grid.x, grid.y)
    for i, c in enumerate(cores):
        v = r[i].tolist()
        virt = device.worker_core_from_logical_core(c)
        print(
            f"CORE logical=({c.x},{c.y}) virt=({virt.x},{virt.y}) node0=0x{v[0]:x} node1=0x{v[1]:x} "
            f"my0=({v[2]},{v[3]}) my1=({v[4]},{v[5]})"
        )
    v = r[0].tolist()
    for b in range(nb):
        print(
            f"BANK {b} tbl0=0x{v[8+b]:x} tbl1=0x{v[24+b]:x} "
            f"addr0=({v[40+b]&0xff},{v[40+b]>>8}) addr1=({v[48+b]&0xff},{v[48+b]>>8})"
        )
