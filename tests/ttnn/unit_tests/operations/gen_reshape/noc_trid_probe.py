"""Host side of kernels/noc_trid_probe.cpp: one program on every worker core of the device that reads the
NIU per-transaction-id counters and the NOC_PACKET_TAG of every command buffer (both NoCs). Returns
{(x, y): {"outstanding": [[16]x2], "outgoing": [[16]x2], "packet_tag": [[4]x2]}}
for the cores where any counter is non-zero. Used to catch a kernel that leaves a trid counter non-zero
or a command buffer's packet tag set (both persist across programs; a later native kernel waiting on that trid hangs)."""
from pathlib import Path

import torch
import ttnn

KERNEL = Path(__file__).parent / "kernels" / "noc_trid_probe.cpp"
WORDS = 128


def dirty_trid_counters(device):
    grid = device.compute_with_storage_grid_size()
    cores = [(x, y) for y in range(grid.y) for x in range(grid.x)]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([len(cores), WORDS]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    core_ranges = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    rt = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(cores):
        rt[x][y] = [i]
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL),
        core_ranges=core_ranges,
        compile_time_args=[0, *ttnn.TensorAccessorArgs(out).get_compile_time_args()],
        runtime_args=rt,
        common_runtime_args=[out.buffer_address()],
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    cb = ttnn.CBDescriptor(
        total_size=WORDS * 4,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=WORDS * 4)],
    )
    ttnn.generic_op([out], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[cb]))
    vals = ttnn.to_torch(out).to(torch.int64).reshape(len(cores), WORDS)
    dirty = {}
    for i, c in enumerate(cores):
        row = vals[i]
        if int(row.abs().sum()) != 0:
            dirty[c] = {
                "outstanding": [row[n * 16 : n * 16 + 16].tolist() for n in range(2)],
                "outgoing": [row[32 + n * 16 : 32 + n * 16 + 16].tolist() for n in range(2)],
                "packet_tag": [row[64 + n * 4 : 64 + n * 4 + 4].tolist() for n in range(2)],
            }
    return dirty
