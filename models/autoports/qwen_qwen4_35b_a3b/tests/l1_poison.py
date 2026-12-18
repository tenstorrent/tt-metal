# SPDX-License-Identifier: Apache-2.0
"""Read-before-write check for fused programs: fill the CB region of L1 on every worker core with a garbage pattern
(default: 0x7FC07FC0, NaN as bf16 pairs and as fp32, a large positive uint32) before running the program under test.
A program that reads an L1 byte (CB, mailbox, scratch) before writing it then sees NaN instead of whatever the
previous program left there (a stale read is otherwise silent and depends on what ran before)."""
import ttnn

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/poison_l1.cpp"
NAN2 = 0x7FC07FC0


def poison_l1(md, l1_limit, pattern=NAN2, grid=(11, 10)):
    """l1_limit: lowest L1 buffer / global semaphore address (the CB region ends there). Fills
    [allocator L1 base, l1_limit) on all grid cores of every device of the mesh."""
    base = ttnn.get_allocator_base_address(md, ttnn.BufferType.L1)
    nbytes = (l1_limit - base) // 4096 * 4096
    cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid[0] - 1, grid[1] - 1))])
    k = ttnn.KernelDescriptor(
        kernel_source=KSRC,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cr,
        common_runtime_args=[nbytes, pattern & 0xFFFFFFFF],
        config=ttnn.ReaderConfigDescriptor(),
    )
    cb = ttnn.CBDescriptor(
        total_size=nbytes,
        core_ranges=cr,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=4096)],
    )
    return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]), nbytes, base


def run_poison(md, io, l1_limit, pattern=NAN2):
    """io: any device tensors (generic_op needs an output tensor; nothing is read or written)."""
    prog, nbytes, base = poison_l1(md, l1_limit, pattern)
    ttnn.generic_op(io, prog)
    ttnn.synchronize_device(md)
    print(f"L1 poisoned: {nbytes / 1024:.0f} KB from {base:#x} with {pattern:#010x} on all cores")
