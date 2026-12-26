# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused paged append and causal SDPA for one row of a chunked prefill."""

from pathlib import Path

import ttnn

KERNELS = Path(__file__).parent / "kernels"


def run(mesh, projected, output, aux, metadata, page_table, length, *, study=0):
    """Use the first position of metadata and row zero of page_table.

    Per-rank BF16 tile shapes are [T,1280], [T,1024] and two
    [pages,128,128] cache buffers, with T = ceil(length/32)*32.
    """
    tiles = (length + 31) // 32
    if length < 1 or projected.shape[-1] != 1280 or output.shape[-1] != 1024:
        raise ValueError("Expected nonempty prefill with 8 Q heads and one local KV head")
    # Share each 128-token KV read across as many heads as possible while
    # maintaining enough independent work to fill the grid.
    # A 4096-row chunk has 1024 query tiles. Five per traversal leaves
    # 205 traversals for two waves on the full 110-core worker grid.
    heads = 5 if length == 4096 else 4 if tiles >= 96 or length in (128, 1024) else 2 if tiles >= 48 else 1
    width = 11 if heads == 5 else 10
    # Small prompt tiles have too few independent queries to fill the grid.
    # Stripe their KV traversal and combine partial online states in L1.
    # Run eight complete 128-token waves in one program. Use the same
    # head grouping, page stripes and merge tree as a cached T128 resume.
    lanes = 12 if length == 1024 else max(1, 96 // ((tiles * 8 + heads - 1) // heads))
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(width - 1, 9))])
    n = heads
    bf = {0: 1, 1: 16, 2: 8, 3: 1, 4: 8 * n, 5: 32, 6: 32, 7: 8 * n, 8: 8 * n}
    fp = {9: 4 * n, 10: n, 11: n, 12: 4 * n, 13: n, 14: n, 15: 4 * n, 16: n}
    if lanes > 1:
        bf.update({21: 1, 22: 1, 23: 1})
        fp.update({17: n, 18: n, 19: 4 * n, 20: n})
    cbs = []
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for mapping, dtype, size in ((bf, ttnn.bfloat16, 2048), (fp, ttnn.float32, 4096)):
        for i, count in mapping.items():
            fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size)
            cbs.append(ttnn.CBDescriptor(total_size=count * size, core_ranges=cores, format_descriptors=[fmt]))
            if i in fp and i != 9:
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    sem = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(2)]

    def xy(i, j=None):
        c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(i, i if j is None else j))
        return c.x + c.y * 256

    tensors = [projected, output, *aux, metadata, page_table]
    args = [t.buffer_address() for t in tensors]
    args[5:5] = [xy(0), xy(width - 1, 9)]
    rt = ttnn.RuntimeArgs()
    for i in range(width * 10):
        rt[i % width][i // width] = [i, *args, length]
    configs = {
        "reader": ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
        "writer": ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
        "compute": ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
            dst_full_sync_en=bool(study),
        ),
    }
    configs["compute"].unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / ("attention_prefill_" + name + ".cpp")),
            core_ranges=cores,
            defines=[
                ("Q_HEADS", str(heads)),
                ("BATCH_SIZE", "32"),
                ("KV_LANES", str(lanes)),
                ("PREFILL_WORKERS", str(width * 10)),
                ("ATTENTION", "1"),
                ("GQA_PREFILL_STUDY", str(study)),
            ],
            compile_time_args=[xy(i) for i in range(10)] if name == "writer" else [],
            runtime_args=rt,
            config=config,
        )
        for name, config in configs.items()
    ]
    desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sem)
    ttnn.generic_op(tensors, desc)
    return output
