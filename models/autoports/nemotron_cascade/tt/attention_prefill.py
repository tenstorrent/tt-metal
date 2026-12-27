# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused paged append and causal SDPA for one row of a chunked prefill."""

import os
from pathlib import Path

import ttnn

from .attention import key_bits, projection_mode, pv_defines, pv_mode, round_query

KERNELS = Path(__file__).parent / "kernels"


def run(
    mesh, projected, output, aux, metadata, page_table, length, *, wide=True, packed_start=None, paired_output=False
):
    """Use the first position of metadata and row zero of page_table.

    Per-rank BF16 tile shapes are [T,1280], [T,2304] or [T,2560], [T,1024] or [T,2048] and two to four
    [pages,128,128] cache buffers, with T = ceil(length/32)*32.
    """
    from .projection_planes import clipped_planes

    split_mixed = output.shape[-1] == 2048
    dense = paired_output and clipped_planes()
    if dense and (not split_mixed or projection_mode() != 4):
        raise ValueError("Clipped GQA projection requires split Q and output using mode 4")
    split_key = projected.shape[-1] == 2560
    split_value = split_key and len(aux) == 4
    paired_pv = split_value and pv_mode(aux) == 2
    kbits = key_bits() if split_key and projection_mode() == 4 else 0
    rounded = kbits and round_query()
    stream = int(os.getenv("CASCADE_GQA_V_WRITER", "0"))
    if stream not in (0, 1):
        raise ValueError("V stream selection requires 0 or 1")
    if len(aux) != 2 + int(split_key) + int(split_value):
        raise ValueError("Split K and cache buffer count disagree")
    tiles = (length + 31) // 32
    if length < 1 or projected.shape[-1] not in (1280, 2304, 2560) or output.shape[-1] not in (1024, 2048):
        raise ValueError("Expected nonempty prefill with 8 Q heads and one local KV head")
    # Share each 128-token KV read across as many heads as possible while
    # maintaining enough independent work to fill the grid.
    # A 4096-row chunk has 1024 query tiles. Five per traversal leaves
    # 205 traversals for two waves on the full 110-core worker grid.
    aligned = length in (128, 256, 512, 1024)
    share = int(os.getenv("CASCADE_GQA_SHARE", "1"))
    if share not in (0, 1) or share and stream:
        raise ValueError("GQA_SHARE is 0 or 1 and requires the reader to own V")
    share = share and aligned and split_key
    unity = int(os.getenv("CASCADE_UNITY", "0"))
    if unity not in (0, 1, 2):
        raise ValueError("Expected CASCADE_UNITY 0, 1 (accelerated) or 2 (control)")
    fixed = os.getenv("CASCADE_FIXED_PEAK", "1") == "1" if not unity else unity == 1
    fixed_peak = fixed and length in (256, 512, 1024)
    pipeline = int(os.getenv("CASCADE_PV_OVERLAP", "1"))
    if pipeline not in (0, 1):
        raise ValueError("CASCADE_PV_OVERLAP expects 0 or 1")
    pipeline = pipeline and paired_pv and length == 1024
    if pipeline and (not fixed_peak or os.getenv("CASCADE_PV_GRID", "5x0") != "5x0"):
        raise ValueError("Paired PV overlap requires the fixed-peak path and the 5x0 grid")
    long_tails = os.environ.get("CASCADE_LONG_TAILS", "1") == "1" and length in (256, 512, 1024)
    heads = 5 if length == 4096 else 4 if tiles >= 96 or aligned else 2 if tiles >= 48 else 1
    wide = wide and length == 1024
    width = 11 if heads == 5 or wide else 10
    # Small prompt tiles have too few independent queries to fill the grid.
    # Stripe their KV traversal and combine partial online states in L1.
    # Run up to eight complete 128-token waves in one program. Use the same
    # head grouping, page stripes and merge tree as a cached T128 resume.
    lanes = 12 if aligned else max(1, 96 // ((tiles * 8 + heads - 1) // heads))
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(width - 1, 9))])
    cbs = []
    kernels = []
    sem = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(4 if share else 2)]

    def xy(i, j=None):
        c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(i, i if j is None else j))
        return c.x + c.y * 256

    tensors = [projected, output, *aux[:2], metadata, page_table]
    args = [t.buffer_address() for t in tensors]
    if packed_start is not None:
        if packed_start < 0 or packed_start % 128 or length != 128:
            raise ValueError("Expected an aligned 128-token segment")
        if packed_start + length > min(projected.shape[-2], output.shape[-2]):
            raise ValueError("Packed attention outside its allocation")
        # Per-bank base adjustment. All supported tile column counts
        # occupy complete stripes of eight Blackhole DRAM banks.
        args[0] += packed_start // 32 * (projected.shape[-1] // 32 // 8) * 2048
        args[1] += packed_start // 32 * (output.shape[-1] // 32 // 8) * 2048
    args[5:5] = [xy(0), xy(width - 1, 9)]
    args.append(length)
    if split_key:
        tensors.append(aux[2])
        args.append(aux[2].buffer_address())
    if split_value:
        tensors.append(aux[3])
        args.append(aux[3].buffer_address())

    def add_group(begin, end, n, region):
        bf = {0: 1, 1: 16, 2: 8, 3: 1, 4: 8 * n, 5: 32, 6: 32, 7: 8 * n, 8: 8 * n}
        if split_key:
            bf[2] = 12
            if rounded:
                bf[58] = 4 * n
            if n <= 4:
                bf[5] = 64
        if paired_pv:
            bf[59] = 8
        if split_value:
            bf[2] = 16
            # The mask is only needed on the last causal page.
            # One local mask leaves space for two complete V pages.
            bf[7] = 4 * n
            if n <= 4:
                bf[6] = 64
        fp = {9: 4 * n, 10: n, 11: n, 12: 4 * n, 13: n, 14: n, 15: 4 * n, 16: n}
        if wide and n == 2:
            fp[20] = n
            for start in range(24, 36, 3):
                fp.update({start: n, start + 1: n, start + 2: 4 * n})
        elif lanes > 1:
            bf.update({21: 1, 22: 1, 23: 1})
            fp.update({17: n, 18: n, 19: 4 * n, 20: n})
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for mapping, dtype, size in ((bf, ttnn.bfloat16, 2048), (fp, ttnn.float32, 4096)):
            for i, count in mapping.items():
                fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size)
                cbs.append(ttnn.CBDescriptor(total_size=count * size, core_ranges=region, format_descriptors=[fmt]))
                if i in fp and (i != 9 or paired_pv):
                    modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        rt = ttnn.RuntimeArgs()
        for i in range(begin, end):
            peer = i + (12 if i // 12 % 2 == 0 else -12) if i < 96 else i
            rt[i % width][i // width] = [i, *args, *([xy(peer % width, peer // width)] if share else [])]
        configs = {
            "reader": ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
            ),
            "writer": ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
            ),
            "compute": ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
                dst_full_sync_en=True,
            ),
        }
        configs["compute"].unpack_to_dest_mode = modes
        kernels.extend(
            [
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNELS / ("attention_prefill_" + name + ".cpp")),
                    core_ranges=region,
                    defines=[
                        ("Q_HEADS", str(n)),
                        ("BATCH_SIZE", "32"),
                        ("KV_LANES", str(lanes)),
                        ("PREFILL_WORKERS", str(width * 10)),
                        ("ATTENTION", "1"),
                    ]
                    + ([("SPLIT_QUERY", "1")] if projected.shape[-1] >= 2304 else [])
                    + ([("SPLIT_KEY", "1")] if split_key else [])
                    + ([("SPLIT_VALUE", "1")] if split_value else [])
                    + (pv_defines() if paired_pv else [])
                    + ([("GQA_PV_PIPELINE", "1")] if pipeline else [])
                    + ([("GQA_KEY_BITS", str(kbits))] if kbits else [])
                    + ([("GQA_ROUND_QUERY", "1")] if rounded else [])
                    + ([("GQA_V_WRITER", "1")] if split_key and stream else [])
                    + ([("GQA_SHARE", "1")] if share else [])
                    + (
                        [("FACE_SPLIT_BITS", "3"), ("FACE_SPLIT_K", "8")]
                        if projected.shape[-1] >= 2304 and projection_mode() == 4
                        else []
                    )
                    + ([("SPLIT_GQA_POST", "1")] if split_mixed else [])
                    + ([("CLIP_DENSE", "1")] if dense else [])
                    + ([("CASCADE_LONG_TAILS", "1")] if long_tails else [])
                    + ([("CASCADE_FIXED_PEAK", "1")] if fixed_peak else [])
                    + ([("CASCADE_UNITY", "1")] if unity else []),
                    compile_time_args=(
                        ([xy(i) for i in range(10)] + ([xy(10, 0)] if wide else [])) if name == "writer" else []
                    ),
                    runtime_args=rt,
                    config=config,
                )
                for name, config in configs.items()
            ]
        )

    if wide:
        groups = ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 8)),
                ttnn.CoreRange(ttnn.CoreCoord(0, 9), ttnn.CoreCoord(8, 9)),
            ]
        )
        helpers = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(9, 9), ttnn.CoreCoord(10, 9))])
        add_group(0, 108, 4, groups)
        add_group(108, 110, 2, helpers)
    else:
        add_group(0, width * 10, heads, cores)
    desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sem)
    ttnn.generic_op(tensors, desc)
    return output
