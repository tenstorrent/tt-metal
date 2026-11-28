# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Single-core bench of indexer_fused's FIN combine + key LayerNorm (a_kfin + a_ln).

Inputs live in sharded L1 on one core: the fp32 k partial (R x 4 tiles), two bf16 arrivals, gamma / beta (bf16,
row 0 valid). The compute kernel runs FIN (partial + both arrivals -> cb_k_sum) then the LayerNorm ITERS times;
device zones FIN / LN time every iteration.
"""

import os
import struct
from pathlib import Path

import ttnn

KDIR = Path(__file__).parent / "kernels"

CB_GAMMA, CB_BETA, CB_SCALER, CB_LAND_FWD, CB_LAND_BWD = 8, 9, 10, 11, 12
CB_K_PARTIAL, CB_K_SUM, CB_K_CENT, CB_LN_STAT, CB_K_CACHE, CB_K_SQ, CB_IDENT = 15, 18, 19, 20, 21, 22, 23

# name -> (VARIANT id, ln_stat pages per row, uses cb_k_sq)
VARIANTS = {
    "baseline": (0, 3, False),
    "helpers_fused": (1, 2, True),
    "raw_affine": (2, 2, True),
    "raw_recompute": (3, 2, False),
    "rsqrt_fused_C": (4, 2, False),
    "rsqrt_fused_RC": (5, 2, False),
    "five_phase": (6, 2, True),
    "rsqrt_fused_C_fast": (7, 2, False),
    "sfpu2": (8, 2, False),
    "sfpu1": (9, 2, False),
    "sfpu2l": (10, 2, False),
    "sfpu2_g2": (11, 2, False),
    "sfpu1_g2": (12, 2, False),
    "sfpu2l_g2": (13, 2, False),
    "sfpu1_lm": (14, 2, False),
    "sfpu2l_lm": (15, 2, False),
}
SFPU_VARIANTS = {k for k, v in VARIANTS.items() if v[0] >= 8}


def core():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])


def shard_cfg(rows):
    return ttnn.create_sharded_memory_config(
        shape=(rows, 128),
        core_grid=core(),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _scratch(cb, dtype, pages):
    size = ttnn.tile_size(dtype)
    fmt = ttnn.CBFormatDescriptor(buffer_index=cb, data_format=dtype, page_size=size)
    return ttnn.CBDescriptor(total_size=size * pages, core_ranges=core(), format_descriptors=[fmt])


def _f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def program(tensors, out, *, variant, R, iters, eps=1e-6, phases=False, fin_mode=0, fin_only=False, land_u2d=False):
    vid, stat_rows, uses_sq = VARIANTS[variant]
    partial, lfwd, lbwd, gamma, beta, ident = tensors
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(CB_K_PARTIAL, partial),
        ttnn.cb_descriptor_from_sharded_tensor(CB_LAND_FWD, lfwd),
        ttnn.cb_descriptor_from_sharded_tensor(CB_LAND_BWD, lbwd),
        ttnn.cb_descriptor_from_sharded_tensor(CB_GAMMA, gamma),
        ttnn.cb_descriptor_from_sharded_tensor(CB_BETA, beta),
        ttnn.cb_descriptor_from_sharded_tensor(CB_K_CACHE, out),
        _scratch(CB_SCALER, ttnn.bfloat16, 1),
        _scratch(CB_K_SUM, ttnn.float32, 4 * R),
        _scratch(CB_K_CENT, ttnn.float32, 4 * R),
        _scratch(CB_LN_STAT, ttnn.float32, stat_rows * R),
    ]
    if fin_mode >= 6:
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_IDENT, ident))
    if uses_sq:
        cbs.append(_scratch(CB_K_SQ, ttnn.float32, 4 * R))
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_K_PARTIAL] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if variant in SFPU_VARIANTS:
        modes[CB_K_SUM] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if land_u2d:
        modes[CB_LAND_FWD] = ttnn.UnpackToDestMode.UnpackToDestFp32
        modes[CB_LAND_BWD] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
    )
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "ln_compute.cpp"),
        core_ranges=core(),
        compile_time_args=[R, iters, _f32_bits(eps), vid, fin_mode, int(fin_only)],
        defines=([("LN_PHASES", "1")] if phases else [])
        + ([("LN_NO_TAIL", "1")] if os.environ.get("LN_NO_TAIL") else [])
        + ([("LN_TAIL_SRCA_CENT", "1")] if os.environ.get("LN_TAIL_SRCA_CENT") else [])
        + ([("LN_MM_BLOCK", "1")] if os.environ.get("LN_MM_BLOCK") else []),
        config=cfg,
    )
    scaler = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "ln_scaler.cpp"),
        core_ranges=core(),
        compile_time_args=[],
        config=ttnn.ReaderConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[scaler, compute], semaphores=[], cbs=cbs)


def run(
    tensors, *, variant, R, iters, out_dtype=ttnn.bfloat8_b, phases=False, fin_mode=0, fin_only=False, land_u2d=False
):
    dev = tensors[0].device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([32 * R, 128]), out_dtype, ttnn.TILE_LAYOUT, dev, shard_cfg(32 * R))
    desc = program(
        tensors,
        out,
        variant=variant,
        R=R,
        iters=iters,
        phases=phases,
        fin_mode=fin_mode,
        fin_only=fin_only,
        land_u2d=land_u2d,
    )
    return ttnn.generic_op([*tensors, out], desc)
