# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Stock decode linear (M=32) builder for the Qwen4 per-chip TP4 dense shapes (B2-HCDENSE part B, passes P0/P1).

Variants (b1-peaks naming): ``inter`` = interleaved ttnn.linear (DRAM weight + activation); ``sh1_<nc>[_<ibw>]`` = main's
DRAM-sharded decode matmul, one reader per bank, activation width-sharded over ``nc`` L1 cores; ``pipe<2|3>_<nc>[_<ibw>]`` = the
multi-core DRAM-sharded pipeline with 2/3 readers per bank (in0_block_w = K tiles per streamed weight block).
"""
from __future__ import annotations

import math

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import (  # dm = main's decode_matmul.py, loaded in place
    DTYPES,
    dm,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import TILE_BYTES


def fidelity_ckc(dev, dtype_name):
    fid = dm.dense_math_fidelity_name(DTYPES[dtype_name])  # HiFi4 / HiFi2 / LoFi for bf16 / bf8 / bf4, fp32 accumulate
    return fid, ttnn.init_device_compute_kernel_config(
        dev.arch(),
        math_fidelity=getattr(ttnn.MathFidelity, fid),
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def valid_ncs(k: int, cap: int = 64):
    """Activation storage-core counts dram_sharded_matmul_configs admits for K: whole tiles per core, rectangular over 8 cols."""
    out = []
    for nc in (1, 2, 4, 8, 16, 24, 32, 48, 64):
        if nc <= cap and k % (32 * nc) == 0 and (nc <= 8 or nc % 8 == 0):
            out.append(nc)
    return out


def nominal_bytes(k, n, dtype_name):
    return math.ceil(k / 32) * math.ceil(n / 32) * TILE_BYTES[dtype_name]


def streamed_bytes(dev, k, n, dtype_name):
    banks = dm._dram_bank_count(dev)
    return math.ceil(k / 32) * dm.bank_tiles(dev, k, n) * banks * TILE_BYTES[dtype_name]


def build(dev, x_t: torch.Tensor, w_t: torch.Tensor, dtype_name: str, variant: str, out_dtype=ttnn.bfloat16):
    """-> (fn, weight tensor, input tensor, meta). fn() returns the DRAM or L1-sharded output (caller frees)."""
    k, n = w_t.shape[-2], w_t.shape[-1]
    dt = DTYPES[dtype_name]
    fid, ckc = fidelity_ckc(dev, dtype_name)
    x = ttnn.from_torch(
        x_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    meta = dict(K=k, N=n, dtype=dtype_name, fid=fid, variant=variant, nominal_bytes=nominal_bytes(k, n, dtype_name))
    if variant == "inter":
        w = ttnn.from_torch(w_t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        meta["streamed_bytes"] = meta["nominal_bytes"]
        return (
            (
                lambda: ttnn.linear(
                    x, w, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=out_dtype, compute_kernel_config=ckc
                )
            ),
            w,
            x,
            meta,
        )
    kind, nc, *bw = variant.split("_")
    nc = int(nc)
    w = ttnn.from_torch(
        w_t,
        dtype=dt,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=dm.dram_sharded_weight_memory_config(dev, k, n),
    )
    act_mc, pc = dm.dram_sharded_matmul_configs(dev, k, n, num_cores=nc)
    ibw = int(bw[0]) if bw else pc.in0_block_w
    if kind.startswith("pipe"):
        pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=ibw,
            per_core_M=1,
            per_core_N=pc.per_core_N,
            fused_activation=None,
            num_workers_per_dram_bank=int(kind[4:]),
            use_multicore_pipeline=True,
        )
    elif bw:
        pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=ibw, per_core_M=1, per_core_N=pc.per_core_N, fused_activation=None
        )
    xs = ttnn.to_memory_config(x, act_mc)
    meta.update(nc=nc, in0_block_w=ibw, streamed_bytes=streamed_bytes(dev, k, n, dtype_name))
    return (
        (
            lambda: ttnn.linear(
                xs,
                w,
                program_config=pc,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                dtype=out_dtype,
                compute_kernel_config=ckc,
            )
        ),
        w,
        xs,
        meta,
    )
