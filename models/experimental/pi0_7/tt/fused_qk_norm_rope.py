# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused head split + q/k RMSNorm + split-half RoPE for the expert's 64-row attention (one ttnn.generic_op).

Replaces nlp_create_qkv_heads + rms_norm(q) + rms_norm(k) + rotary_embedding_fused_qk (+ the two K/V fill_cache when
k_out / v_out are the pipeline's [prefix | suffix] buffers). One core per (head, 32-row tile row): 8 q + 4 k + 4 v heads
x 2 tile rows = 32 cores for the expert; with more units than cores (the prefix at 256 rows: 128) some cores run two.
"""

from __future__ import annotations

import struct
from pathlib import Path

import torch
import ttnn

_K = Path(__file__).resolve().parent / "kernels"
_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}  # 32x32 tile (bf8: 1024 mantissas + 64 exponents)


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def signed_sin(sin: torch.Tensor) -> torch.Tensor:
    """sin with its first half negated: x*cos + rotate_half(x)*sin = x*cos + swap_halves(x)*signed_sin."""
    h = sin.shape[-1] // 2
    return torch.cat([-sin[..., :h], sin[..., h:]], -1)


def fused_qk_norm_rope(
    qkv,
    q_w,
    k_w,
    cos,
    sin_signed,
    *,
    n_q,
    n_kv,
    head_dim,
    eps,
    k_out=None,
    v_out=None,
    row_off=0,
    kv_dtype=ttnn.bfloat16,
    kv_merged=False,
):
    """qkv [1,1,M,(n_q+2*n_kv)*head_dim] (tile, interleaved) -> q [1,n_q,M,head_dim], k, v [1,n_kv,M,head_dim].

    q_w / k_w: [1,1,head_dim] norm weights (row 0 of each tile is used). cos / sin_signed: [1,1,M,head_dim].
    k_out / v_out: optional [1,n_kv,R,head_dim] buffers (bf16 or bf8) written at rows [row_off, row_off + M) (row_off % 32 == 0);
    otherwise new L1 tensors of kv_dtype. kv_merged: K and V go to one new [1, 2*n_kv, M, head_dim] tensor (V in heads
    n_kv..), returned as both k and v. Returns (q, k, v)."""
    dev = qkv.device()
    M, W = int(qkv.shape[-2]), int(qkv.shape[-1])
    assert W == (n_q + 2 * n_kv) * head_dim and M % 32 == 0 and head_dim % 64 == 0 and row_off % 32 == 0
    mt, ht, nt = M // 32, head_dim // 32, W // 32
    L1 = ttnn.L1_MEMORY_CONFIG
    q = ttnn.allocate_tensor_on_device(ttnn.Shape([1, n_q, M, head_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, L1)
    if kv_merged:
        assert k_out is None
        k_out = v_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 2 * n_kv, M, head_dim]), kv_dtype, ttnn.TILE_LAYOUT, dev, L1
        )
        row_off = 0
    elif k_out is None:
        k_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, n_kv, M, head_dim]), kv_dtype, ttnn.TILE_LAYOUT, dev, L1)
        v_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, n_kv, M, head_dim]), kv_dtype, ttnn.TILE_LAYOUT, dev, L1)
        row_off = 0
    rt = int(k_out.shape[-2]) // 32  # tile rows per kv head in the destination
    ro = row_off // 32
    assert q_w.memory_config() == k_w.memory_config() and k_out.memory_config() == v_out.memory_config()
    assert k_out.dtype == v_out.dtype

    # (mode, head, tile row): mode 0 = q, 1 = k, 2 = v
    units = [(0, h, r) for h in range(n_q) for r in range(mt)]
    units += [(m, h, r) for m in (1, 2) for h in range(n_kv) for r in range(mt)]
    g = dev.compute_with_storage_grid_size()
    nc = min(len(units), g.x * g.y)  # more units than cores (prefix at 256 rows: 128): some cores run two
    cores = [(i % g.x, i // g.x) for i in range(nc)]
    # merged rectangles, not one range per core: binaries and CB configs then go out by multicast
    core_set = ttnn.num_cores_to_corerangeset(len(cores), g, True)

    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(cores):
        mine = units[i::nc]
        rda, wra = [], []
        for mode, h, r in mine:
            col0 = (h if mode == 0 else n_q + h if mode == 1 else n_q + n_kv + h) * ht
            rda += [r * nt + col0, r * ht, mode, (q_w if mode == 0 else k_w).buffer_address()]
            if mode == 0:
                wra += [q.buffer_address(), (h * mt + r) * ht, 0]
            else:
                dst = k_out if mode == 1 else v_out
                hd = h + n_kv if kv_merged and mode == 2 else h
                wra += [dst.buffer_address(), (hd * rt + ro + r) * ht, mode]
        rd[x][y] = [qkv.buffer_address(), cos.buffer_address(), sin_signed.buffer_address(), len(mine), *rda]
        wr[x][y] = [len(mine), *wra]
        cp[x][y] = [len(mine), *[m for m, _, _ in mine]]

    def cb(idx, n, dtype=ttnn.bfloat16):
        page = _TILE_BYTES[dtype]
        return ttnn.CBDescriptor(
            total_size=n * page,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)],
        )

    cbs = [cb(0, ht), cb(1, ht), cb(2, ht), cb(3, ht), cb(4, 1), cb(16, 4), cb(17, 4, k_out.dtype)]
    cbs += [cb(24, ht), cb(25, 1), cb(26, ht)]
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    desc = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "qk_norm_rope_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[ht, *ta(qkv), *ta(q_w), *ta(cos), *ta(sin_signed)],
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "qk_norm_rope_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[ht, *ta(q), *ta(k_out)],
                runtime_args=wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "qk_norm_rope_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[ht, _f32_bits(1.0 / head_dim), _f32_bits(eps)],
                runtime_args=cp,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
                ),
            ),
        ],
        cbs=cbs,
        semaphores=[],
    )
    ttnn.generic_op([qkv, q_w, k_w, cos, sin_signed, q, k_out, v_out], desc)
    return q, k_out, v_out
