# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fused QKV post-processing for the gated attention, one ttnn.generic_op:

    q, k, v = qk_norm_rope(qkv, cos, sin_signed, gamma_q, gamma_k, num_heads=8, num_kv_heads=2, eps=...)

replaces nlp_create_qkv_heads + q_norm + k_norm + 2 x rotary_embedding_hf (+ the K/V typecasts) with one pass:
per 32-token tile row and head, RMSNorm (zero-centered gamma, fp32 statistics) then the full-width rotate-half
RoPE of the permuted head channels (tt/rope.py wide_rope_permutation), done as a tile swap:
out[t] = n[t] * cos[t] + n[(t + Dt/2) % Dt] * sin_signed[t]; v heads are copied (re-packed to v_dtype).

qkv: [1, 1, N, (nq + 2 nkv) * D] TILE (q heads | k heads | v heads, D channels each, permuted q/k channels).
cos / sin_signed: [1, 1, N, D] TILE from rope.widen_cos_sin(..., signed_sin=True).
gamma_q / gamma_k: [1, 1, 32, D] fp32 TILE (fused_norm.make_gamma of the permuted norm weights).
Returns q [1, nq, N, D] q_dtype, k [1, nkv, N, D] k_dtype, v [1, nkv, N, D] v_dtype (DRAM interleaved).
Kernels: tt/kernels/qk_norm_rope/ (norm part adapted from tt/kernels/add_rms_norm).
"""

from __future__ import annotations

import struct
from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt import placement

TILE = 32
KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "qk_norm_rope"
X_CB, V_CB, COS_CB, SIN_CB, SCALER_CB, GQ_CB, GK_CB = 0, 1, 2, 3, 4, 5, 6
QO_CB, KO_CB, VO_CB, SQ_CB, RSTD_CB, Y_CB = 16, 17, 18, 24, 25, 26
_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576, ttnn.float32: 4096}


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _cb(index, num_pages, dtype, cores):
    page = _TILE_BYTES[dtype]
    return ttnn.CBDescriptor(
        total_size=num_pages * page,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


def _accessor(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _split_rows(device, num_units):
    grid = device.compute_with_storage_grid_size()
    _, all_cores, group_1, _, per_core_1, per_core_2 = ttnn.split_work_to_cores(grid, num_units, True)
    n_group_1 = group_1.num_cores()
    work, start = [], 0
    for i, core in enumerate(ttnn.corerange_to_cores(all_cores, row_wise=True)):
        n = per_core_1 if i < n_group_1 else per_core_2
        work.append((core, n, start))
        start += n
    return all_cores, work


def qk_norm_rope(
    qkv,
    cos,
    sin_signed,
    gamma_q,
    gamma_k,
    *,
    num_heads: int,
    num_kv_heads: int,
    eps: float,
    q_dtype=ttnn.bfloat16,
    k_dtype=ttnn.bfloat16,
    v_dtype=ttnn.bfloat16,
    dbg: int = 0,
    rows_per_batch: int | None = None,
    fidelity: str = "hifi4",
    split: str = "units",
    fma: bool = False,
):
    """rows_per_batch: S (tokens per batch row, multiple of 32) -> outputs in batched layout
    q [B, nq, S, D], k/v [B, nkv, S, D] (B = N / S); None -> packed [1, h, N, D]."""
    n_rows, width = qkv.shape[-2], qkv.shape[-1]
    d = cos.shape[-1]
    if width != (num_heads + 2 * num_kv_heads) * d or n_rows % TILE or d % (2 * TILE):
        raise ValueError(f"qk_norm_rope: qkv {tuple(qkv.shape)} vs heads {num_heads}+2x{num_kv_heads} of {d}")
    if cos.shape[-2] != n_rows or sin_signed.shape[-2] != n_rows:
        raise ValueError("qk_norm_rope: cos/sin rows must match qkv rows")
    dt, rt = d // TILE, n_rows // TILE
    device = qkv.device()
    dram = ttnn.DRAM_MEMORY_CONFIG
    s_rows = rows_per_batch or n_rows
    if n_rows % s_rows or s_rows % TILE:
        raise ValueError(f"qk_norm_rope: rows_per_batch {s_rows} must divide {n_rows} and be tile aligned")
    nb = n_rows // s_rows
    rs = s_rows // TILE if rows_per_batch else 0

    def alloc(h, dtype):
        mem = placement.mem(device, (nb, h, s_rows, d), dtype, "kv") if placement.KV_L1 else dram
        return ttnn.allocate_tensor_on_device(ttnn.Shape([nb, h, s_rows, d]), dtype, ttnn.TILE_LAYOUT, device, mem)

    q, k, v = alloc(num_heads, q_dtype), alloc(num_kv_heads, k_dtype), alloc(num_kv_heads, v_dtype)

    # work = flat units u = row * HPR + head (HPR = nq + 2 nkv). "units": balanced over all cores
    # (512 tile rows on 120 cores = 5 vs 4.27 rows per core before); "rows": whole tile rows per core (old split).
    hpr = num_heads + 2 * num_kv_heads
    if split == "units":
        cores, work = _split_rows(device, rt * hpr)
    else:
        cores, work = _split_rows(device, rt)
        work = [(c, cnt * hpr, start * hpr) for c, cnt, start in work]
    cbs = [
        _cb(X_CB, 2 * dt, qkv.dtype, cores),
        _cb(V_CB, 2 * dt, qkv.dtype, cores),
        _cb(COS_CB, 2 * dt, cos.dtype, cores),
        _cb(SIN_CB, 2 * dt, sin_signed.dtype, cores),
        _cb(SCALER_CB, 1, ttnn.bfloat16, cores),
        _cb(GQ_CB, dt, gamma_q.dtype, cores),
        _cb(GK_CB, dt, gamma_k.dtype, cores),
        _cb(QO_CB, 2 * dt, q_dtype, cores),
        _cb(KO_CB, 2 * dt, k_dtype, cores),
        _cb(VO_CB, 2 * dt, v_dtype, cores),
        _cb(SQ_CB, dt, ttnn.float32, cores),
        _cb(RSTD_CB, 1, ttnn.float32, cores),
        _cb(Y_CB, dt, ttnn.bfloat16, cores),
    ]
    tables = placement.active() and placement.NR_TABLES
    if tables:
        cbs.append(_cb(28, 2 * dt, ttnn.bfloat16, cores))
    addrs = [t.buffer_address() for t in (qkv, cos, sin_signed, gamma_q, gamma_k)]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[
            dt,
            num_heads,
            num_kv_heads,
            *_accessor(qkv),
            *_accessor(cos),
            *_accessor(sin_signed),
            *_accessor(gamma_q),
            *_accessor(gamma_k),
        ],
        runtime_args=[((c.x, c.y), [*addrs, cnt, start]) for c, cnt, start in work],
        config=ttnn.ReaderConfigDescriptor(),
    )
    out_addrs = [t.buffer_address() for t in (q, k, v)]
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[dt, num_heads, num_kv_heads, rt, rs, *_accessor(q), *_accessor(k), *_accessor(v)],
        runtime_args=[((c.x, c.y), [*out_addrs, cnt, start]) for c, cnt, start in work],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[dt, num_heads, num_kv_heads, _f32_bits(1.0 / d), _f32_bits(eps), dbg, int(fma), int(tables)],
        runtime_args=[((c.x, c.y), [cnt, start]) for c, cnt, start in work],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity={
                "hifi4": ttnn.MathFidelity.HiFi4,
                "hifi2": ttnn.MathFidelity.HiFi2,
                "lofi": ttnn.MathFidelity.LoFi,
            }[fidelity],
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        ),
    )
    ttnn.generic_op(
        [qkv, cos, sin_signed, gamma_q, gamma_k, q, k, v],
        ttnn.ProgramDescriptor(kernels=[reader, writer, compute], cbs=cbs),
    )
    return q, k, v
