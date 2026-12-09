# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused expert attention (QK^T + mask + softmax + PV + head concat) for the expert's 64 query rows: one generic_op.

The stock path (batched matmul, scale_mask_softmax_in_place, batched matmul, nlp_concat_heads; ~58 us per layer) streams
K/V through few cores. Here the keys are split into C = 12 chunks (flash-decoding style). GQA: the 2 query heads of a kv
head are stacked as 128 rows (4 query tile rows) that share one K/V read. Each kv head gets `split` blocks of 12 cores
(one per key chunk), each block taking 4 / split of the query tile rows. A block is one rectangle inside logical
columns whose NoC columns are contiguous (Blackhole's worker NoC columns jump 7 -> 10; a multicast across the gap hangs):
  - core 0 of a block reads its q rows and multicasts them over the block, then every core reads its V chunk; the reader
    reads the K and mask chunks (from a rotated start page, so cores reading contiguous ranges don't hit the same L1
    bank in lockstep)
  - per query tile row: s = q K^T + mask, m = rowmax, P = exp(scale (s - m)), l = rowsum P, O = P V (unnormalized)
  - partials (O as bf8) go straight into the L1 of the block's combiner cores (one per query tile row and nj output
    tiles); each merges the 12 chunks (rescale to the global max, normalize) and writes the concatenated-heads layout
    [1, 1, M, n_q*Dh] the o projection reads.
The kernel is NoC-bound (~0.3-0.9 TB/s aggregate for many-core reads here): K/V may be bf8 and the mask bf4 to cut bytes.
"""

from __future__ import annotations

import struct
from pathlib import Path

import ttnn

_K = Path(__file__).resolve().parent / "kernels"


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}  # 32x32 tile (+ 64 B shared exponents)


def _cb(idx, n, cores, dtype=ttnn.bfloat16):
    page = _TILE_BYTES[dtype]
    return ttnn.CBDescriptor(
        total_size=n * page,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)],
    )


def _ta(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _desc(name, cores, ct, rt, cfg):
    return ttnn.KernelDescriptor(
        kernel_source=str(_K / name),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=ct,
        runtime_args=rt,
        config=cfg,
    )


def _compute_cfg():
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
    )


def _blocks(split):
    """Core blocks (x0, y0, w, h) of 12 cores, each inside logical columns whose NoC columns are contiguous (Blackhole
    13x10 worker grid minus harvesting: logical columns 0-6 -> NoC 1-7, 7-11 -> NoC 10-14)."""
    left = [(0, 2 * i, 6, 2) for i in range(5)]
    right = [(7, 3 * i, 4, 3) for i in range(3)]
    return (left + right)[: 4 * split]


def fused_ex_attn(q, k, v, mask, *, scale, split=2, nj=2, o_dtype=ttnn.bfloat8_b, memory_config=None):
    """q [1, n_q, M, Dh] (M = 64), k / v [1, n_kv, S, Dh] (bf16 or bf8), mask [1, 1, (n_q/n_kv)*M, S] additive (rows of
    the stacked query heads). Returns softmax(scale * q k^T + mask) v as [1, 1, M, n_q*Dh] (tile, bf16).
    split: core blocks per kv head (each takes 4 / split of the head's query tile rows); nj: output tiles per combiner;
    o_dtype: format of the partial O tiles sent to the combiners. The mask may be bf4 (0 / -1e9 survive block floats).
    """
    dev = q.device()
    _, n_q, M, D = (int(x) for x in q.shape)
    n_kv, S = int(k.shape[1]), int(k.shape[2])
    rep, mt, ht, st = n_q // n_kv, M // 32, D // 32, S // 32
    rows = rep * mt
    rq = rows // split
    C = 12
    cpr = ht // nj  # combiners per query tile row
    ncomb = rq * cpr
    assert rows == 4 and n_kv == 4 and st % C == 0 and ncomb <= C and ht % nj == 0
    assert (int(mask.shape[2]), int(mask.shape[3])) == (rep * M, S), mask.shape
    kc = st // C
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, n_q * D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    blocks = _blocks(split)
    cset = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x0 + w - 1, y0 + hh - 1)) for x0, y0, w, hh in blocks]
    )
    noc = lambda x, y: dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for b, (x0, y0, w, hh) in enumerate(blocks):
        h, qr0 = b // split, (b % split) * rq
        xy = lambda c: (x0 + c % w, y0 + c // w)  # noqa: E731  (logical core of key chunk c)
        a, z = noc(*xy(0)), noc(*xy(C - 1))
        assert z.x - a.x == w - 1 and z.y - a.y == hh - 1, (a, z)  # contiguous NoC rectangle
        comb = [v_ for kk in range(ncomb) for v_ in (noc(*xy(kk)).x, noc(*xy(kk)).y)]
        for c in range(C):
            x, y = xy(c)
            rot = (b * C + c) * 7  # spread the cores' first pages over different L1 banks
            rd[x][y] = [k.buffer_address(), mask.buffer_address(), h, qr0, c * kc, rot]
            r, jq = c // cpr, c % cpr
            qr = qr0 + r
            out0 = (qr % mt) * n_q * ht + (rep * h + qr // mt) * ht + jq * nj
            is_comb = c < ncomb
            wr[x][y] = [
                q.buffer_address(),
                v.buffer_address(),
                out.buffer_address(),
                h,
                qr0,
                c,
                c * kc,
                rot,
                a.x,
                a.y,
                z.x,
                z.y,
                c if is_comb else 0xFF,
                out0,
                *comb,
            ]
            cp[x][y] = [int(is_comb)]
    sc = _f32_bits(scale)
    p = ttnn.ProgramDescriptor(
        kernels=[
            _desc("ex_attn_reader.cpp", cset, [kc, ht, st, rq, *_ta(k), *_ta(mask)], rd, ttnn.ReaderConfigDescriptor()),
            _desc(
                "ex_attn_writer.cpp",
                cset,
                [kc, ht, st, C, nj, rq, 0, 1, *_ta(q), *_ta(v), *_ta(out)],
                wr,
                ttnn.WriterConfigDescriptor(),
            ),
            _desc("ex_attn_compute.cpp", cset, [kc, ht, C, nj, sc, rq], cp, _compute_cfg()),
        ],
        cbs=[
            _cb(0, rq * ht, cset),
            _cb(1, kc * ht, cset, k.dtype),
            _cb(2, kc * ht, cset, v.dtype),
            _cb(3, rq * kc, cset, mask.dtype),
            _cb(4, 1, cset),
            _cb(5, 1, cset),
            _cb(6, C, cset),
            _cb(7, C, cset),
            _cb(8, C * nj, cset, o_dtype),
            _cb(16, 4, cset, o_dtype),
            _cb(17, 2, cset),
            _cb(18, 2, cset),
            _cb(19, 2, cset),
            _cb(24, kc, cset),
            _cb(25, 1, cset),
            _cb(26, kc, cset),
            _cb(27, 1, cset),
            _cb(28, nj, cset),
            _cb(29, 1, cset),
        ],
        semaphores=[
            ttnn.SemaphoreDescriptor(id=0, core_ranges=cset, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=cset, initial_value=0),
        ],
    )
    ttnn.generic_op([q, k, v, mask, out], p)
    return out
