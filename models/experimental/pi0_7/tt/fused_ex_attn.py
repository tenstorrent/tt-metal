# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused expert attention (QK^T + mask + softmax + PV + head concat) for the expert's 64 query rows: one generic_op.

The stock path (batched matmul, scale_mask_softmax_in_place, batched matmul, nlp_concat_heads; ~58 us per layer) streams
K/V through few cores. Here the keys are split into C = 12 chunks (flash-decoding style). GQA: the 2 query heads of a kv
head are stacked as 128 rows (4 query tile rows) that share one K/V read. Each kv head gets a 6 x 2 block of cores, one
per key chunk, inside logical columns 0-5 (Blackhole's worker NoC columns jump 7 -> 10; a multicast across the gap hangs):
  - core (h, 0) reads the head's q rows and multicasts them over the block; every core reads its K / V / mask chunk
    (from a rotated start page, so cores reading contiguous ranges don't hit the same L1 bank in lockstep)
  - per query tile row: s = q K^T + mask, m = rowmax, P = exp(scale (s - m)), l = rowsum P, O = P V (unnormalized)
  - partials go straight into the L1 of the block's 8 combiner cores (one per query tile row and half of head_dim);
    each merges the 12 chunks (rescale to the global max, normalize) and writes the concatenated-heads layout
    [1, 1, M, n_q*Dh] the o projection reads.
"""

from __future__ import annotations

import struct
from pathlib import Path

import ttnn

_K = Path(__file__).resolve().parent / "kernels"


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _cb(idx, n, cores, tb=2048):
    return ttnn.CBDescriptor(
        total_size=n * tb,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=tb)],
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


def fused_ex_attn(q, k, v, mask, *, scale, memory_config=None):
    """q [1, n_q, M, Dh] (M = 64), k / v [1, n_kv, S, Dh], mask [1, 1, (n_q/n_kv)*M, S] additive (rows of the stacked
    query heads). Returns softmax(scale * q k^T + mask) v as [1, 1, M, n_q*Dh] (tile, bf16)."""
    dev = q.device()
    _, n_q, M, D = (int(x) for x in q.shape)
    n_kv, S = int(k.shape[1]), int(k.shape[2])
    rep, mt, ht, st = n_q // n_kv, M // 32, D // 32, S // 32
    g = dev.compute_with_storage_grid_size()
    BW, BH = 6, 2
    C = BW * BH
    nj = ht // 2
    assert rep * mt == 4 and st % C == 0 and n_kv * BH <= g.y and ht % 2 == 0
    assert (int(mask.shape[2]), int(mask.shape[3])) == (rep * M, S), mask.shape
    kc = st // C
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, n_q * D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    cset = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BW - 1, n_kv * BH - 1))])
    noc = lambda x, y: dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
    xy = lambda h, c: (c % BW, h * BH + c // BW)  # noqa: E731  (logical core of chunk c of head h)
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for h in range(n_kv):
        a, b = noc(*xy(h, 0)), noc(*xy(h, C - 1))
        assert b.x - a.x == BW - 1 and b.y - a.y == BH - 1, (a, b)  # contiguous NoC rectangle
        mcast = [a.x, a.y, b.x, b.y]
        comb = [v_ for kk in range(8) for v_ in (noc(*xy(h, kk)).x, noc(*xy(h, kk)).y)]
        for c in range(C):
            x, y = xy(h, c)
            rot = (h * C + c) * 7  # spread the cores' first pages over different L1 banks
            rd[x][y] = [k.buffer_address(), mask.buffer_address(), h, c * kc, rot]
            is_comb = c < 8
            qr, jh = c // 2, c % 2
            out0 = (qr % mt) * n_q * ht + (rep * h + qr // mt) * ht + jh * nj
            wr[x][y] = [
                q.buffer_address(),
                v.buffer_address(),
                out.buffer_address(),
                h,
                c,
                c * kc,
                rot,
                *mcast,
                c if is_comb else 0xFF,
                out0,
                *comb,
            ]
            cp[x][y] = [int(is_comb)]
    sc = _f32_bits(scale)
    p = ttnn.ProgramDescriptor(
        kernels=[
            _desc("ex_attn_reader.cpp", cset, [kc, ht, st, *_ta(k), *_ta(mask)], rd, ttnn.ReaderConfigDescriptor()),
            _desc(
                "ex_attn_writer.cpp",
                cset,
                [kc, ht, st, C, nj, 0, 1, *_ta(q), *_ta(v), *_ta(out)],
                wr,
                ttnn.WriterConfigDescriptor(),
            ),
            _desc("ex_attn_compute.cpp", cset, [kc, ht, C, nj, sc], cp, _compute_cfg()),
        ],
        cbs=[
            _cb(0, 4 * ht, cset),
            _cb(1, kc * ht, cset),
            _cb(2, kc * ht, cset),
            _cb(3, 4 * kc, cset),
            _cb(4, 1, cset),
            _cb(5, 1, cset),
            _cb(6, C, cset),
            _cb(7, C, cset),
            _cb(8, C * nj, cset),
            _cb(16, 4, cset),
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
