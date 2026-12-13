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


def _desc(name, cores, ct, rt, cfg, defines=()):
    return ttnn.KernelDescriptor(
        kernel_source=str(_K / name),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=ct,
        defines=list(defines),
        runtime_args=rt,
        config=cfg,
    )


def _exa_bits(exp_approx):
    """exp_approx: bool, or (partials, combine)"""
    p, c = exp_approx if isinstance(exp_approx, tuple) else (exp_approx, exp_approx)
    return int(p) | int(c) << 1


def _compute_cfg(fidelity):
    return ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False)


def _blocks(dev, C, n):
    """n core blocks (x0, y0, w, h) of C cores, each inside a run of logical columns whose NoC columns are contiguous
    (Blackhole: logical columns 0-6 -> NoC 1-7, 7-11 -> NoC 10-14); per run, the block shape that fits the most."""
    g = dev.compute_with_storage_grid_size()
    nx = [dev.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x for x in range(g.x)]
    runs, x0 = [], 0
    for x in range(1, g.x + 1):
        if x == g.x or nx[x] != nx[x - 1] + 1:
            runs.append((x0, x - x0))
            x0 = x
    out = []
    for x0, rw in runs:
        shapes = [(w, C // w) for w in range(1, rw + 1) if C % w == 0 and C // w <= g.y]
        if not shapes:
            continue
        w, h = max(shapes, key=lambda s: (rw // s[0]) * (g.y // s[1]))
        out += [(x0 + i * w, j * h, w, h) for j in range(g.y // h) for i in range(rw // w)]
    assert len(out) >= n, (C, n, out)
    return out[:n]


def fused_ex_attn(
    q,
    k,
    v,
    mask,
    *,
    scale,
    split=2,
    nj=2,
    C=12,
    kt=None,
    o_dtype=ttnn.bfloat8_b,
    out_dtype=ttnn.bfloat16,
    fidelity=ttnn.MathFidelity.HiFi2,
    exp_approx=True,
    v_head0=0,
    memory_config=None,
    prefetch=None,
    pf_split=0.5,
    kv_out=None,
):
    """q [1, n_q, M, Dh], k / v [1, n_kv, S, Dh] (bf16 or bf8), mask [1, 1, (n_q/n_kv)*M or M, S] additive (rows of the
    stacked query heads, or one copy shared by them). Returns softmax(scale * q k^T + mask) v as [1, 1, M, n_q*Dh]
    (tile, out_dtype). C: key chunks (cores per block); split: core blocks per kv head (each takes 1 / split of the head's
    stacked query tile rows); nj: output tiles per combiner; o_dtype: format of the partial O tiles sent to the
    combiners; out_dtype: the result's format; kt: key tiles attended (the first kt of S / 32: keys past them are skipped, e.g. padding);
    fidelity / exp_approx: matmul fidelity and fast approximate exp (a bool, or (partials, combine)). The mask may be bf4 (0 / -1e9 survive
    block floats).
    prefetch: (w, dummy bytes, landing bytes, {logical (x, y): (bank, offset)}) from fused_pmlp.prefetch_spec: every
    core of the grid also reads its DRAM block into a landing CB listed right after a dummy region (this program's own
    CBs, then a filler), so the next
    program finds it at the same L1 address (the attention cores after their own reads, pf_split of it on the writer /
    NOC0 and the rest on the reader; the other cores in a prefetch-only kernel).
    kv_out: (k_out, v_out) [1, n_kv, S', Dh] in k's dtype (S' <= kt * 32): the first block of each kv head also writes
    its K / V chunk's key tiles below S' / 32 there (the sequence-parallel prefix's trimmed K / V, instead of slices).
    """
    dev = q.device()
    _, n_q, M, D = (int(x) for x in q.shape)
    # v_head0 > 0: k and v are one [1, 2 * n_kv, S, Dh] tensor (K heads first, V from head v_head0 = n_kv)
    n_kv, S = (v_head0 or int(k.shape[1])), int(k.shape[2])
    assert not v_head0 or (k is v and int(k.shape[1]) == 2 * v_head0)
    rep, mt, ht, st = n_q // n_kv, M // 32, D // 32, S // 32
    rows = rep * mt
    rq = rows // split
    cpr = ht // nj  # combiners per query tile row
    ncomb = rq * cpr
    kt = kt or st
    assert rows % split == 0 and kt <= st and kt % C == 0 and ncomb <= C and ht % nj == 0, (rows, split, kt, C, ncomb)
    assert int(mask.shape[2]) in (rep * M, M) and int(mask.shape[3]) == S, mask.shape
    mr = int(mask.shape[2]) // 32
    kc = kt // C
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, n_q * D]), out_dtype, ttnn.TILE_LAYOUT, dev, mc)
    blocks = _blocks(dev, C, n_kv * split)
    cset = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x0 + w - 1, y0 + hh - 1)) for x0, y0, w, hh in blocks]
    )
    noc = lambda x, y: dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
    rdl, wrl, cp = {}, {}, ttnn.RuntimeArgs()
    for b, (x0, y0, w, hh) in enumerate(blocks):
        h, qr0 = b // split, (b % split) * rq
        xy = lambda c: (x0 + c % w, y0 + c // w)  # noqa: E731  (logical core of key chunk c)
        a, z = noc(*xy(0)), noc(*xy(C - 1))
        assert z.x - a.x == w - 1 and z.y - a.y == hh - 1, (a, z)  # contiguous NoC rectangle
        comb = [v_ for kk in range(ncomb) for v_ in (noc(*xy(kk)).x, noc(*xy(kk)).y)]
        for c in range(C):
            x, y = xy(c)
            rot = (b * C + c) * 7  # spread the cores' first pages over different L1 banks
            rdl[(x, y)] = [k.buffer_address(), mask.buffer_address(), h, qr0, c * kc, rot]
            r, jq = c // cpr, c % cpr
            qr = qr0 + r
            out0 = (qr % mt) * n_q * ht + (rep * h + qr // mt) * ht + jq * nj
            is_comb = c < ncomb
            wrl[(x, y)] = [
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
    kv_def, rd_ct, wr_ct = [], [], []
    if kv_out is not None:
        so = int(kv_out[0].shape[2]) // 32
        assert so <= kt and all(tuple(t.shape) == (1, n_kv, so * 32, D) and t.dtype == k.dtype for t in kv_out)
        kv_def, rd_ct, wr_ct = [("KVOUT", "1")], [so, *_ta(kv_out[0])], [so, *_ta(kv_out[1])]
    pf_kernels, pf_cbs, pf_def = [], [], []
    if prefetch is not None:
        pw, dummy, land, where = prefetch
        tbw = 1088
        g = dev.compute_with_storage_grid_size()
        allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        pf_cbs = [
            ttnn.CBDescriptor(
                total_size=dummy,
                core_ranges=allc,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=30, data_format=ttnn.bfloat16, page_size=2048)
                ],
            ),
            ttnn.CBDescriptor(
                total_size=land,
                core_ranges=allc,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=31, data_format=pw.dtype, page_size=tbw)],
            ),
        ]
        pf_def = [("PF", "1")]
        cut = int(land // tbw * pf_split) * tbw
        for xy in rdl:
            bank, off = where[xy]
            wrl[xy] += [pw.buffer_address(), bank, off, 0, cut]
            rdl[xy] += [pw.buffer_address(), bank, off, cut, land]
        rest = [c for c in where if c not in rdl]
        if rest:
            pr = ttnn.RuntimeArgs()
            for x, y in rest:
                pr[x][y] = [pw.buffer_address(), *where[(x, y)]]
            pf_kernels = [
                _desc(
                    "dram_prefetch.cpp",
                    ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in rest]),
                    [land // tbw, 0, 31],
                    pr,
                    ttnn.ReaderConfigDescriptor(),
                )
            ]
    if kv_out is not None:  # one writer per (kv head, key chunk): the head's first block
        for b, (x0, y0, w, hh) in enumerate(blocks):
            for c in range(C):
                xy = (x0 + c % w, y0 + c // w)
                rdl[xy] += [kv_out[0].buffer_address(), int(b % split == 0)]
                wrl[xy] += [kv_out[1].buffer_address(), int(b % split == 0)]
    rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (x, y), a_ in rdl.items():
        rd[x][y] = a_
    for (x, y), a_ in wrl.items():
        wr[x][y] = a_
    sc = _f32_bits(scale)
    attn_cbs = [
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
        _cb(19, 2, cset, out_dtype),
        _cb(24, kc, cset),
        _cb(25, 1, cset),
        _cb(26, kc, cset),
        _cb(27, 1, cset),
        _cb(28, nj, cset),
        _cb(29, 1, cset),
    ]
    if pf_cbs:  # the attention's own CBs sit inside the dummy region: the filler is the rest of it
        used = sum(int(c.total_size) for c in attn_cbs)
        assert used <= dummy, (used, dummy)
        pf_cbs[0] = ttnn.CBDescriptor(
            total_size=dummy - used,
            core_ranges=pf_cbs[0].core_ranges,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=30, data_format=ttnn.bfloat16, page_size=16)],
        )
    p = ttnn.ProgramDescriptor(
        kernels=[
            _desc(
                "ex_attn_reader.cpp",
                cset,
                [kc, ht, st, rq, mr, *_ta(k), *_ta(mask), *rd_ct],
                rd,
                ttnn.ReaderConfigDescriptor(),
                pf_def + kv_def,
            ),
            _desc(
                "ex_attn_writer.cpp",
                cset,
                [kc, ht, st, C, nj, rq, 0, 1, rows, *_ta(q), *_ta(v), *_ta(out), v_head0, *wr_ct],
                wr,
                ttnn.WriterConfigDescriptor(),
                pf_def + kv_def,
            ),
            _desc(
                "ex_attn_compute.cpp", cset, [kc, ht, C, nj, sc, rq, _exa_bits(exp_approx)], cp, _compute_cfg(fidelity)
            ),
            *pf_kernels,
        ],
        cbs=attn_cbs + pf_cbs,
        semaphores=[
            ttnn.SemaphoreDescriptor(id=0, core_ranges=cset, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=cset, initial_value=0),
        ],
    )
    ttnn.generic_op([q, k, v, mask, out, *(kv_out or ())], p)
    return out
