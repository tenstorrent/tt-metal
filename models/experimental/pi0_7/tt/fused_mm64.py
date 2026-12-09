# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""[64, K] x [K, N] (the expert's qkv) with its weights already in L1, read there by the program before it.

The fused up|gate kernels (kernels/ugg_*.cpp, GEGLU = 0): h is multicast once from one core in K chunks, and each of
the 64 cores accumulates its NCOL output columns in DST over all of K. The weights do not live in L1 between layers
(no room next to the L1 MLP weights and K/V): the fused_down program right before reads each core's K x NCOL tiles from
DRAM (shard_cols: one contiguous block per core, round-robin over the banks) into a landing CB that both programs list
at the same position, so this kernel finds them at the same L1 address (see fused_down.prefetch_plan).

The 64 cores are outside the 8 x 5 grid of the residual stream and its norm kernel, so a norm program can prefetch
onto them too: columns 8-11 and rows 5-8 of columns 0-5 (two NoC-contiguous multicast rectangles; the old rows 5-7 of
columns 0-7 crossed the NoC column jump and took 4)."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import torch
import ttnn

_K = Path(__file__).resolve().parent / "kernels"
NCOL = 2
_CORES2 = os.environ.get("PI07_MM64_CORES2", "1") == "1"
# PI07_MM64_DUAL=1: fused_mm64_qk multicasts h on both NoCs (reader + writer of the sender core): 1 chip 52.0 vs
# 56.3 us chain, but it hangs inside the 16-chip pipeline (like the earlier multi-sender multicasts), so off
_DUAL = os.environ.get("PI07_MM64_DUAL", "0") == "1"


def mm64_cores(dev):
    """the 64 logical cores, in output-column order (core i owns columns i * NCOL ..)"""
    g = dev.compute_with_storage_grid_size()
    assert (g.x, g.y) == (12, 10), (g.x, g.y)
    if (
        _CORES2
    ):  # two NoC-contiguous rectangles (logical x 6 -> 7 is a NoC column jump): 2 multicasts per h chunk, not 4
        return [(x, y) for y in range(10) for x in range(8, 12)] + [(x, y) for y in range(5, 9) for x in range(6)]
    return [(x, y) for y in range(10) for x in range(8, 12)] + [(x, y) for y in range(5, 8) for x in range(8)]


def _tile_bytes(dt):
    return {ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048, ttnn.float32: 4096}[dt]


def shard_cols(w, dev, dtype=ttnn.bfloat8_b):
    """w [K, N] torch -> DRAM width-sharded: core i's [K, NCOL] columns as one contiguous k-major block (tile (k, c) at
    k * NCOL + c) in bank i % 8, slot i // 8."""
    K, N = w.shape[-2], w.shape[-1]
    cores = mm64_cores(dev)
    nb = dev.dram_grid_size().x
    assert N == len(cores) * NCOL * 32, (N, len(cores))
    per = -(-len(cores) // nb)
    out = torch.zeros(per * K, nb * NCOL * 32, dtype=w.dtype)
    w = w.reshape(K, N)
    for i in range(len(cores)):
        b, s = i % nb, i // nb
        out[s * K : (s + 1) * K, b * NCOL * 32 : (b + 1) * NCOL * 32] = w[:, i * NCOL * 32 : (i + 1) * NCOL * 32]
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nb - 1, 0))]),
            [per * K, NCOL * 32],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    return ttnn.from_torch(out[None, None], dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)


def core_set(cores):
    """cores as few rectangles: one range per core made the program launch ~17 us slower (dispatch is per range)"""
    rows = {}
    for x, y in cores:
        rows.setdefault(y, []).append(x)
    rects = []
    for y in sorted(rows):
        xs = sorted(rows[y])
        runs, a = [], xs[0]
        for i in range(1, len(xs) + 1):
            if i == len(xs) or xs[i] != xs[i - 1] + 1:
                runs.append((a, xs[i - 1]))
                if i < len(xs):
                    a = xs[i]
        for a, b in runs:
            q = next((q for q in rects if q[3] == y - 1 and (q[0], q[2]) == (a, b)), None)
            if q is not None:
                q[3] = y
            else:
                rects.append([a, y, b, y])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, y0), ttnn.CoreCoord(b, y1)) for a, y0, b, y1 in rects])


def landing_cb(dev, w, idx):
    """the landing CB for w (from shard_cols) on the 64 cores: K / 32 * NCOL tiles"""
    per = -(-len(mm64_cores(dev)) // dev.dram_grid_size().x)
    kt = int(w.memory_config().shard_spec.shape[0]) // 32 // per
    tb = _tile_bytes(w.dtype)
    return kt * NCOL, ttnn.CBDescriptor(
        total_size=kt * NCOL * tb,
        core_ranges=core_set(mm64_cores(dev)),
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=w.dtype, page_size=tb)],
    )


def prefetch_kernels(dev, w, t0, t1, idx):
    """kernel descriptors reading tiles t0 .. t1 of each core's w block into landing CB idx, half on each NoC, for a
    program that does nothing else on the 64 cores (fused_res_norm)"""
    tiles, args, _ = prefetch_plan(dev, w, idx)
    tb = _tile_bytes(w.dtype)
    m = (t0 + t1) // 2
    ks = []
    for a, b, cfg in ((t0, m, ttnn.ReaderConfigDescriptor()), (m, t1, ttnn.WriterConfigDescriptor())):
        if b <= a:
            continue
        rt = ttnn.RuntimeArgs()
        for (x, y), (addr, bank, off) in args.items():
            rt[x][y] = [addr, bank, off + a * tb]
        ks.append(
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "dram_prefetch.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set(mm64_cores(dev)),
                compile_time_args=[b - a, a, idx],
                runtime_args=rt,
                config=cfg,
            )
        )
    return ks


def placeholder_cb(dev, w, idx, nbytes=None):
    """reserves the prefetching fused_down's weight CB size ahead of the landing CB on the 64 cores"""
    tb = _tile_bytes(w.dtype)
    return ttnn.CBDescriptor(
        total_size=nbytes or _PREFETCH_DUMMY,
        core_ranges=core_set(mm64_cores(dev)),
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=w.dtype, page_size=tb)],
    )


def prefetch_plan(dev, w, idx):
    """tiles per core, {(x, y): [addr, bank, offset]} for the 64 cores, and the landing CB (index idx)"""
    tiles, cbd = landing_cb(dev, w, idx)
    nb, tb = dev.dram_grid_size().x, _tile_bytes(w.dtype)
    args = {xy: [w.buffer_address(), i % nb, (i // nb) * tiles * tb] for i, xy in enumerate(mm64_cores(dev))}
    return tiles, args, cbd


def _rects(dev, cores, noc):
    """multicast rectangles covering `cores`: per row, runs of consecutive logical x split where the NoC columns jump,
    then rows with the same runs merged"""
    rows = {}
    for x, y in cores:
        rows.setdefault(y, []).append(x)
    runs = {}
    for y, xs in rows.items():
        xs.sort()
        r, a = [], xs[0]
        for i in range(1, len(xs) + 1):
            if i == len(xs) or xs[i] != xs[i - 1] + 1 or noc(xs[i], y).x != noc(xs[i - 1], y).x + 1:
                r.append((a, xs[i - 1]))
                if i < len(xs):
                    a = xs[i]
        runs[y] = r
    rects = []
    for y in sorted(runs):
        for a, b in runs[y]:
            last = next((q for q in rects if q[1] <= y - 1 <= q[3] and q[3] == y - 1 and (q[0], q[2]) == (a, b)), None)
            if last is not None:
                last[3] = y
            else:
                rects.append([a, y, b, y])
    return rects


_PREFETCH_DUMMY = 52224  # fused_down's own weight CB (48 bf8 tiles), listed before the landing CB there


def prefetch(w):
    """A program that only reads w (from shard_cols) into the landing CB, for a fused_mm64 that runs later with no
    program in between touching the 64 cores' L1 (16-chip denoise chips 1-7: while waiting for the previous stage,
    before the hop receive and the stage's first norm, which run on other cores)."""
    dev = w.device()
    tiles, cbd = landing_cb(dev, w, 1)
    desc = ttnn.ProgramDescriptor(
        kernels=prefetch_kernels(dev, w, 0, tiles, 1), cbs=[placeholder_cb(dev, w, 7), cbd], semaphores=[]
    )
    ttnn.generic_op([w, w], desc)  # needs an "output": w itself, untouched


def fused_mm64(h, w, *, prefetched=True, kc=8, fidelity=ttnn.MathFidelity.LoFi, memory_config=None, lead_bytes=None):
    """h [1,1,64,K] bf16 tile interleaved, w from shard_cols -> [1,1,64,N] bf16 (L1 interleaved by default).
    prefetched: w is already in the landing CB (fused_down(..., prefetch=w) ran right before); otherwise the writer
    is not used for it and this must not be called (the model keeps the stock matmul for that case).
    lead_bytes: size of the CB the prefetching program lists before the landing CB (fused_down's weight CB)."""
    assert prefetched
    dev = h.device()
    M, K = int(h.shape[-2]), int(h.shape[-1])
    cores = mm64_cores(dev)
    N = len(cores) * NCOL * 32
    Mt, Kt, Nt = M // 32, K // 32, N // 32
    assert Kt % kc == 0 and Mt * NCOL <= 8
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, M, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, memory_config or ttnn.L1_MEMORY_CONFIG
    )
    noc = lambda lx, ly: dev.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))  # noqa: E731
    sender = cores[0]
    rects = []
    for x0, y0, x1, y1 in _rects(dev, cores, noc):
        a0, a1 = noc(x0, y0), noc(x1, y1)
        rects.append(
            [
                a0.x,
                a0.y,
                a1.x,
                a1.y,
                (x1 - x0 + 1) * (y1 - y0 + 1),
                int(x0 <= sender[0] <= x1 and y0 <= sender[1] <= y1),
            ]
        )
    assert sum(r[4] for r in rects) == len(cores)
    rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(cores):
        s = (x, y) == sender
        rd[x][y] = [1, len(rects), *[v for r in rects for v in r]] if s else [0]
        wr[x][y] = [out.buffer_address(), i * NCOL, int(s), h.buffer_address(), 0, 0, 0]
    cset = core_set(cores)

    def cb(idx, tiles, dt):
        tb = _tile_bytes(dt)
        return ttnn.CBDescriptor(
            total_size=tiles * tb,
            core_ranges=cset,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=tb)],
        )

    lead = lead_bytes or _PREFETCH_DUMMY
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    desc = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "ugg_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cset,
                compile_time_args=[Mt, Kt, kc, 0],
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "ugg_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cset,
                compile_time_args=[Mt, Kt, Nt, NCOL, kc, 0, 0, 0, NCOL, *ta(out), *ta(h)],
                runtime_args=wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "ugg_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cset,
                compile_time_args=[Mt, Kt, NCOL, kc, 0],
                runtime_args=ttnn.RuntimeArgs(),
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=fidelity, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
                ),
            ),
        ],
        cbs=[
            placeholder_cb(dev, w, 7, lead),  # keeps the landing CB at the prefetching programs' address
            landing_cb(dev, w, 1)[1],
            cb(0, Mt * Kt, h.dtype),
            cb(16, Mt * NCOL, ttnn.bfloat16),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cset, initial_value=0) for i in (0, 1)],
    )
    ttnn.generic_op([h, w, out], desc)
    return out


def head_pair_perm(w, head_dim):
    """w [K, N] torch with N = heads * head_dim -> columns reordered so that core i = h * Q + j (Q = head_dim / 64)
    owns tiles (j, j + Q) of head h: the split-half RoPE partners of fused_mm64_qk, on one core"""
    K, N = w.shape[-2], w.shape[-1]
    ht = head_dim // 32
    q = ht // 2
    t = w.reshape(K, N // head_dim, 2, q, 32)  # [K, head, half, j, 32]
    return t.permute(0, 1, 3, 2, 4).reshape(K, N).contiguous()


def fused_mm64_qk(
    h,
    w,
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
    kc=8,
    fidelity=ttnn.MathFidelity.HiFi2,
    lead_bytes=None,
):
    """fused_mm64 (prefetched w, from shard_cols(head_pair_perm(...))) + fused_qk_norm_rope in one program: h [1,1,64,K]
    -> q [1,n_q,64,head_dim] bf16, k / v written to k_out / v_out at rows [row_off, row_off + 64) (or new tensors).
    Each of the 64 cores owns RoPE partner tiles (j, j + 4) of one head; the RMSNorm sum of squares is exchanged among
    a head's 4 cores."""
    dev = h.device()
    M, K = int(h.shape[-2]), int(h.shape[-1])
    cores = mm64_cores(dev)
    ht = head_dim // 32
    Q = ht // 2  # cores per head
    assert NCOL == 2 and M == 64 and len(cores) == (n_q + 2 * n_kv) * Q
    Mt, Kt = M // 32, K // 32
    assert Kt % kc == 0
    L1 = ttnn.L1_MEMORY_CONFIG
    q = ttnn.allocate_tensor_on_device(ttnn.Shape([1, n_q, M, head_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, L1)
    if k_out is None:
        k_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, n_kv, M, head_dim]), kv_dtype, ttnn.TILE_LAYOUT, dev, L1)
        v_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, n_kv, M, head_dim]), kv_dtype, ttnn.TILE_LAYOUT, dev, L1)
        row_off = 0
    assert k_out.dtype == v_out.dtype and row_off % 32 == 0
    rt, ro = int(k_out.shape[-2]) // 32, row_off // 32
    noc = lambda lx, ly: dev.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))  # noqa: E731
    sender = cores[0]
    rects = []
    for x0, y0, x1, y1 in _rects(dev, cores, noc):
        a0, a1 = noc(x0, y0), noc(x1, y1)
        n = (x1 - x0 + 1) * (y1 - y0 + 1)
        rects.append([a0.x, a0.y, a1.x, a1.y, n, int(x0 <= sender[0] <= x1 and y0 <= sender[1] <= y1)])
    assert sum(r[4] for r in rects) == len(cores)
    # the reader multicasts on NOC0 to the sender's rectangle (loopback) and every other one after it, the writer on
    # NOC1 to the rest, so the two NoC interfaces of the sender core share the h chunks' multicast volume
    rects.sort(key=lambda r: -r[5])
    r_rects, w_rects = (rects[0::2], rects[1::2]) if _DUAL else (rects, [])
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(cores):
        hd, j = divmod(i, Q)
        mode = 0 if hd < n_q else 1 if hd < n_q + n_kv else 2
        s = (x, y) == sender
        nw = q_w if mode == 0 else k_w
        rd[x][y] = [nw.buffer_address(), cos.buffer_address(), sin_signed.buffer_address(), j, mode, int(s)] + (
            [len(r_rects), *[v for r in r_rects for v in r]] if s else []
        )
        if mode == 0:
            dst, d0 = q, hd * Mt * ht + j
        else:
            kh = hd - n_q - (0 if mode == 1 else n_kv)
            dst, d0 = (k_out if mode == 1 else v_out), (kh * rt + ro) * ht + j
        peers = [v for p in range(Q) for c in [noc(*cores[hd * Q + p])] for v in (c.x, c.y)]
        wr[x][y] = [h.buffer_address(), int(s), mode, j, dst.buffer_address(), d0, *peers] + (
            [len(w_rects), *[v for r in w_rects for v in r]] if s else []
        )
        cp[x][y] = [mode]
    cset = core_set(cores)

    def cb(idx, tiles, dt):
        tb = _tile_bytes(dt)
        return ttnn.CBDescriptor(
            total_size=tiles * tb,
            core_ranges=cset,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=tb)],
        )

    f32 = lambda v: struct.unpack("<I", struct.pack("<f", float(v)))[0]  # noqa: E731
    bf = ttnn.bfloat16
    T = Mt * NCOL
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    assert q_w.memory_config() == k_w.memory_config()
    desc = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "mmqk_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cset,
                compile_time_args=[Mt, Kt, kc, ht, *ta(q_w), *ta(cos), *ta(sin_signed)],
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "mmqk_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cset,
                compile_time_args=[Mt, Kt, kc, ht, *ta(h), *ta(q), *ta(k_out)],
                runtime_args=wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "mmqk_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cset,
                compile_time_args=[Mt, Kt, kc, f32(1.0 / head_dim), f32(eps)],
                runtime_args=cp,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=fidelity, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
                ),
            ),
        ],
        cbs=[
            placeholder_cb(dev, w, 7, lead_bytes or _PREFETCH_DUMMY),  # keeps the landing CB where the prefetch put it
            landing_cb(dev, w, 1)[1],
            cb(0, Mt * Kt, h.dtype),
            cb(2, T, bf),
            cb(3, T, bf),
            cb(4, 1, bf),
            cb(5, T, bf),
            cb(6, NCOL, bf),
            cb(8, T, bf),
            cb(9, Mt, bf),
            cb(10, Q * Mt, bf),
            cb(11, Mt, bf),
            cb(12, T, bf),
            cb(16, T, bf),
            cb(17, T, k_out.dtype),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cset, initial_value=0) for i in (0, 1, 2)],
    )
    ttnn.generic_op([h, w, q_w, k_w, cos, sin_signed, q, k_out, v_out], desc)
    return q, k_out, v_out
