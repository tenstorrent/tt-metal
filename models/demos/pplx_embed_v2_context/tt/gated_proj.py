# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gate projection + sigmoid gate in one ttnn.generic_op. Kernels: tt/kernels/gated_proj/.

    gated = gated_proj(x, w_gate, attn) # = attn * sigmoid(x @ w_gate), out_dtype (bfp8)

x [1, 1, M, K] TILE DRAM (K = hidden); w_gate [1, 1, K, N] TILE DRAM; attn [1, 1, M, N] TILE DRAM (concat heads).
Matmul side = the row-owning design of tt/mm_row.py (x rows resident in L1, full-K weight panels read
once by core (0, 0) and multicast, one DST accumulation per output tile), fp32 DST at the explicit matmul fidelity.
Epilogue: the panel's attn tiles are copied into DST next to the gate tiles and attn * sigmoid(gate) runs on the PACK
thread's SFPU (as mm_row's SwiGLU), so the gate never goes to DRAM and attn is read once.
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt import attn_l1 as _l1
from models.demos.pplx_embed_v2_context.tt import placement

TILE = 32
KDIR = Path(__file__).resolve().parent / "kernels" / "gated_proj"
_TB = {"BFLOAT16": 2048, "FLOAT32": 4096, "BFLOAT8_B": 1088, "BFLOAT4_B": 576}
_FID = {
    "lofi": ttnn.MathFidelity.LoFi,
    "hifi2": ttnn.MathFidelity.HiFi2,
    "hifi3": ttnn.MathFidelity.HiFi3,
    "hifi4": ttnn.MathFidelity.HiFi4,
}
_FID_INT = {"lofi": 0, "hifi2": 2, "hifi3": 3, "hifi4": 4}
CB_BUDGET = 1100 * 1024
PW = 2  # fp32 DST half = 4 tiles = pw gate + pw attn (bf16 DST: pw = 4)
# CREDIT = S > 0 alternating weight senders with the credit protocol (reader.cpp; as qkv_nr): every core
# credits panel P+1 before it waits for P (monotonic counters), each sender prefetches its next panel P+S from DRAM
# during P's multicast; weight CB depth max(3, S+1) panels when it fits (else the handshake). 0 = handshake.
CREDIT = int(__import__("os").environ.get("PPLX_GATED_CREDIT", "0"))
# UNITS (o not fused only): (row, panel) units split evenly over the cores (as qkv_nr's balanced ownership)
# instead of whole rows: at 1-2 tile rows per core (B8 / B16) no core does 2 rows of every panel. 0 = whole rows.
UNITS = int(__import__("os").environ.get("PPLX_GATED_UNITS", "0"))
# GWR (CREDIT > 0): each credit sender's WRITER reads its weight panels on NOC1 while its reader multicasts
# on NOC0 (as qkv_nr WREAD). Bit-identical.
GWR = __import__("os").environ.get("PPLX_GATED_WREAD", "0") == "1"


def _units(mt, npan, num_cores):
    """Per core (first row, rows, first panel of the first row, last panel of the last row) of an even split of the
    mt * npan (row, panel) units (row-major core order); as tt/qkv_nr.py _units."""
    base, extra = divmod(mt * npan, num_cores)
    out, u0 = [], 0
    for i in range(num_cores):
        cnt = base + (1 if i < extra else 0)
        if cnt == 0:
            out.append((0, 0, 0, 0))
            continue
        u1 = u0 + cnt
        r0, r1 = u0 // npan, (u1 - 1) // npan
        out.append((r0, r1 - r0 + 1, u0 % npan, (u1 - 1) % npan))
        u0 = u1
    return out


def _tb(dtype) -> int:
    return _TB[str(dtype).split(".")[-1]]


def _cb(index, pages, dtype, cores):
    return ttnn.CBDescriptor(
        total_size=pages * _tb(dtype),
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=_tb(dtype))],
    )


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def plan(
    device, M, K, N, x_dtype, w_dtype, a_dtype, out_dtype, pw=PW, na_depth=2, o_dtype=None, n2=0, wdepth=2, units=False
):
    """o_dtype / n2: o projection fused -> + resident gated rows (rmax x N, out_dtype) + y CB (o_dtype)."""
    """rmax (tile rows per core) or None when the CBs do not fit / the shape is not tile aligned."""
    if M % TILE or K % TILE or N % (TILE * pw):
        return None
    g = device.compute_with_storage_grid_size()
    G = g.x * g.y
    Mt, Kt = M // TILE, K // TILE
    rmax = math.ceil(Mt / G)
    if units and o_dtype is None and N % (TILE * pw) == 0:
        rmax = max(1, max(nr for _, nr, _, _ in _units(Mt, N // TILE // pw, G)))
    cb = (
        rmax * Kt * _tb(x_dtype)
        + wdepth * Kt * pw * _tb(w_dtype)
        + na_depth * rmax * pw * _tb(a_dtype)
        + 2 * pw * _tb(out_dtype)
    )
    if o_dtype is not None:
        pw2 = Kt * pw // (N // TILE)
        if pw2 < 1 or Kt * pw % (N // TILE) or n2 % (TILE * pw2):
            return None
        cb += rmax * (N // TILE) * _tb(out_dtype) + 2 * pw2 * _tb(o_dtype) - 2 * pw * _tb(out_dtype)
    return rmax if cb <= _l1.cb_budget(device, CB_BUDGET) else None


def gated_proj(
    x,
    w,
    attn,
    *,
    out_dtype=ttnn.bfloat8_b,
    mm_fid="lofi",
    accurate=True,
    fp32=True,
    dbg=0,
    senders=1,
    attn_head_tiles=0,
    attn_writer=0,
    w_o=None,
    o_dtype=None,
    credit=None,
    units=None,
    wread=None,
):
    """fp32: fp32 DST (pw = 2); else bf16 DST (pw = 4). dbg: probe only (kernel DBG bits).
    attn_head_tiles (bias channel): attn has one pad tile after every attn_head_tiles data tiles (SDPA output
    over D + 32 per head); the reader skips them. 0 = dense attn [M, N].
    attn_writer: > 0 -> the writer reads attn, attn_writer panels deep (cb 2); 0 -> the reader (2 deep).
    w_o: [1, 1, N, N2] -> returns y = gated @ w_o (o_dtype) instead of gated: the gated rows stay in L1 and the
    w_o panels (N x pw2, pw2 = Kt * pw / Nt: same weight-CB pages) stream after the gate panels (o_proj fused)."""
    PW = 2 if fp32 else 4
    device = x.device()
    M, K, N = x.shape[-2], x.shape[-1], w.shape[-1]
    ahd = attn_head_tiles
    if attn.shape[-2] != M or attn.shape[-1] != N + (N // ahd if ahd else 0) or (ahd and (N // TILE) % ahd):
        raise ValueError(f"gated_proj: attn {tuple(attn.shape)} vs x {tuple(x.shape)} @ w {tuple(w.shape)}")
    na = attn_writer
    fo = w_o is not None
    n2 = w_o.shape[-1] if fo else 0
    un = bool((UNITS if units is None else units) and not fo)
    rmax = plan(
        device,
        M,
        K,
        N,
        x.dtype,
        w.dtype,
        attn.dtype,
        out_dtype,
        PW,
        na_depth=max(2, na),
        o_dtype=o_dtype if fo else None,
        n2=n2,
        units=un,
    )
    if rmax is None:
        raise ValueError(f"gated_proj: no plan for M={M} K={K} N={N}")
    ncred = CREDIT if credit is None else credit
    wd = 2
    if ncred:
        senders = ncred
        wd = max(3, ncred + 1)
        if (
            plan(
                device,
                M,
                K,
                N,
                x.dtype,
                w.dtype,
                attn.dtype,
                out_dtype,
                PW,
                na_depth=max(2, na),
                o_dtype=o_dtype if fo else None,
                n2=n2,
                wdepth=wd,
                units=un,
            )
            is None
        ):
            ncred, wd, senders = 0, 2, 1
    gwr = bool((GWR if wread is None else wread) and ncred)
    Mt, Kt, Nt = M // TILE, K // TILE, N // TILE
    nt2 = n2 // TILE
    pw2 = Kt * PW // Nt if fo else 1
    if fo and (w_o.shape[-2] != N or w_o.dtype != w.dtype):
        raise ValueError(f"gated_proj: w_o {tuple(w_o.shape)} {w_o.dtype} vs N={N} {w.dtype}")
    n_panels = Nt // PW
    g = device.compute_with_storage_grid_size()
    G = g.x * g.y
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    out_shape = list(attn.shape)
    out_shape[-1] = n2 if fo else N
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), o_dtype if fo else out_dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    lo = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
    hi = device.worker_core_from_logical_core(ttnn.CoreCoord(g.x - 1, g.y - 1))
    base, extra = divmod(Mt, G)
    S = max(1, min(senders, n_panels, G))
    snd = [device.worker_core_from_logical_core(c) for c in list(ttnn.corerange_to_cores(cores, row_wise=True))[:S]]
    snd_rt = [v for c in snd for v in (c.x, c.y)]
    rd_rt, wr_rt, cp_rt = [], [], []
    row = 0
    uwork = _units(Mt, n_panels, G) if un else None
    for i, c in enumerate(ttnn.corerange_to_cores(cores, row_wise=True)):
        if un:
            row, n, pf, pl = uwork[i]
        else:
            n, pf, pl = base + (1 if i < extra else 0), 0, n_panels - 1
        rd_rt.append(
            (
                (c.x, c.y),
                [
                    x.buffer_address(),
                    w.buffer_address(),
                    attn.buffer_address(),
                    row,
                    n,
                    i if i < S else S,
                    lo.x,
                    lo.y,
                    hi.x,
                    hi.y,
                    *snd_rt,
                    *([w_o.buffer_address()] if fo else []),
                    pf,
                    pl,
                ],
            )
        )
        wr_rt.append(
            (
                (c.x, c.y),
                [
                    y.buffer_address(),
                    row,
                    n,
                    attn.buffer_address(),
                    pf,
                    pl,
                    w.buffer_address(),
                    (w_o if fo else w).buffer_address(),
                    i if i < S else S,
                ],
            )
        )
        cp_rt.append(((c.x, c.y), [n, pf, pl]))
        if not un:
            row += n
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[
                Kt,
                Nt,
                PW,
                n_panels,
                G,
                rmax,
                dbg,
                S,
                *_acc(x),
                *_acc(w),
                *_acc(attn),
                ahd,
                int(na > 0),
                int(fo),
                nt2,
                pw2,
                Nt,
                *_acc(w_o if fo else w),
                min(ncred, S) if ncred else 0,
                wd,
                int(gwr),
            ],
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[
                Nt,
                PW,
                n_panels,
                dbg,
                *_acc(y),
                na,
                ahd,
                rmax,
                *_acc(attn),
                int(fo),
                nt2,
                pw2,
                int(gwr),
                Kt,
                S,
                wd,
                *_acc(w),
                *_acc(w_o if fo else w),
            ],
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Kt, PW, n_panels, _FID_INT[mm_fid], int(accurate), rmax, dbg, int(fo), Nt, nt2, pw2],
            runtime_args=cp_rt,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32),
        ),
    ]
    cbs = [
        _cb(0, max(1, rmax) * Kt, x.dtype, cores),
        _cb(1, wd * Kt * PW, w.dtype, cores),
        _cb(2, max(2, na) * max(1, rmax) * PW, attn.dtype, cores),
        _cb(16, 1 if fo else 2 * PW, out_dtype, cores),
    ]
    if fo:
        cbs += [_cb(3, max(1, rmax) * Nt, out_dtype, cores), _cb(17, 2 * pw2, o_dtype, cores)]
    sems = [
        ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(2 * S + (2 if gwr else 0))
    ]
    ttnn.generic_op(
        [x, w, attn, y, *([w_o] if fo else [])], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
    )
    return y


# 2D gate (gate_mul_2d): gated = attn * sigmoid(x @ w_gate) without the o projection, for the B8 route (below
# gate_fuse_rpc rows/core: replaces ttnn.linear + ttnn.multiply). Grid row cy = output slice of G2D_ST tiles (its weight
# slice read once and multicast along the grid row, resident), grid column cx = block of tile rows (x rows multicast down
# the grid column); each core reads its own attn tiles. bf16 DST, pw = 4, gate_mul_tile on the PACK thread as the bf16
# gated_proj route. Kernels tt/kernels/gated_proj/*2d.cpp.
G2D_ST = 8
G2D_PW = 4
# weight slice all-gathered by the grid row (each core reads Kt / gx of the k rows, multicasts them left / right)
# instead of one sender reading 278 KB (M=32 the op takes 42 us: fixed cost). A/B knob.
G2D_WAG = __import__("os").environ.get("PPLX_GATE2D_WAG", "0") == "1"
# G2D_10 (1 = on): the Nt output tiles split over ALL grid rows (uneven slices, e.g. 64 = 4 x 7 + 6 x 6 on 10
# rows) instead of Nt / G2D_ST rows of 8 (12x8 = 96 cores at B8): the per-row part scales with the slice width (
# G2D_ST 16 doubles it). Two kernel groups (slice width, first column COL0); attn / out CBs hold
# lcm(widths) tiles so a row never wraps.
G2D_10 = int(__import__("os").environ.get("PPLX_GATE2D_10", "1"))  # full model, B8: 10.849 -> 10.819 ms


def _slices(nt, st, gy):
    """[(first row, rows, width, first column)] of the output slices (one group if even)."""
    ns = nt // st
    if not G2D_10 or gy <= ns or nt < gy:
        return [(0, ns, st, 0)]
    lo, extra = divmod(nt, gy)
    groups = [(0, extra, lo + 1, 0)] if extra else []
    groups.append((extra, gy - extra, lo, extra * (lo + 1)))
    return groups


def plan2d(device, M, K, N, x_dtype, w_dtype, a_dtype, out_dtype) -> bool:
    if M % TILE or K % TILE or N % (G2D_ST * TILE):
        return False
    if any(str(t).split(".")[-1] not in _TB for t in (x_dtype, w_dtype, a_dtype, out_dtype)):
        return False
    g = device.compute_with_storage_grid_size()
    if g.y < N // TILE // G2D_ST:
        return False
    kt = K // TILE
    smax, ring = _plan_cbs(_slices(N // TILE, G2D_ST, g.y))
    total = 2 * kt * _tb(x_dtype) + kt * smax * _tb(w_dtype) + ring * _tb(a_dtype) + ring * _tb(out_dtype)
    return total <= _l1.cb_budget(device, CB_BUDGET)


def _plan_cbs(groups):
    """(widest slice, attn / out CB pages): 2 rows when even, else lcm of the widths (no row wraps the ring)."""
    import math

    widths = sorted({w for _, _, w, _ in groups})
    smax = widths[-1]
    if len(widths) == 1:
        return smax, 2 * smax
    ring = 1
    for w_ in widths:
        ring = ring * w_ // math.gcd(ring, w_)
    return smax, ring if ring >= 2 * smax else 2 * ring


# image calls (placement.active): the weight sender of grid row r sits in column r * G2D_DIAG, not in column 0: read responses travel along x
# first, so senders in one column share its vertical links. 0 = column 0. Bit-identical.
G2D_DIAG = int(__import__("os").environ.get("PPLX_GATE2D_DIAG", "1"))
# image calls: k rows (tiles) per chunk of the weight slice, read and multicast overlapped (0 = read all, then send)
G2D_WCHUNK = int(__import__("os").environ.get("PPLX_GATE2D_WCHUNK", "4"))
G2D_DBG = ""  # timing probes (wrong numerics): now / nomm / nosig, joined by "_"


def gate_mul_2d(
    x, w, attn, *, out_dtype=ttnn.bfloat8_b, mm_fid="lofi", accurate=False, memory_config=None, wag=None, attn_hm=False
):
    """attn_hm (SDPA_STACK): attn is head-major [B, NH, S, D] (B * S = M rows, NH * D = N) instead of [M, N]."""
    device = x.device()
    M, K = x.shape[-2], x.shape[-1]
    N = w.shape[-1]
    ahm = ahd = 0
    if attn_hm:
        b_, nh_, s_, d_ = tuple(attn.shape)
        if b_ * s_ != M or nh_ * d_ != N or s_ % TILE or d_ % TILE:
            raise ValueError(
                f"gate_mul_2d: head-major attn {tuple(attn.shape)} vs x {tuple(x.shape)} w {tuple(w.shape)}"
            )
        ahm, ahd = s_ // TILE, d_ // TILE
    elif tuple(attn.shape)[-2:] != (M, N):
        raise ValueError(f"gate_mul_2d: attn {tuple(attn.shape)} vs x {tuple(x.shape)} w {tuple(w.shape)}")
    mt, kt, nt = M // TILE, K // TILE, N // TILE
    g = device.compute_with_storage_grid_size()
    gx = g.x
    groups = _slices(nt, G2D_ST, g.y)
    ns = sum(n_ for _, n_, _, _ in groups)  # grid rows used
    smax, ring = _plan_cbs(groups)
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, M, N]), out_dtype, ttnn.TILE_LAYOUT, device, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, ns - 1))])
    base, extra = divmod(mt, gx)

    def phys(cx, cy):
        return device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))

    wag_on = bool(G2D_WAG if wag is None else wag) and gx > 1
    kb, ke = divmod(kt, gx)
    row0 = 0
    blocks = []
    for cx in range(gx):
        n = base + (1 if cx < extra else 0)
        blocks.append((row0, n))
        row0 += n
    dbg = [(f"G2D_DBG_{f.upper()}", "1") for f in G2D_DBG.split("_") if f]
    kernels = []
    for gy0, gn, st, col0 in groups:
        gcores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, gy0), ttnn.CoreCoord(gx - 1, gy0 + gn - 1))])
        rd_rt, wr_rt, cp_rt = [], [], []
        for cy in range(gy0, gy0 + gn):
            sl = cy - gy0  # slice index within the group: first column = col0 + sl * st
            sx = cy * G2D_DIAG % gx if placement.active() else 0
            ws = phys(sx, cy)
            # the sender may lie inside the multicast rectangle: a multicast without loopback skips it
            wlo, whi = (phys(0 if sx else 1, cy), phys(gx - 1, cy)) if gx > 1 else (ws, ws)
            for cx in range(gx):
                r0, n = blocks[cx]
                xs = phys(cx, 0)
                xlo, xhi = (phys(cx, 1), phys(cx, ns - 1)) if ns > 1 else (xs, xs)
                wag = []
                if wag_on:
                    k0 = cx * kb + min(cx, ke)
                    k1 = k0 + kb + (1 if cx < ke else 0)
                    lo_l, hi_l = (phys(0, cy), phys(cx - 1, cy)) if cx > 0 else (ws, ws)
                    lo_r, hi_r = (phys(cx + 1, cy), phys(gx - 1, cy)) if cx + 1 < gx else (ws, ws)
                    wag = [k0, k1, cx, lo_l.x, lo_l.y, hi_l.x, hi_l.y, gx - 1 - cx, lo_r.x, lo_r.y, hi_r.x, hi_r.y]
                rd_rt.append(
                    (
                        (cx, cy),
                        [
                            x.buffer_address(),
                            w.buffer_address(),
                            attn.buffer_address(),
                            r0,
                            n,
                            sl,
                            int(cy == 0),
                            xs.x,
                            xs.y,
                            xlo.x,
                            xlo.y,
                            xhi.x,
                            xhi.y,
                            int(cx == sx),
                            ws.x,
                            ws.y,
                            wlo.x,
                            wlo.y,
                            whi.x,
                            whi.y,
                            *wag,
                        ],
                    )
                )
                wr_rt.append(((cx, cy), [y.buffer_address(), r0, n, sl]))
                cp_rt.append(((cx, cy), [n]))
        kernels += [
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "reader2d.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=gcores,
                compile_time_args=[
                    kt,
                    nt,
                    st,
                    ns - 1,
                    gx - 1,
                    *_acc(x),
                    *_acc(w),
                    *_acc(attn),
                    gx if wag_on else 0,
                    col0,
                    ahm,
                    ahd,
                ],
                defines=dbg
                + ([("G2D_WCHUNK", str(G2D_WCHUNK))] if G2D_WCHUNK and placement.active() and gx > 1 else []),
                runtime_args=rd_rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "writer2d.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=gcores,
                compile_time_args=[nt, st, *_acc(y), col0],
                runtime_args=wr_rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "compute2d.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=gcores,
                compile_time_args=[kt, G2D_PW, st, _FID_INT[mm_fid], int(accurate)],
                runtime_args=cp_rt,
                defines=dbg,
                config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False),
            ),
        ]
    # x CB first and the same size on every core: the x multicast down a grid column writes the sender's address
    cbs = [
        _cb(0, 2 * kt, x.dtype, cores),
        _cb(1, kt * smax, w.dtype, cores),
        _cb(2, ring, attn.dtype, cores),
        _cb(16, ring, out_dtype, cores),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(4)]
    ttnn.generic_op([x, w, attn, y], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return y
