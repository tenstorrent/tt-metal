# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""L02: the whole front of an mHC sub-block as ONE program: mixes (projection cores -> L1 -> one post core: Sinkhorn) next to the collapse + RMSNorm cores.
Both only need the stream x and the previous coefficient `pre_in` (V4.1 staggers pre), so they run concurrently; the program takes max(mixes chain, collapse+norm)
instead of their sum. The arithmetic is the one of mhc_proj2 / mhc_post2 / mhc_collapse_norm unchanged (same tiles, same summation order, bit-identical results); only the
data movement differs: the projection partials go straight into the post core's L1 (no DRAM round trip) signalled by a semaphore, the post core's constants are prefetched
while the projections run.

Core map: collapse+norm = the 4x8 rectangle (cx 0..3); projection cores = columns >= 4 (plan.cores of them); post core = the next one."""

import os
import struct

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb, _hash, _kernel, compact_extra

f32, bf16 = ttnn.float32, ttnn.bfloat16
_PRE_MAX = int(
    os.environ.get("DSV41_MHC_PRE_LIMIT", "32")
)  # largest T the fused front is built for (callers gate with pre_fused_ok; DSV41_MHC_PRE16 / drafter pre_max)


def _bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _merged_set(cores):
    """CoreRangeSet of the logical cores, merged into as few rectangles as possible (consecutive cores of a row -> one range, equal row spans of consecutive rows -> one rectangle):
    the dispatcher writes the program's CB / semaphore / kernel configuration once per range"""
    rows = {}
    for cx, cy in sorted(set(cores), key=lambda c: (c[1], c[0])):
        spans = rows.setdefault(cy, [])
        if spans and spans[-1][1] == cx - 1:
            spans[-1][1] = cx
        else:
            spans.append([cx, cx])
    rects = []  # (x0, x1, y0, y1)
    for cy in sorted(rows):
        for x0, x1 in rows[cy]:
            for r in rects:
                if r[0] == x0 and r[1] == x1 and r[3] == cy - 1:
                    r[3] = cy
                    break
            else:
                rects.append([x0, x1, cy, cy])
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)) for x0, x1, y0, y1 in rects]
    )


def mhc_front_xfirst():
    """DSV41_MHC_XFIRST=1 (call time, FRONT_FAST path): the projection readers issue the x rows of every token group before their weight
    tiles, so the collapse+norm chain (x and pre_in only) no longer waits behind the weight stream. Same data, same compute: bit-identical.
    """
    return os.environ.get("DSV41_MHC_XFIRST", "0") == "1"


def mhc_front_wbank(plan):
    """DSV41_MHC_WBANK=1 (with XFIRST): every projection core reads its weight block from ONE DRAM bank as 16 KB packets (the caller
    passes the bank-paged weights, mhc.DSV41MHC._wt_bank). Needs S % 8 == 0 and 4*TPJ % 4 == 0."""
    return (
        mhc_front_xfirst()
        and os.environ.get("DSV41_MHC_WBANK", "0") == "1"
        and plan.S % 8 == 0
        and (4 * plan.TPJ) % 4 == 0
    )


def mhc_front_wbf16():
    """DSV41_MHC_WBF16=1 (call time, FRONT_FAST path, stock or XFIRST reader; NOT bit-exact, default off): the projection weights (fn^T, fp32
    today, used at tf32 precision by the fp32 matmul) are read as bf16 tiles, half the bytes of the front's weight stream (2.62 -> 1.31 MB
    per call). The caller passes the bf16 copy (mhc.DSV41MHC._wt / _wt_bank with bf16=True)."""
    ff = os.environ.get("DSV41_MHC_FRONT_FAST", "0") == "1" or os.environ.get("DSV41_MHC_LANEPAR", "0") == "1"
    return ff and os.environ.get("DSV41_MHC_WBF16", "0") == "1"


def front_l1_outputs(mesh, T, D, emit_rm):
    """(h [1,1,T,D] bf16, rm [T,1,1,D] bf16 RM or None): the front's outputs, in L1 under DSV41_MHC_H_L1. A caller may allocate them before
    the front (``outs`` of mhc_mixes_cn): DSV41_KF_TAIL_FPF / _RPF allocate their transient prefetch buffers in the call_post before the front,
    and h / rm must sit above those buffers, not below them, or the moe_compute output shard that follows lands that much lower in L1 than
    without the prefetch (the buffers are gone by then; the tensors allocated under them are not)."""
    hl1 = os.environ.get("DSV41_MHC_H_L1", "")
    L1 = ttnn.L1_MEMORY_CONFIG
    h = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, D]), bf16, ttnn.TILE_LAYOUT, mesh, L1 if hl1 in ("h", "both") else ttnn.DRAM_MEMORY_CONFIG
    )
    rm = (
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([T, 1, 1, D]),
            bf16,
            ttnn.ROW_MAJOR_LAYOUT,
            mesh,
            L1 if hl1 in ("rm", "both") else ttnn.DRAM_MEMORY_CONFIG,
        )
        if emit_rm
        else None
    )
    return h, rm


def mhcpost_flags(T, TL, emit_rm, ff):
    """mhcpost lane switches (call time, default off; every one bit-identical to the stock front):
    DSV41_MHCPOST_XCH=1 (multicast) / 2 (unicast): the norm exchange writes each collapse core's partial row of R^T straight into every
    core's RT tile; the compute transposes it in dst (no per-word transposition on the reader). FRONT_FAST reader only.
    DSV41_MHCPOST_SFR=1: rsqrt / sigmoid of the post core and the collapse rsqrt on the valid token rows only (T <= 16 / TL <= 16).
    DSV41_MHCPOST_CNC=1: collapse compute with hoisted inits and up to 4 tiles per dst section.
    DSV41_MHCPOST_RMU=1: the row-major copy (emit_rm) untilized by the collapse compute. FRONT_FAST writer only.
    -> dict of the active ones."""
    e = os.environ.get
    xch = int(e("DSV41_MHCPOST_XCH", "0") or 0)
    return {
        "xch": xch if ff and xch in (1, 2) else 0,
        "sfr_c": e("DSV41_MHCPOST_SFR", "0") == "1" and T <= 16,
        "sfr_p": e("DSV41_MHCPOST_SFR", "0") == "1" and TL <= 16,
        "cnc": e("DSV41_MHCPOST_CNC", "0") == "1",
        "rmu": e("DSV41_MHCPOST_RMU", "0") == "1" and bool(emit_rm) and ff,
    }


def mhc24(T):
    """DSV41_RFD_MHC24=1 (call time, default off; fronts with more than 16 token rows only, T <= 16 unchanged): the fz front with twin
    projection cores (gs) also without the FPF buffer. At T=24 the projection cores compute 6 token groups one after the other (the
    front's critical path, ~23 us of a ~33 us front, one-chip profile); twins halve that, and their second DRAM read of the 2.6 MB fp32
    weights stays below it. Same tiles, same per-group compute: bit-identical to the stock front."""
    return T is not None and T > 16 and os.environ.get("DSV41_RFD_MHC24", "0") == "1"


def fzmhc_flags(G, ff, xf, wbank, wbf16, T=None):
    """fz_mhc lane switches (call time, default off; bit-identical to the stock front: same tiles in the same L1 places, same compute):
    DSV41_FZMHC=1 turns on, for the FRONT_FAST reader in the stock order with fp32 interleaved weights:
      xs (DSV41_FZMHC_XS, default 1): the x gather issued on two NoCs (face 0 by the projection reader, face 1 by the projection writer)
          with the stateful one-packet read path, before the weight copy;
      gs (DSV41_FZMHC_GS, default 0; G >= DSV41_FZMHC_GS_G, default 2): a twin core per column range (columns >= 4, the next S cores) owns every second token group,
          so each projection core gathers and computes half the groups; with FPF every core computes from its FPF buffer in place
          (CB pinned on it; kft_fpf.front_job prefetches the twins' blocks too; a buffer on the first S cores only is copied by
          the twins); without FPF (drafter fronts) gs stays off. Off by default: in the served round the twins' blocks double the
          prefetch inside the call_post, which costs more than the front gains at B=8;
      ae (DSV41_FZMHC_AE, default 1): the collapse cores build A before the x rows arrive, and the norm exchange takes the mhcpost
          unicast path (DSV41_MHCPOST_XCH=2) when the catalog leaves it off.
    DSV41_FZMHC_TMAX (default 16): fronts with more token rows keep the stock program (40-layer B=16 k=5, T=24: +0.08 ms per round
    with FZ although the front alone is faster on one chip; not understood yet).
    -> dict or None."""
    e = os.environ.get
    if e("DSV41_FZMHC", "0") != "1" or not ff or xf or wbank or wbf16:
        return None
    if T is not None and T > int(e("DSV41_FZMHC_TMAX", "16")) and not mhc24(T):
        return None
    return {
        "xs": e("DSV41_FZMHC_XS", "1") == "1",
        "gs": (e("DSV41_FZMHC_GS", "0") == "1" or mhc24(T)) and G >= int(e("DSV41_FZMHC_GS_G", "2")),
        "ae": e("DSV41_FZMHC_AE", "1") == "1",
    }


def fz_core_plan(S, G, avail, gs):
    """projection cores of the front: (KS cores per column range, the cores, the token groups of each core). Core c serves column
    range c % S; without gs one core per range handles every group (weights read once), with gs (DSV41_FZMHC) core c owns the groups
    g = c // S (mod KS) and the first S cores stay where kft_fpf.proj_cores expects them."""
    KS = 2 if gs and G >= 2 else 1
    pcores = list(avail[: S * KS])
    assert len(pcores) == S * KS, (len(avail), S, KS)
    return KS, pcores, [[g for g in range(G) if g % KS == c // S] for c in range(S * KS)]


def _sfr_it(rows):
    """SFPU vectors per face that cover token rows 0..rows-1 (a vector is 4 rows of one column parity)"""
    return 2 * ((rows + 3) // 4)


def mhc_mixes_cn(
    x,
    pre_in,
    w4,
    wt,
    consts,
    plan,
    ncol,
    iters,
    eps,
    ss_eps,
    norm_eps,
    emit_rm=False,
    fidelity=ttnn.MathFidelity.HiFi4,
    defer=False,
    wbank=False,
    wbf16=False,
    resident=None,
    outs=None,
):
    """-> (pre [T,1,1,4], post [T,1,4,1], comb [T,1,4,4], h bf16 [1,1,T,D] (norm applied), rm bf16 [T,1,1,D] or None)
    ``resident``: DSV41_KF_TAIL_FPF, the L1 buffer on the projection cores that already holds this program's weight blocks (tt/kft_fpf.py).
    ``outs``: (h, rm) allocated earlier by the caller with front_l1_outputs (see there).
    ``defer``: comb is written by a later program (tt/comb_defer.py: the caller flushes before reading it).  ``wbank`` / ``wbf16``: ``wt``
    is the bank-paged (DSV41_MHC_WBANK) / bf16 (DSV41_MHC_WBF16) copy of the projection weights."""
    T, _, n, D = (int(v) for v in x.shape)
    assert (
        n == 4 and T == plan.tv and D == plan.D and (T <= 8 or (T <= _PRE_MAX and plan.TG == 4))
    )  # T = 9..: G groups of 4 tokens (DSV41_MHC_PRE16: T <= 16, DSV41_MHC_PRE24: T <= 24, drafter pre_max; callers gate with pre_fused_ok)
    TG, G, S, TPJ, PPT, PGPG, NPG = plan.TG, plan.G, plan.S, plan.TPJ, plan.PPT, plan.PGPG, plan.NPG
    mesh = x.device()
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    avail = [(cx, cy) for cy in range(gy) for cx in range(4, gx)]
    lp0 = os.environ.get("DSV41_MHC_LANEPAR", "0") == "1"
    ff0 = os.environ.get("DSV41_MHC_FRONT_FAST", "0") == "1" or lp0
    fz = fzmhc_flags(G, ff0, ff0 and mhc_front_xfirst(), wbank, wbf16, T)
    if fz and resident is None and not mhc24(T):
        # without the FPF buffer (drafter fronts) twins would double the DRAM weight stream (2.6 MB) that bounds those fronts
        fz["gs"] = False
    KS, pcores, pgroups = fz_core_plan(S, G, avail, bool(fz and fz["gs"]))
    NGMAX = max(len(gl) for gl in pgroups)
    assert gy >= 9, gy
    # DSV41_MHC_PAR_SINKHORN=1: one post core per token group of 4 (each runs exactly the T=4 post program on its group: rows are independent, so the
    # result is bit-identical); the post-core work (partial sums, mixes, permutes, SFPU Sinkhorn, output writes) no longer grows with T
    par = G >= 2 and os.environ.get("DSV41_MHC_PAR_SINKHORN", "0") == "1"
    if par:
        assert gy >= 8 + (G + 3) // 4, (gy, G)
        post_cores = [
            (g % 4, 8 + g // 4) for g in range(G)
        ]  # below the collapse+norm rectangle (rows 0..7 of columns 0..3)
    else:
        post_cores = [
            (0, 8)
        ]  # below the collapse+norm rectangle (rows 0..7 of columns 0..3): always free, the projection cores need columns >= 4
    post_core = post_cores[0]
    assert S <= len(avail), (S, len(avail))
    NPROJ = S if par else S * G  # partial-row deliveries per post core
    # DSV41_MHC_FRONT_FAST=1: the projection cores forward the x rows they gathered to the collapse+norm cores (one DRAM read of x instead of two), the collapse+norm writer
    # emits the row-major copy as one chunk per token (identical data, fewer / no small DRAM transactions)
    lp = (
        os.environ.get("DSV41_MHC_LANEPAR", "0") == "1"
    )  # lane-parallel switch: the unfused front takes the FRONT_FAST path too (the fused expand + front is mhc_lane.py)
    ff = os.environ.get("DSV41_MHC_FRONT_FAST", "0") == "1" or lp
    xf = ff and mhc_front_xfirst()  # DSV41_MHC_XFIRST: x rows before the weights (proj5 reader)
    assert not wbank or xf, "DSV41_MHC_WBANK needs the FRONT_FAST + XFIRST reader"
    assert not wbf16 or ff, "DSV41_MHC_WBF16 needs the FRONT_FAST reader (mhc_proj5)"
    assert (wt.dtype == ttnn.bfloat16) == bool(wbf16), "projection weights not in the format the reader expects"
    TILE = 4096
    WTILE = 2048 if wbf16 else TILE
    merged = ff or os.environ.get("DSV41_MHC_RANGES", "0") == "1"
    cs = (
        _merged_set
        if merged
        else (
            lambda cores: ttnn.CoreRangeSet(
                [ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)) for cx, cy in cores]
            )
        )
    )
    p_set, q_set = cs(pcores), cs(post_cores)
    u_set = cs(pcores + post_cores)
    mk = lambda shape, dt=f32, lay=ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), dt, lay, mesh, mc
    )
    # DSV41_MHC_H_L1=h|rm|both (call-time arm): the collapse output h (read by the router / shared expert) and / or its row-major copy (the MoE dispatch input) in L1 interleaved
    hl1 = os.environ.get("DSV41_MHC_H_L1", "")
    L1 = ttnn.L1_MEMORY_CONFIG
    pre, post, comb = mk([T, 1, 1, 4]), mk([T, 1, 4, 1]), mk([T, 1, 4, 4])
    skin = mk([len(post_cores), 1, 32, 32]) if defer else None  # permuted comb logits, one page per post core
    cw = skin if defer else comb
    h, rm = outs if outs is not None else front_l1_outputs(mesh, T, D, emit_rm)
    rm_t = rm if emit_rm else h
    _cx = (
        compact_extra(mesh, T, h) if ff else ([0, 160, 14] + _acc(h), [h.buffer_address()])
    )  # compact h for the skinny chains (DSV41_SKINNY_HC)
    pns = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(*pc)) for pc in post_cores]
    pn = pns[0]
    SEMID = 0
    sems = [ttnn.SemaphoreDescriptor(id=SEMID, core_ranges=u_set, initial_value=0)]
    SEM2 = 1
    kernels, cbs = [], []

    NC, GX, GY = 32, 4, 8
    nt = D // 32
    gpc = nt // NC
    GG = (T + 7) // 8
    c_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GX - 1, GY - 1))])
    p0 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
    p1 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(GX - 1, GY - 1))
    assert p1.x - p0.x == GX - 1 and p1.y - p0.y == GY - 1
    FX = 20  # x tiles of the collapse+norm cores: ONE CB over the collapse+norm rectangle and the projection cores (same L1 address everywhere), written by the projection cores
    if ff:
        sems.append(ttnn.SemaphoreDescriptor(id=SEM2, core_ranges=c_set, initial_value=0))

    # ---------------- projection cores (proj2 reader / compute, proj3 writer) ----------------
    # DSV41_FZMHC gs with FPF: the call_post prefetched the twins' blocks too (kft_fpf.front_job) when the buffer spans every core
    res_all = resident is not None and resident.memory_config().shard_spec.grid.num_cores() == S * KS
    rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    nv_of = lambda g: max(0, min(TG, plan.tv - g * TG))  # noqa: E731
    for c, (cx, cy) in enumerate(pcores):
        r = c % S
        if fz:
            gl = pgroups[c]
            twin = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*pcores[r]))
            wsrc = 0 if resident is None else (1 if c < S or res_all else 2)
            rrt[cx][cy] = [r, len(gl), wsrc, int(twin.x), int(twin.y)] + [v for g in gl for v in (g, nv_of(g))]
            wa = [r, len(gl), (r % PPT) * TG]
            for g in gl:
                q = pns[g] if par else pn
                wa += [g, nv_of(g), int(q.x), int(q.y), r // PPT if par else g * PGPG + r // PPT]
            wrt[cx][cy] = wa
            crt[cx][cy] = [len(gl)]
            continue
        nvs = [nv_of(g) for g in range(max(G, 2))]
        rrt[cx][cy] = (
            [r] + nvs + ([8 * ((r // 8) * 4 * TPJ) + r % 8] if wbank else [])
        )  # WBANK: first page of the block (mhc._wt_bank)
        if par:
            wrt[cx][cy] = [r // PPT, (r % PPT) * TG] + [int(v) for q in pns for v in (q.x, q.y)]
        else:
            wrt[cx][cy] = [r // PPT, (r % PPT) * TG, int(pn.x), int(pn.y)]
        crt[cx][cy] = []
    # projection CB indices 10..17 (index 1 is the shared packed-partial pages: post2_compute hard-codes Q = 1)
    X, W, ONES, SEL, SQ, Z, Q1, P = range(10, 18)
    if fz and resident is not None:
        # the first S cores compute straight from their FPF buffer (CB W pinned on it); the twins copy it into their own
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(W, resident))
        if KS > 1 and not res_all:
            cbs.append(_cb(cs(pcores[S:]), W, 4 * TPJ, WTILE, f32))
    else:
        cbs.append(_cb(p_set, W, 4 * TPJ, WTILE, bf16 if wbf16 else f32))
    cbs += [
        _cb(p_set, X, (NGMAX if fz else G) * TPJ, TILE, f32),
        _cb(p_set, ONES, 1, TILE, f32),
        _cb(p_set, SEL, 5, TILE, f32),
        _cb(p_set, SQ, TPJ, TILE, f32),
        _cb(p_set, Z, 4, TILE, f32),
        _cb(p_set, Q1, 1, TILE, f32),
        _cb(p_set, P, 1, TILE, f32),
    ]
    NCONST = int(consts.shape[0])
    if fz:
        SEMX = 2  # projection writer -> reader of the same core: face-1 rows of a group landed
        sems.append(ttnn.SemaphoreDescriptor(id=SEMX, core_ranges=p_set, initial_value=0))
        proj_reader = _kernel(
            "mhc_fz_preader.cpp",
            p_set,
            [X, W, TG, plan.NJ, TPJ, NGMAX, FX, SEM2, gpc, GG, int(p0.x), int(p0.y), GX, SEMX, int(fz["xs"])]
            + _acc(x)
            + _acc(wt),
            rrt,
            None,
            ttnn.ReaderConfigDescriptor(),
            common=[x.buffer_address(), wt.buffer_address(), resident.buffer_address() if resident is not None else 0],
        )
        proj_writer = _kernel(
            "mhc_fz_pwriter.cpp",
            p_set,
            [
                ONES,
                SEL,
                P,
                ncol,
                TG,
                1,
                SEMID,
                TPJ,
                plan.NJ,
                SEMX,
                int(fz["xs"]),
                X,
                FX,
                SEM2,
                gpc,
                GG,
                int(p0.x),
                int(p0.y),
                GX,
            ]
            + _acc(x),
            wrt,
            None,
            ttnn.WriterConfigDescriptor(),
            common=[x.buffer_address()],
        )
    else:
        proj_reader = _kernel(
            "mhc_proj5_reader.cpp" if ff else "mhc_proj3_reader.cpp",
            p_set,
            [X, W, TG, plan.NJ, TPJ, G]
            + ([FX, SEM2, gpc, GG, int(p0.x), int(p0.y), GX] if ff else [])
            + _acc(x)
            + _acc(wt),
            rrt,
            None,
            ttnn.ReaderConfigDescriptor(),
            common=[x.buffer_address(), wt.buffer_address()]
            + ([resident.buffer_address()] if resident is not None else []),
        )
        rdef = ([("MHC_XFIRST", "1")] + ([("MHC_WBANK", "1")] if wbank else [])) if xf else []
        rdef += [("MHC_WBF16", "1")] if wbf16 else []
        if resident is not None:
            assert (
                ff and not wbank and not wbf16
            ), "DSV41_KF_TAIL_FPF: the FRONT_FAST reader with interleaved fp32 weights only"
            rdef += [("KFT_FPF", "1")]
        if rdef:
            proj_reader.defines = rdef
        proj_writer = _kernel(
            "mhc_proj4_writer.cpp" if par else "mhc_proj3_writer.cpp",
            p_set,
            [ONES, SEL, P, ncol, TG, 1, SEMID, G, PGPG],
            wrt,
            None,
            ttnn.WriterConfigDescriptor(),
        )
    proj_compute = _kernel(
        "mhc_proj5_compute.cpp" if ff else "mhc_proj3_compute.cpp",
        p_set,
        [X, W, ONES, SEL, SQ, Z, Q1, P, TPJ, G],
        crt,
        None,
        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
    )
    cdef = ([("MHC_WBF16", "1")] if wbf16 else []) + ([("FZ_NG", "1")] if fz else [])
    if cdef:
        proj_compute.defines = cdef
    kernels += [proj_reader, proj_writer, proj_compute]

    # ---------------- post core (post2 compute / writer, post3 reader) ----------------
    # per post core: the pages / groups / tokens it handles (par: its own group: PGPG pages, 1 group, TG tokens)
    NPGL, GL, TL = (PGPG, 1, TG) if par else (NPG, G, plan.T)
    TB = min(TL if par else T, 8)
    CONSTS, Q, SSEL, RAW, MIXES, PP, COMB, OUT, LOG, SKIN = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
    cbs += [
        _cb(u_set, Q, NPGL, TILE, f32),
        _cb(q_set, CONSTS, NCONST, TILE, f32),
        _cb(q_set, SSEL, GL, TILE, f32),
        _cb(q_set, RAW, 1, TILE, f32),
        _cb(q_set, MIXES, 1, TILE, f32),
        _cb(q_set, PP, 1, TILE, f32),
        _cb(q_set, COMB, 1, TILE, f32),
        _cb(q_set, OUT, 3 * TB, TILE, f32),
        _cb(q_set, LOG, 1, TILE, f32),
        _cb(q_set, SKIN, 1, TILE, f32),
    ]
    empty = ttnn.RuntimeArgs()
    qrt = ttnn.RuntimeArgs()
    for g, (cx, cy) in enumerate(post_cores):
        qrt[cx][cy] = [g * TG, max(0, min(TG, plan.tv - g * TG))]  # first token and valid tokens of the group
    if not par:
        qrt = empty
    mp = mhcpost_flags(T, TL, emit_rm, ff)
    if fz and fz["ae"] and not mp["xch"]:
        mp[
            "xch"
        ] = 2  # DSV41_FZMHC ae: the mhcpost unicast exchange (bit-identical) also where the catalog leaves it off (B=4)
    post_w = _kernel(
        "mhc_post4_writer.cpp" if par else "mhc_post2_writer.cpp",
        q_set,
        [PP, SKIN if defer else COMB, OUT, TL if par else T] + _acc(pre) + _acc(post) + _acc(cw),
        qrt,
        None,
        ttnn.WriterConfigDescriptor(),
        common=[pre.buffer_address(), post.buffer_address(), cw.buffer_address()],
    )
    post_c = _kernel(
        "mhc_post2_compute.cpp",
        q_set,
        [iters, _bits(eps), NPGL, _bits(ss_eps), PGPG],
        empty,
        None,
        ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True),
    )
    if defer:
        post_w.defines = [("DEFER_COMB", "1")]
    pcdef = ([("DEFER_COMB", "1")] if defer else []) + (
        [("MHC_SFR", "1"), ("SFR_IT", str(_sfr_it(TL)))] if mp["sfr_p"] else []
    )
    if pcdef:
        post_c.defines = pcdef
    kernels += [
        _kernel(
            "mhc_post3_reader.cpp",
            q_set,
            [CONSTS, Q, SSEL, NPGL, NCONST, GL, plan.TG, plan.PPT, LOG, SKIN, TL, SEMID, NPROJ] + _acc(consts),
            empty,
            None,
            ttnn.ReaderConfigDescriptor(),
            common=[consts.buffer_address()],
        ),
        post_w,
        post_c,
    ]

    # ---------------- collapse + norm cores: the unchanged mhc_cn kernels on the 4x8 rectangle ----------------
    c_cores = [(cx, cy) for cy in range(GY) for cx in range(GX)]
    rt = ttnn.RuntimeArgs()
    for k, (cx, cy) in enumerate(c_cores):
        rt[cx][cy] = [k]
    A, X_, ONES_, HS, SQ_, P_, TOT, W_, RS, TMP, O, RMB, PRE, SLOT = range(14)
    RT, RMU = 14, 15  # DSV41_MHCPOST_XCH: R^T rows from every core; DSV41_MHCPOST_RMU: the untilized row-major copy
    if ff:
        X_ = FX
    # the cn kernels use CB indices 0..13: they live on the disjoint rectangle (indices may repeat across disjoint core sets)
    cbs += [
        _cb(c_set, A, GG, TILE, f32),
        _cb(cs(pcores + c_cores) if ff else c_set, X_, gpc * GG, TILE, f32),
        _cb(c_set, ONES_, 1, TILE, f32),
        _cb(c_set, HS, gpc, 2048, bf16),
        _cb(c_set, SQ_, gpc, TILE, f32),
        _cb(c_set, P_, 1, TILE, f32),
        _cb(c_set, TOT, 1, TILE, f32),
        _cb(c_set, W_, gpc, TILE, f32),
        _cb(c_set, RS, 1, TILE, f32),
        _cb(c_set, TMP, gpc, TILE, f32),
        _cb(c_set, O, gpc, 2048, bf16),
        _cb(c_set, RMB, max(1, (gpc * T * 64 + 4095) // 4096), TILE, bf16),
        _cb(c_set, PRE, 1, TILE, f32),
        _cb(c_set, SLOT, 2, TILE, f32),
    ]
    if mp["xch"]:
        cbs.append(_cb(c_set, RT, 1, TILE, f32))
    if mp["rmu"]:
        cbs.append(_cb(c_set, RMU, gpc, 2048, bf16))
    eps_bits = _bits(D * norm_eps)
    cn_r_def = [("MHC_XCH", str(mp["xch"])), ("XCH_RT", str(RT))] if mp["xch"] else []
    cn_r_def += [("FZ_EARLY_A", "1")] if fz and fz["ae"] else []
    cn_r_def += [("FZ_FWD2", "1")] if fz and fz["xs"] else []  # the two faces of a forwarded quad come from two RISCs
    cn_w_def = [("MHC_RMU", "1"), ("RMU_CB", str(RMU))] if mp["rmu"] else []
    cn_c_def = (
        [d for d in cn_r_def if d[0] not in ("FZ_EARLY_A", "FZ_FWD2")]
        + cn_w_def
        + ([("MHC_SFR", "1"), ("SFR_IT", str(_sfr_it(T)))] if mp["sfr_c"] else [])
        + ([("MHC_CNC", "1")] if mp["cnc"] else [])
    )
    cn_cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    if mp["xch"]:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[RT] = ttnn.UnpackToDestMode.UnpackToDestFp32  # RT reaches dst unrounded (no tf32 src register on the way)
        cn_cc.unpack_to_dest_mode = modes
    cn_kernels = [
        _kernel(
            "mhc_cn2_reader.cpp" if ff else "mhc_cn_reader.cpp",
            c_set,
            [A, X_, W_, PRE, P_, SLOT, TOT, T, nt, GG, gpc, NC, p0.x, p0.y, GX]
            + ([SEM2, (T + 3) // 4] + _acc(pre_in) + _acc(w4) if ff else _acc(x) + _acc(pre_in) + _acc(w4)),
            rt,
            None,
            ttnn.ReaderConfigDescriptor(),
            common=[pre_in.buffer_address(), w4.buffer_address()]
            if ff
            else [x.buffer_address(), pre_in.buffer_address(), w4.buffer_address()],
        ),
        _kernel(
            "mhc_cn2_writer.cpp" if ff else "mhc_cn_writer.cpp",
            c_set,
            [O, RMB, int(emit_rm), T, D * 2, ONES_, gpc] + _acc(h) + _acc(rm_t) + _cx[0],
            rt,
            None,
            ttnn.WriterConfigDescriptor(),
            common=[h.buffer_address(), rm_t.buffer_address()] + _cx[1],
        ),
        _kernel(
            "mhc_cn_compute.cpp",
            c_set,
            [A, X_, ONES_, HS, SQ_, P_, TOT, W_, RS, TMP, O, T, GG, gpc, eps_bits],
            ttnn.RuntimeArgs(),
            None,
            cn_cc,
        ),
    ]
    for kd, df in zip(cn_kernels, (cn_r_def, cn_w_def, cn_c_def)):
        if df:
            kd.defines = df
    kernels += cn_kernels
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    prog.custom_program_hash = _hash(
        0x5D2,
        tuple(_cx[0]),
        int(par),
        int(ff),
        int(lp),
        int(merged),
        T,
        plan.T,
        D,
        S,
        TPJ,
        G,
        ncol,
        iters,
        _bits(eps),
        _bits(ss_eps),
        eps_bits,
        emit_rm,
        str(fidelity),
        tuple(_acc(x)),
        tuple(_acc(wt)),
        tuple(_acc(consts)),
        tuple(_acc(pre_in)),
        tuple(_acc(w4)),
        tuple(_acc(pre)),
        tuple(_acc(post)),
        tuple(_acc(comb)),
        tuple(_acc(h)),
        tuple(_acc(rm_t)),
        int(defer),
        tuple(_acc(skin)) if defer else (),
        int(xf),
        int(wbank),
        int(wbf16),
        resident.buffer_address() if resident is not None else -1,
        *((tuple(sorted(mp.items())),) if any(mp.values()) else ()),
        *((("fz",) + tuple(sorted(fz.items())),) if fz else ()),
    )
    ttnn.generic_op(
        [x, pre_in, w4, wt, consts, pre, post, comb, h]
        + ([skin] if defer else [])
        + [rm_t]
        + ([resident] if resident is not None else []),
        prog,
    )
    if defer:
        groups = (
            [(g, g * TG, max(0, min(TG, plan.tv - g * TG))) for g in range(len(post_cores))] if par else [(0, 0, T)]
        )
        CD.post(mesh, CD.Job(skin, comb, groups, TL if par else T, iters, _bits(eps), fidelity))
    return pre, post, comb, h, rm
