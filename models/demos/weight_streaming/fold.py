# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The layer's last phase, one program a chip: the shared expert, folded into the end pass that produces y.

y[t] = sum over k of w[t, k] routed_row[t K + k] + shared(x[t]), shared(x) = (silu(x W1) * (x W3)) W2.

The shared expert (kernels shared_*.cpp): NCL = 2 clusters, each a band of 4 whole rows of cores (rows 2-5 and 6-9),
GC cores of a band computing and one, the hub, feeding it. Cluster core j owns gate/up pairs NPAIR j .. (all of a
pair's K) and down columns [C0, C0 + DC) (DC = 2 or 3: 120 columns over 46 cores). Row tiles go round-robin to the
clusters (no row is split, so no partials cross clusters). Per row tile every core of the cluster computes its pairs'
gate/up over the whole x row, sends its h tiles to the hub and computes the previous row's down for its columns over
the whole h row. The hub (at the band's NOC1 multicast start corner) is the cluster's only multicaster: it reads each
row tile's 32 token rows from DRAM, tilizes them (double-buffered, so the next tilize overlaps the multicasts),
multicasts them in BK-tile blocks into every core's x ring in stream order, and multicasts each h row once the cores'
h tiles landed in its own h ring. (Every core multicasting its own h tiles - 46 sources into one rectangle - ran at a
tenth of the speed.)

The end pass (kernels fold_*.cpp) on the two remaining rows (0 and 1, 24 cores):
- End core e of cluster c (the row of end cores the cluster sends to) owns the cluster's row tiles i = e, e + NE, ..
  (global r = c + NCL i), in the order the cluster produces them.
- Each shared down core pack-untilizes its columns of a row tile's 32 rows and writes them, posted on NOC1, half a row
  tile at a time into the owning end core's L1 ring (two slots of 16 rows), then its flag word (posted, the same
  command buffer: it lands after the rows); before reusing a slot it waits for the end core's credit.
- The end core reads each token's K routed rows (NOC0), copies the shared row from its ring, multiplies and sums in
  DEST (weights bf16, 1.0 for the shared row), writes y posted on NOC1 with a fence, and returns the slot's credit to
  the writers on NOC0, so nothing enters a cluster's multicast rectangle on NOC1 from outside.
NoCs: every DRAM read on NOC0 (the BRISCs: weight preload, x gather); the multicasts, the in-cluster unicasts and the
posted row writes on NOC1 (the NCRISCs), so nothing from outside a cluster lands on its multicast NoC and no
acknowledged DRAM write shares a NoC with DRAM reads. L1: a sharded tensor takes its address range on every core, so
the end cores' token rows, y rows and weights are plain circular buffers (on the end cores only; the rows first, at
the 64-B aligned base, for the DRAM reads) and only the ring and small state are tensors."""

from dataclasses import dataclass

import torch
import ttnn

from models.demos.weight_streaming.common import (
    TILE_BYTES,
    activation_named_args,
    cb,
    crs,
    interleave_gu,
    kernel,
    mclink_defines,
    noc,
    noc_rects,
    sharded_l1,
    stamps_tensor,
)

# one NOC1 multicast over each band's bounding box (the DRAM / L2CPU columns inside it are skipped): 9.62 -> 9.36 ms
# on QB (400G) against two multicasts a block, one each side of the DRAM column
GAPMC = __import__("os").environ.get("WS_FOLD_GAPMC", "1") == "1"
CB_ROWS, CB_W, CB_OUT = 20, 21, 22  # (the end pass's CBs, beside the shared expert's)


@dataclass
class SharedConfig:
    T: int = 31250
    H: int = 3840
    IS: int = 2944
    GC: int = 46  # cores a cluster
    NCL: int = 2
    BK: int = 24  # x block (K-tiles): larger blocks, fewer multicasts
    NX: int = 9  # x ring blocks (<= 2 KT / BK - 1: the h ring's no-credit bound)
    NS: int = 3  # h ring rows
    NF: int = 1  # x feeders a cluster (the hub)
    XRM: int = 1  # row tiles of a feeder's row-major x staging (CB 7)
    XST: int = 2  # row tiles of a feeder's tilized x staging (CB 8): the next tilize overlaps the multicasts
    S: int = 12  # result rows a token
    KSH: int = 12  # (the shared expert's row of a token in the unfolded layout: a compile-time arg, unused folded)
    glu: int = 3
    w_dt: object = ttnn.bfloat4_b
    x_dt: object = ttnn.bfloat8_b
    h_dt: object = ttnn.bfloat8_b  # (bf16: twice the h multicast bytes, about 1.2x the time)
    out_dt: object = ttnn.bfloat16
    fidelity: object = ttnn.MathFidelity.LoFi
    avoid: tuple = ()
    row0: int = 2  # the clusters' first row (rows 0 and 1 are the end pass's)

    KT = property(lambda s: s.H // 32)
    HT = property(lambda s: s.H // 32)
    PAIRS = property(lambda s: s.IS // 32)
    NPAIR = property(lambda s: s.PAIRS // s.GC)
    KTD = property(lambda s: s.IS // 32)
    R = property(lambda s: -(-s.T // 32))  # row tiles
    NB = property(lambda s: s.KT // s.BK)  # x blocks a row


def clusters(mesh, cfg: SharedConfig):
    """NCL bands of whole rows from row0, each of at least GC + 1 cores: (band cores, the GC active ones, the x feeders:
    the hub). A band may span NoC sub-rectangles - Blackhole's Tensix columns jump over the DRAM columns: the hub, the
    core with the largest NoC (x, y), starts its own; the others lie at smaller x, so its NOC1 multicasts reach them
    without wrapping."""
    g = mesh.compute_with_storage_grid_size()
    h = -(-(cfg.GC + 1) // g.x)
    starts, y0 = [], cfg.row0
    while y0 + h <= g.y and len(starts) < cfg.NCL:
        if any(y0 <= y < y0 + h for _, y in cfg.avoid):
            y0 += 1
            continue
        starts.append(y0)
        y0 += h
    assert len(starts) == cfg.NCL, f"{len(starts)} bands of {h} rows"
    out = []
    for ys in starts:
        rect = [(x, y) for y in range(ys, ys + h) for x in range(g.x)]
        hub = max(rect, key=lambda cc: noc(mesh, *cc))
        act = [cc for cc in rect if cc != hub][: cfg.GC]
        out.append((rect, act, ([hub] + [cc for cc in rect if cc != hub and cc not in act])[: cfg.NF]))
    return out


def shared_weights(mesh, cfg: SharedConfig, w1, w3, w2):
    """Device weights (replicated): the gate/up matrix [H, 2 I] (32-column gate / up tiles interleaved) and W2
    [I, H]."""
    t = lambda m: ttnn.from_torch(
        m, dtype=cfg.w_dt, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    return t(interleave_gu(w1.float(), w3.float())), t(w2.float())


def shared_parts(mesh, cfg: SharedConfig, x_t, w13_t, w2_t, res_t, fold):
    """The shared expert's kernels, CBs, semaphores, io tensors, stamps, active cores and clusters (a dict); its rows
    go into the end cores' L1 rings. fold: ends (per cluster its end cores, logical), ring, flags (end cores' L1
    addresses), fcred, fscr (L1 tensors on the active cores), master (the start barrier's master core, NoC xy)."""
    assert cfg.PAIRS % cfg.GC == 0 and cfg.KT % cfg.BK == 0 and cfg.NX <= 2 * cfg.NB - 1 and cfg.NS == 3
    KT, KTD, HT, BK, NX, NS, GC, NPAIR = cfg.KT, cfg.KTD, cfg.HT, cfg.BK, cfg.NX, cfg.NS, cfg.GC, cfg.NPAIR
    GW = 2 * NPAIR
    cl = clusters(mesh, cfg)
    every = [c for rect, _, _ in cl for c in rect]
    active = [c for _, act, _ in cl for c in act]
    feeders = [f for _, _, fs in cl for f in fs]
    xtile, htile = TILE_BYTES[cfg.x_dt], TILE_BYTES[cfg.h_dt]
    w16 = lambda n: sharded_l1(mesh, every, [n, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    xring = sharded_l1(mesh, every, [NX * BK * 32, 32], cfg.x_dt, ttnn.TILE_LAYOUT)
    hring = sharded_l1(mesh, every, [NS * KTD * 32, 32], cfg.h_dt, ttnn.TILE_LAYOUT)
    xflags, xprog, hflags, hcnt = w16(NX), w16(GC), w16(NS), w16(NS)
    dcmax = -(-HT // GC)
    ysh = sharded_l1(mesh, every, [2 * dcmax * 32, 32], cfg.out_dt, ttnn.TILE_LAYOUT)  # (row writes: 64 B aligned)
    st = stamps_tensor(mesh, active)
    hst = stamps_tensor(mesh, feeders)
    # down columns: the first HT % GC cores of a cluster take one more
    base, extra = HT // GC, HT % GC
    dc_of = lambda j: base + (1 if j < extra else 0)
    c0_of = lambda j: j * base + min(j, extra)
    dm = lambda risc: ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0 if risc == 0 else ttnn.DataMovementProcessor.RISCV_1,
        noc=ttnn.NOC.NOC_0 if risc == 0 else ttnn.NOC.NOC_1,
    )
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=cfg.fidelity, fp32_dest_acc_en=True)
    cdefs = [("WC_GLU", str(cfg.glu))]
    geo = []  # per cluster: rows, blocks, NOC1 multicast (sub-)rectangles (the hub's first) with their cores, feeders
    for c, (rect, act, fs) in enumerate(cl):
        rows = len(range(c, cfg.R, cfg.NCL))
        hx, hy = noc(mesh, *fs[0])
        rs = sorted(noc_rects(mesh, rect), key=lambda r: not (r[0] <= hx <= r[2] and r[1] <= hy <= r[3]))
        if GAPMC:  # one multicast over the band's bounding box (the non-Tensix columns inside it are skipped)
            ns = [noc(mesh, *cc) for cc in rect]
            rs = [(min(n[0] for n in ns), min(n[1] for n in ns), hx, hy, len(rect))]
        assert (rs[0][2], rs[0][3]) == (hx, hy) and all(r[2] < hx for r in rs[1:]), "the hub starts its sub-rectangle"
        sub = [[r[2], r[3], r[0], r[1], r[4]] for r in rs]
        fxy = [noc(mesh, *f)[0] | noc(mesh, *f)[1] << 8 for f in fs]
        geo.append((rows, rows * cfg.NB, sub, len(rect), fxy))
    kernels = []
    xy = lambda c: noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8
    standalone = fold is None
    if standalone:
        fold = dict(master=xy(feeders[0]), ends=[[] for _ in cl], ring=0, flags=0)
    master = fold["master"]
    # the x feeders: gather (BRISC, NOC0), tilize (compute), multicasts (NCRISC, NOC1; the hub also the h rows)
    h_rt = [ttnn.RuntimeArgs() for _ in range(3)]
    for c, (_, _, fs) in enumerate(cl):
        rows, nblk, r1, nrec, _ = geo[c]
        NF = len(fs)
        for f, (x, y) in enumerate(fs):
            own = len(range(f, rows, NF))
            h_rt[0][x][y] = [x_t.buffer_address(), c, f, NF, rows, 0, 0, 0, hst.buffer_address()]
            h_rt[1][x][y] = [own, 0, 0, 0, 0, 0, 0, 0, hst.buffer_address()]
            h_rt[2][x][y] = (
                [f, NF, rows]
                + r1[0]
                + [hst.buffer_address(), int(f == 0), len(r1)]
                + sum(r1[1:], [])
                + [master, int(standalone and (x, y) == feeders[0])]
                + (
                    [len(active + feeders)] + [xy(m) for m in active + feeders]
                    if standalone and (x, y) == feeders[0]
                    else []
                )
            )
    fset = crs(feeders)
    kernels += [
        ttnn.KernelDescriptor(
            kernel_source=kernel("shared_hub.cpp"),
            core_ranges=fset,
            compile_time_args=[KT, cfg.NCL, cfg.H * 2] + list(ttnn.TensorAccessorArgs(x_t).get_compile_time_args()),
            defines=[("WSH_ROLE", "0")],
            runtime_args=h_rt[0],
            config=dm(0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("shared_hub.cpp"),
            core_ranges=fset,
            compile_time_args=[KT],
            defines=[("WSH_ROLE", "1")],
            runtime_args=h_rt[1],
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("shared_hub.cpp"),
            core_ranges=fset,
            compile_time_args=[BK, KTD, NX, NS, GC, xring.buffer_address(), xflags.buffer_address()]
            + [xprog.buffer_address(), hring.buffer_address(), hflags.buffer_address(), hcnt.buffer_address()]
            + [xtile, htile, KT],
            defines=[("WSH_ROLE", "2")] + mclink_defines(),
            runtime_args=h_rt[2],
            config=dm(1),
        ),
    ]
    # the cluster cores, one kernel set per down width
    for DC in sorted({dc_of(j) for j in range(GC)}):
        wr_rt, rd_rt, cp_rt, cores = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), []
        for c, (rect, act, fs) in enumerate(cl):
            rows, nblk, _, _, fxy = geo[c]
            for j, (x, y) in enumerate(act):
                if dc_of(j) != DC:
                    continue
                cores.append((x, y))
                wr_rt[x][y] = [w13_t.buffer_address(), w2_t.buffer_address(), j, c0_of(j)]
                rd_rt[x][y] = (
                    [j, rows, nblk, c0_of(j), c, res_t.buffer_address(), cfg.T, len(fxy)]
                    + fxy
                    + [xy(e) for e in fold["ends"][c]]
                    + [master]
                )
                cp_rt[x][y] = [st.buffer_address(), rows]
        cs = crs(cores)
        kernels += [
            ttnn.KernelDescriptor(
                kernel_source=kernel("shared_writer.cpp"),
                core_ranges=cs,
                compile_time_args=[KT, GW, 2 * cfg.PAIRS, KTD, DC, HT]
                + list(ttnn.TensorAccessorArgs(w13_t).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(w2_t).get_compile_time_args()),
                runtime_args=wr_rt,
                config=dm(0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=kernel("shared_reader.cpp"),
                core_ranges=cs,
                compile_time_args=[NPAIR, BK, KTD, DC, NS, NX, xflags.buffer_address(), xprog.buffer_address()]
                + [hring.buffer_address(), hflags.buffer_address(), hcnt.buffer_address(), htile]
                + [cfg.S, cfg.KSH, cfg.H * 2, cfg.NCL, KT]
                + list(ttnn.TensorAccessorArgs(res_t).get_compile_time_args())
                + [
                    len(fold["ends"][0]),
                    fold["ring"],
                    fold["flags"],
                    0 if standalone else fold["fcred"].buffer_address(),
                ]
                + [0 if standalone else fold["fscr"].buffer_address(), GC],
                defines=[("EP_SHARED", "1")] if standalone else [],
                runtime_args=rd_rt,
                config=dm(1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=kernel("shared_compute.cpp"),
                core_ranges=cs,
                compile_time_args=[KT, NPAIR, BK, KTD, DC],
                named_compile_time_args=activation_named_args(),
                defines=cdefs,
                runtime_args=cp_rt,
                config=ccfg,
            ),
        ]
    aset = crs(active)
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(0, xring),
        cb(1, cfg.w_dt, KT * GW, aset),
        ttnn.cb_descriptor_from_sharded_tensor(2, hring),
        cb(3, cfg.w_dt, KTD * dcmax, aset),
        cb(7, ttnn.bfloat16, cfg.XRM * KT, fset),  # (row tiles of 32 token rows)
        cb(8, cfg.x_dt, cfg.XST * KT, fset),
        cb(16, cfg.h_dt, 2 * NPAIR, aset),
    ]
    # CB 17: two row tiles of the core's own DC (a ring of 2 dcmax pages would wrap a DC 3 push when dcmax is 4)
    for DC in sorted({dc_of(j) for j in range(GC)}):
        dcs_ = crs([xy for _, act, _ in cl for j, xy in enumerate(act) if dc_of(j) == DC])
        cbs.append(
            ttnn.cb_descriptor_from_sharded_tensor(
                17, ysh, total_size=2 * DC * TILE_BYTES[cfg.out_dt], core_ranges=dcs_
            )
        )
    # (0, 1 here; 2, 3 - the start barrier - on the end cores too: build_fold)
    sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=crs(active + feeders), initial_value=0) for s in range(2)]
    io = [x_t, w13_t, w2_t, xring, hring, xflags, xprog, hflags, hcnt, ysh, st, hst]
    if standalone:
        sems += [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs(active + feeders), initial_value=0) for i in (2, 3)]
    else:
        io += [fold["fcred"], fold["fscr"]]
    return dict(
        kernels=kernels,
        cbs=cbs,
        sems=sems,
        io=io + [res_t],
        stamps=(st, hst),
        active=active,
        feeders=feeders,
        clusters=cl,
    )


def end_tokens(c, e, NE, NCL, R, T):
    """End core e of cluster c's tokens."""
    n, k = 0, 0
    while c + NCL * (e + NE * k) < R:
        t0 = (c + NCL * (e + NE * k)) * 32
        n += max(0, min(32, T - t0))
        k += 1
    return n


def build_fold(mesh, cfg: SharedConfig, K, x_t, w13_t, w2_t, rows_t, w_t, y_t, fence_t, nbuf=4, pw=6):
    """The fold's mesh program; returns (mesh program, io tensors, stamps (shared, its hubs, end cores)). rows_t: the
    routed rows [T K + spare, H] row-major; w_t: the gate weights [TX, 16] fp32; y_t: [T, H] row-major; fence_t:
    NUM_DRAM_BANKS 64-B pages (the y writes' fence); nbuf: tokens of routed-row reads in flight an end core, pw: their
    pages in flight (QB 400G: unbounded - a token's 12 at once, up to 48 - 9.36 ms, 6 8.76, 4-8 8.76-8.83, 2 9.36)."""
    g = mesh.compute_with_storage_grid_size()
    ends = [[(x, c) for x in range(g.x)] for c in range(cfg.NCL)]  # (end row c: cluster c's end cores)
    fidelity = ttnn.MathFidelity.HiFi2
    cl = clusters(mesh, cfg)
    active = [a for _, act, _ in cl for a in act]
    ecores = [c for e in ends for c in e]
    NE, NCL, GC, T, H = len(ends[0]), cfg.NCL, cfg.GC, cfg.T, cfg.H
    R, S, rowb = cfg.R, K + 1, H * 2
    TPR = -(-H // 1024)  # tile slots a row (3840 = 3.75 x 1024 elements: 4)
    tpr_defs = [("FOLD_TPR", str(TPR))]
    ering = sharded_l1(mesh, ecores, [2 * 16, H], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)  # 2 slots of 16 rows
    eflags = sharded_l1(mesh, ecores, [2 * GC, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    fcred = sharded_l1(mesh, active, [NE, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    fscr = sharded_l1(mesh, active, [1, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    sh = shared_parts(
        mesh,
        cfg,
        x_t,
        w13_t,
        w2_t,
        rows_t,
        fold=dict(
            ends=ends,
            ring=ering.buffer_address(),
            flags=eflags.buffer_address(),
            fcred=fcred,
            fscr=fscr,
            master=noc(mesh, *ends[0][0])[0] | noc(mesh, *ends[0][0])[1] << 8,
        ),
    )
    w_scr = sharded_l1(mesh, ecores, [1, 16 * nbuf + 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    w_l1 = (w_scr.buffer_address() + 63) // 64 * 64
    est = stamps_tensor(mesh, ecores)
    xy = lambda c: noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8
    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    # (the start barrier: every writer and end core counts in at the master, end core 0 of cluster 0)
    master = xy(ends[0][0])
    feeders = sh["feeders"]
    members = [xy(a) for a in active + feeders] + [xy(c) for c in ecores]
    for c in range(NCL):
        writers = [xy(a) for a in cl[c][1]]
        for e, (x, y) in enumerate(ends[c]):
            rd_rt[x][y] = (
                [rows_t.buffer_address(), w_t.buffer_address(), c, e, est.buffer_address()]
                + writers
                + [master]
                + ([len(members)] + members if (c, e) == (0, 0) else [])
            )
            wr_rt[x][y] = [y_t.buffer_address(), c, e, est.buffer_address(), fence_t.buffer_address()]
            cp_rt[x][y] = [end_tokens(c, e, NE, NCL, R, T), est.buffer_address()]
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    dm = lambda risc, nc: ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0 if risc == 0 else ttnn.DataMovementProcessor.RISCV_1,
        noc=ttnn.NOC.NOC_0 if nc == 0 else ttnn.NOC.NOC_1,
    )
    eset = crs(ecores)
    kernels = sh["kernels"] + [
        ttnn.KernelDescriptor(
            kernel_source=kernel("fold_reader.cpp"),
            core_ranges=eset,
            compile_time_args=[K, rowb, w_l1, nbuf, 2 * S * 2048, NE, NCL, R, T, ering.buffer_address()]
            + [eflags.buffer_address(), GC, fcred.buffer_address(), CB_ROWS, CB_W]
            + ta(rows_t)
            + ta(w_t),
            defines=(
                [("FOLD_ABL", __import__("os").environ["WS_FABL"])] if __import__("os").environ.get("WS_FABL") else []
            )
            + [("FOLD_PW", __import__("os").environ.get("WS_FOLD_PW", str(pw)))]
            + [("WS_RVC", __import__("os").environ.get("WS_FOLD_RVC", "0"))]  # (scratch: read_vc.hpp)
            + tpr_defs,
            runtime_args=rd_rt,
            config=dm(1, 0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("fold_writer.cpp"),
            core_ranges=eset,
            compile_time_args=[rowb, NE, NCL, R, T, CB_OUT] + ta(y_t) + ta(fence_t),
            defines=tpr_defs,
            runtime_args=wr_rt,
            config=dm(0, 1),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("fold_compute.cpp"),
            core_ranges=eset,
            compile_time_args=[S],
            defines=[("WE_ROWS_CB", str(CB_ROWS)), ("WE_W_CB", str(CB_W)), ("WE_OUT_CB", str(CB_OUT))] + tpr_defs,
            runtime_args=cp_rt,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True),
        ),
    ]
    cbs = sh["cbs"] + [  # (the rows first: the end cores' CB region starts 64 B aligned; sizes multiples of 64)
        cb(CB_ROWS, ttnn.bfloat16, nbuf * S * TPR, eset),
        cb(CB_OUT, ttnn.bfloat16, 2 * TPR, eset),
        cb(CB_W, ttnn.bfloat16, 2 * S, eset),
    ]
    bset = crs(active + feeders + ecores)
    sems = sh["sems"] + [ttnn.SemaphoreDescriptor(id=i, core_ranges=bset, initial_value=0) for i in (2, 3)]
    p = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    Rm, Cn = tuple(mesh.shape)
    mpd = ttnn.MeshProgramDescriptor()
    mpd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(Rm - 1, Cn - 1))] = p
    st, hst = sh["stamps"]
    io = sh["io"][:-1] + [ering, eflags, w_scr, est, w_t, fence_t, rows_t, y_t]
    return mpd, io, (st, hst, est)


def fold_span_us(sts, ci, clk):
    """The fold's device time on chip ci: the earliest compute start (shared or end cores) to the latest compute
    end."""
    s = [ttnn.to_torch(ttnn.get_device_tensors(t)[ci]).to(torch.int64) & 0xFFFFFFFF for t in (sts[0], sts[2])]
    s = [v.reshape(-1, 8 * 64) for v in s]
    base = int(s[0][0, 0])
    rel = lambda v: ((v - base + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
    start = min(int(rel(v[:, 0]).min()) for v in s)
    end = max(int(rel(v[:, 63]).max()) for v in s)
    return (end - start) / clk
