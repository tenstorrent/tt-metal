# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

import torch

import ttnn

from . import kernel_args
from .common import TILE_BYTES, activation_named_args, cb, crs, interleave_gu, kernel, noc, sharded_l1, stamps_tensor


@dataclass
class SharedConfig:
    T: int = 31250
    H: int = 3840
    IS: int = 2944
    GC: int = 46  # cores a cluster
    NCL: int = 2
    BK: int = 24  # x block (K-tiles): larger blocks, fewer multicasts
    NX: int = 9  # x ring blocks (< (NS - 1) * NB: the h ring's no-credit bound)
    NS: int = 3  # h ring rows
    NF: int = 1  # x feeders a cluster (the hub, then the rectangle's other cores without weights; more feeders put
    # more multicast sources into the rectangle: slower)
    XRM: int = 1  # row tiles of a feeder's row-major x staging (CB 7)
    XST: int = 2  # row tiles of a feeder's tilized x staging (CB 8): the next tilize overlaps the multicasts
    S: int = 13  # result rows a token
    KSH: int = 12  # this op's row of a token
    glu: int = 3
    w_dt: object = ttnn.bfloat4_b
    x_dt: object = ttnn.bfloat8_b
    h_dt: object = ttnn.bfloat8_b  # (bf16: twice the h multicast bytes, about 1.2x the time)
    out_dt: object = ttnn.bfloat16
    fidelity: object = ttnn.MathFidelity.LoFi
    row0: int = 0
    avoid: tuple = ()  # logical cores the clusters leave out (another program's, running at the same time)

    KT = property(lambda s: s.H // 32)
    HT = property(lambda s: s.H // 32)
    PAIRS = property(lambda s: s.IS // 32)
    NPAIR = property(lambda s: s.PAIRS // s.GC)
    KTD = property(lambda s: s.IS // 32)
    R = property(lambda s: -(-s.T // 32))  # row tiles
    NB = property(lambda s: s.KT // s.BK)  # x blocks a row
    # The two L1 rings on every cluster core. Other programs borrow them while the shared expert is not running (EP
    # lists: ep.check_lists_arena; the fold's end ring: check_fold_ring), so their sizes are part of those contracts.
    x_ring_bytes = property(lambda s: s.NX * s.BK * TILE_BYTES[s.x_dt])
    h_ring_bytes = property(lambda s: s.NS * s.KTD * TILE_BYTES[s.h_dt])


FOLD_SLOTS, FOLD_SLOT_ROWS = 2, 16  # the fold's end ring: two 16-row BF16 slots of H, at the h ring's address


def check_fold_ring(cfg: SharedConfig):
    """Raise ValueError unless the fold's end ring fits in the h ring it is placed over (MoE() checks this when it is
    built). BF16 multicasts with resident BFP8 weights leave NS = 2 rows: enough for BF16 h, not for BFP8 h."""
    need = FOLD_SLOTS * FOLD_SLOT_ROWS * cfg.H * 2
    if cfg.h_ring_bytes < need:
        raise ValueError(
            f"the fold's end ring needs {need} B of the shared h ring, which has {cfg.h_ring_bytes} B (raise NS)"
        )


TPR = 4
CB_ROWS, CB_W, CB_OUT = 20, 21, 22


def clusters(mesh, cfg: SharedConfig):
    """Two bands of workers, reserving one multicast hub per band."""
    g = mesh.compute_with_storage_grid_size()
    # (a rectangle of whole rows may span NoC sub-rectangles - Blackhole's Tensix columns jump over the DRAM
    # columns: the hub, the core with the largest NoC (x, y), starts its own; the others lie at smaller x, so
    # its NOC1 multicasts reach them without wrapping)
    h = -(-(cfg.GC + 1) // g.x)
    bad = {yy for _, yy in cfg.avoid}  # (bands of whole rows: a row with an avoided core is skipped)
    starts, y0 = [], cfg.row0
    while y0 + h <= g.y and len(starts) < cfg.NCL:
        if any(yy in bad for yy in range(y0, y0 + h)):
            y0 += 1
            continue
        starts.append(y0)
        y0 += h
    assert len(starts) == cfg.NCL, f"{len(starts)} bands of {h} rows clear of {sorted(cfg.avoid)}"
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


def _dm_config(risc, noc_id):
    """A data movement kernel's config: RISCV_0 (BRISC) or RISCV_1 (NCRISC) on NOC0 or NOC1."""
    return ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0 if risc == 0 else ttnn.DataMovementProcessor.RISCV_1,
        noc=ttnn.NOC.NOC_0 if noc_id == 0 else ttnn.NOC.NOC_1,
    )


def _accessor_args(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _xy(mesh, core):
    """A logical core's NoC coordinates packed as x | y << 8 (the kernels' format)."""
    return noc(mesh, *core)[0] | noc(mesh, *core)[1] << 8


def _on_whole_mesh(mesh, program):
    """The mesh program descriptor running program on every device of the mesh."""
    rows, cols = tuple(mesh.shape)
    mpd = ttnn.MeshProgramDescriptor()
    mpd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(rows - 1, cols - 1))] = program
    return mpd


def build_shared(mesh, cfg: SharedConfig, x_t, w13_t, w2_t, res_t):
    """generic_op mesh program of the shared expert; returns (mesh program, io tensors, stamps, active cores). res_t
    has NUM_DRAM_BANKS spare rows from T S (the posted row writes' fence)."""
    pt = shared_parts(mesh, cfg, x_t, w13_t, w2_t, res_t)
    p = ttnn.ProgramDescriptor(kernels=pt["kernels"], semaphores=pt["sems"], cbs=pt["cbs"])
    return _on_whole_mesh(mesh, p), pt["io"], pt["stamps"], pt["active"]


def _shared_buffers(mesh, cfg, every, active, feeders, fold):
    """The shared expert's L1 tensors, allocated in a fixed order (it sets their addresses): the x ring, the h ring,
    the state words (x flags, XPROG, h flags, h counts), the down output staging and the stamps."""
    NX, NS, GC, BK, KTD = cfg.NX, cfg.NS, cfg.GC, cfg.BK, cfg.KTD
    # (state words: one uint32 every 16 B, n of them)
    words16 = lambda n: sharded_l1(mesh, every, [n, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    xring = sharded_l1(mesh, every, [NX * BK * 32, 32], cfg.x_dt, ttnn.TILE_LAYOUT)
    # Fold receives two 16-row BF16 slots on disjoint end cores at the H ring address.
    hcores = every
    if fold:
        ends = [core for group in fold["ends"] for core in group]
        assert set(every).isdisjoint(ends)
        check_fold_ring(cfg)
        hcores = every + ends
    hring = sharded_l1(mesh, hcores, [NS * KTD * 32, 32], cfg.h_dt, ttnn.TILE_LAYOUT)
    xflags, xprog, hflags, hcnt = words16(NX), words16(GC), words16(NS), words16(NS)
    dcmax = -(-cfg.HT // GC)
    ysh = sharded_l1(mesh, every, [2 * dcmax * 32, 32], cfg.out_dt, ttnn.TILE_LAYOUT)  # (row writes: 64 B aligned)
    st = stamps_tensor(mesh, active)
    hst = stamps_tensor(mesh, feeders)
    return dict(xring=xring, hring=hring, xflags=xflags, xprog=xprog, hflags=hflags, hcnt=hcnt, ysh=ysh, st=st, hst=hst)


def _cluster_geometry(mesh, cfg, cl):
    """Per cluster: (row tiles, x blocks, NOC1 multicast (sub-)rectangles (the hub's first) as [x0, y0, x1, y1,
    cores], rectangle cores, feeders' NoC x | y << 8)."""
    geo = []
    for c, (rect, act, fs) in enumerate(cl):
        rows = len(range(c, cfg.R, cfg.NCL))  # (row tiles c, c + NCL, ..)
        hx, hy = noc(mesh, *fs[0])
        # One multicast spans the gaps between worker columns: from the smallest NoC (x, y) to the hub's.
        ns = [noc(mesh, *cc) for cc in rect]
        rs = [(min(n[0] for n in ns), min(n[1] for n in ns), hx, hy, len(rect))]
        sub = [[r[2], r[3], r[0], r[1], r[4]] for r in rs]  # (NOC1 multicasts start at the larger corner)
        fxy = [noc(mesh, *f)[0] | noc(mesh, *f)[1] << 8 for f in fs]
        geo.append((rows, rows * cfg.NB, sub, len(rect), fxy))
    return geo


def _feeder_runtime_args(cl, geo, feeders, fold, x_t, hst, master, members):
    """The x feeders' runtime args, one RuntimeArgs per role (0 gather, 1 tilize, 2 multicasts)."""
    feeder_rt = [ttnn.RuntimeArgs() for _ in range(3)]
    for c, (_, _, fs) in enumerate(cl):
        rows, _, subs, _, _ = geo[c]
        NF = len(fs)
        for f, (x, y) in enumerate(fs):
            own = len(range(f, rows, NF))  # (feeder f takes the cluster's row tiles f, f + NF, ..)
            feeder_rt[0][x][y] = kernel_args.WSH_HUB_READ_RT.pack(
                X=x_t.buffer_address(), CL=c, F=f, NF=NF, ROWS=rows, UNUSED=[0, 0, 0], STAMPS=hst.buffer_address()
            )
            feeder_rt[1][x][y] = kernel_args.WSH_HUB_TILIZE_RT.pack(
                ROWS=own, UNUSED=[0] * 7, STAMPS=hst.buffer_address()
            )
            # (the start barrier's master: the first hub, unless the fold's end core 0 is)
            first = not fold and (x, y) == feeders[0]
            hub_sub = subs[0]
            feeder_rt[2][x][y] = kernel_args.WSH_HUB_MCAST_RT.pack(
                F=f,
                NF=NF,
                ROWS=rows,
                MX0=hub_sub[0],
                MY0=hub_sub[1],
                MX1=hub_sub[2],
                MY1=hub_sub[3],
                NREC=hub_sub[4],
                STAMPS=hst.buffer_address(),
                HUB=int(f == 0),
                NSUB=len(subs),
                SUBS=sum(subs[1:], []) + [master, int(first)] + ([len(members)] + members if first else []),
            )
    return feeder_rt


def _feeder_kernels(cfg, x_t, bufs, feeder_rt, feeder_set):
    """The x feeders' three kernels (one wsh_hub.cpp source per RISC)."""
    KT = cfg.KT
    xtile, htile = TILE_BYTES[cfg.x_dt], TILE_BYTES[cfg.h_dt]
    read_ct = kernel_args.WSH_HUB_READ_CT.pack(KT=KT, NCL=cfg.NCL, XROW=cfg.H * 2, X_ACCESSOR=_accessor_args(x_t))
    mcast_ct = kernel_args.WSH_HUB_MCAST_CT.pack(
        BK=cfg.BK,
        KTD=cfg.KTD,
        NX=cfg.NX,
        NS=cfg.NS,
        GC=cfg.GC,
        XRING=bufs["xring"].buffer_address(),
        XFLAGS=bufs["xflags"].buffer_address(),
        XPROG=bufs["xprog"].buffer_address(),
        HRING=bufs["hring"].buffer_address(),
        HFLAGS=bufs["hflags"].buffer_address(),
        HCNT=bufs["hcnt"].buffer_address(),
        XTILE=xtile,
        HTILE=htile,
        KT=KT,
    )
    return [
        ttnn.KernelDescriptor(
            kernel_source=kernel("wsh_hub.cpp"),
            core_ranges=feeder_set,
            compile_time_args=read_ct,
            defines=kernel_args.defines(kernel_args.WSH_HUB_READ_CT, kernel_args.WSH_HUB_READ_RT) + [("WSH_ROLE", "0")],
            runtime_args=feeder_rt[0],
            config=_dm_config(0, 0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("wsh_hub.cpp"),
            core_ranges=feeder_set,
            compile_time_args=kernel_args.WSH_HUB_TILIZE_CT.pack(KT=KT),
            defines=kernel_args.defines(kernel_args.WSH_HUB_TILIZE_CT, kernel_args.WSH_HUB_TILIZE_RT)
            + [("WSH_ROLE", "1")],
            runtime_args=feeder_rt[1],
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("wsh_hub.cpp"),
            core_ranges=feeder_set,
            compile_time_args=mcast_ct,
            defines=kernel_args.defines(kernel_args.WSH_HUB_MCAST_CT, kernel_args.WSH_HUB_MCAST_RT)
            + [("WSH_ROLE", "2")],
            runtime_args=feeder_rt[2],
            config=_dm_config(1, 1),
        ),
    ]


def _cluster_kernels(mesh, cfg, cl, geo, fold, w13_t, w2_t, res_t, bufs, master, ccfg, cdefs):
    """The cluster cores' writer / reader / compute kernels, one set per down width DC (the first HT % GC cores of a
    cluster take one more down column)."""
    KT, KTD, HT, BK, NX, NS, GC, NPAIR = cfg.KT, cfg.KTD, cfg.HT, cfg.BK, cfg.NX, cfg.NS, cfg.GC, cfg.NPAIR
    GW = 2 * NPAIR
    htile = TILE_BYTES[cfg.h_dt]
    base, extra = HT // GC, HT % GC
    dc_of = lambda j: base + (1 if j < extra else 0)  # core j's down columns
    c0_of = lambda j: j * base + min(j, extra)  # core j's first down column
    hring = bufs["hring"]
    kernels = []
    for DC in sorted({dc_of(j) for j in range(GC)}):
        wr_rt, rd_rt, cp_rt, cores = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), []
        for c, (rect, act, fs) in enumerate(cl):
            rows, nblk, _, _, fxy = geo[c]
            for j, (x, y) in enumerate(act):
                if dc_of(j) != DC:
                    continue
                cores.append((x, y))
                wr_rt[x][y] = kernel_args.WSH_WRITER_RT.pack(
                    W=w13_t.buffer_address(), WD=w2_t.buffer_address(), J=j, C0=c0_of(j)
                )
                end_xy = [_xy(mesh, e) for e in fold["ends"][c]] if fold else []
                rd_rt[x][y] = kernel_args.WSH_READER_RT.pack(
                    J=j,
                    ROWS=rows,
                    NBLK=nblk,
                    C0=c0_of(j),
                    CL=c,
                    RESULT=res_t.buffer_address(),
                    T=cfg.T,
                    NF=len(fxy),
                    FEEDERS=fxy + end_xy + [master],
                )
                cp_rt[x][y] = kernel_args.WSH_COMPUTE_RT.pack(STAMPS=bufs["st"].buffer_address(), ROWS=rows)
        core_set = crs(cores)
        writer = ttnn.KernelDescriptor(
            kernel_source=kernel("wsh_writer.cpp"),
            core_ranges=core_set,
            compile_time_args=kernel_args.WSH_WRITER_CT.pack(
                KT=KT,
                GW=GW,
                WCOLS=2 * cfg.PAIRS,
                KTD=KTD,
                DC=DC,
                HT=HT,
                ACCESSORS=_accessor_args(w13_t) + _accessor_args(w2_t),
            ),
            defines=kernel_args.defines(kernel_args.WSH_WRITER_CT, kernel_args.WSH_WRITER_RT),
            runtime_args=wr_rt,
            config=_dm_config(0, 0),
        )
        reader_ct = kernel_args.WSH_READER_CT.pack(
            NPAIR=NPAIR,
            BK=BK,
            KTD=KTD,
            DC=DC,
            NS=NS,
            NX=NX,
            XFLAGS=bufs["xflags"].buffer_address(),
            XPROG=bufs["xprog"].buffer_address(),
            HRING=hring.buffer_address(),
            HFLAGS=bufs["hflags"].buffer_address(),
            HCNT=bufs["hcnt"].buffer_address(),
            HTILE=htile,
            S=cfg.S,
            KSH=cfg.KSH,
            ROWB=cfg.H * 2,
            NCL=cfg.NCL,
            KT=KT,
            RESULT=_accessor_args(res_t),
        )
        if fold:
            # (the fold's end ring sits at the h ring's address on the end cores)
            reader_ct += kernel_args.WSH_READER_FOLD_CT.pack(
                NE=len(fold["ends"][0]),
                ERING=hring.buffer_address(),
                EFLAGS=fold["flags"],
                FCRED=fold["fcred"].buffer_address(),
                FSCR=fold["fscr"].buffer_address(),
                GC=GC,
            )
        kernels += [
            writer,
            ttnn.KernelDescriptor(
                kernel_source=kernel("wsh_reader.cpp"),
                core_ranges=core_set,
                compile_time_args=reader_ct,
                defines=kernel_args.defines(
                    kernel_args.WSH_READER_CT, kernel_args.WSH_READER_RT, kernel_args.WSH_READER_FOLD_CT
                )
                + ([("WSH_FOLD", "1")] if fold else []),
                runtime_args=rd_rt,
                config=_dm_config(1, 1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=kernel("wsh_compute.cpp"),
                core_ranges=core_set,
                compile_time_args=kernel_args.WSH_COMPUTE_CT.pack(KT=KT, NPAIR=NPAIR, BK=BK, KTD=KTD, DC=DC),
                named_compile_time_args=activation_named_args(),
                defines=kernel_args.defines(kernel_args.WSH_COMPUTE_CT, kernel_args.WSH_COMPUTE_RT) + cdefs,
                runtime_args=cp_rt,
                config=ccfg,
            ),
        ]
    return kernels


def shared_parts(mesh, cfg: SharedConfig, x_t, w13_t, w2_t, res_t, fold=None):
    """The shared expert's kernels, CBs, semaphores, io tensors, stamps, active cores and clusters (a dict). fold (ws_fold):
    the cluster cores send their rows into the end cores' L1 rings instead of res_t (wsh_reader.cpp WSH_FOLD): a dict of
    ends (per cluster its end cores, logical), flags (end cores' L1 addresses), fcred, fscr (L1 tensors on the
    active cores)."""
    assert cfg.PAIRS % cfg.GC == 0 and cfg.KT % cfg.BK == 0
    # (the x ring must stay within the h ring's no-credit bound, see wsh_reader.cpp QH)
    assert cfg.NS in (2, 3) and 0 < cfg.NX < (cfg.NS - 1) * cfg.NB
    KT, HT, GC, NPAIR = cfg.KT, cfg.HT, cfg.GC, cfg.NPAIR
    GW = 2 * NPAIR
    cl = clusters(mesh, cfg)
    every = [c for rect, _, _ in cl for c in rect]
    active = [c for _, act, _ in cl for c in act]
    feeders = [f for _, _, fs in cl for f in fs]
    bufs = _shared_buffers(mesh, cfg, every, active, feeders, fold)
    dcmax = -(-HT // GC)
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=cfg.fidelity, fp32_dest_acc_en=True)
    cdefs = [("WC_GLU", str(cfg.glu))] + ([("WX_X_FMT_DIFFERS", "1")] if cfg.x_dt != cfg.h_dt else [])
    geo = _cluster_geometry(mesh, cfg, cl)
    # (the start barrier: the cluster cores and the hubs count in at the master - the first hub; the fold's end core 0)
    master = fold["master"] if fold else _xy(mesh, feeders[0])
    members = [_xy(mesh, c) for c in active + feeders]
    # the x feeders: gather (BRISC, NOC0), tilize (compute), multicasts (NCRISC, NOC1; the hub also the h rows)
    feeder_rt = _feeder_runtime_args(cl, geo, feeders, fold, x_t, bufs["hst"], master, members)
    feeder_set = crs(feeders)
    kernels = _feeder_kernels(cfg, x_t, bufs, feeder_rt, feeder_set)
    # the cluster cores, one kernel set per down width
    kernels += _cluster_kernels(mesh, cfg, cl, geo, fold, w13_t, w2_t, res_t, bufs, master, ccfg, cdefs)
    active_set = crs(active)
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(0, bufs["xring"]),
        cb(1, cfg.w_dt, KT * GW, active_set),
        ttnn.cb_descriptor_from_sharded_tensor(2, bufs["hring"]),
        cb(3, cfg.w_dt, cfg.KTD * dcmax, active_set),
        cb(7, ttnn.bfloat16, cfg.XRM * KT, feeder_set),  # (row tiles of 32 token rows)
        cb(8, cfg.x_dt, cfg.XST * KT, feeder_set),
        cb(16, cfg.h_dt, 2 * NPAIR, active_set),
        ttnn.cb_descriptor_from_sharded_tensor(17, bufs["ysh"]),
    ]
    # (2, 3: the start barrier; the fold puts them on its end cores too)
    sems = [
        ttnn.SemaphoreDescriptor(id=s, core_ranges=crs(active + feeders), initial_value=0)
        for s in (range(2) if fold else range(4))
    ]
    io = [x_t, w13_t, w2_t] + [bufs[k] for k in ("xring", "hring", "xflags", "xprog", "hflags", "hcnt", "ysh")]
    io += [bufs["st"], bufs["hst"]]
    io += [fold["fcred"], fold["fscr"]] if fold else []
    return dict(
        kernels=kernels,
        cbs=cbs,
        sems=sems,
        io=io + [res_t],
        stamps=(bufs["st"], bufs["hst"]),
        hring=bufs["hring"],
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


def _fold_runtime_args(mesh, cfg, cl, ends, ecores, active, feeders, rows_t, w_t, y_t, fence_t, est):
    """The end cores' reader / writer / compute runtime args."""
    NE, R, T = len(ends[0]), cfg.R, cfg.T
    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    # (the start barrier: every writer and end core counts in at the master, end core 0 of cluster 0)
    master = _xy(mesh, ends[0][0])
    members = [_xy(mesh, a) for a in active + feeders] + [_xy(mesh, c) for c in ecores]
    for c in range(cfg.NCL):
        writers = [_xy(mesh, a) for a in cl[c][1]]  # (cluster c's active cores, which fill its end cores' rings)
        for e, (x, y) in enumerate(ends[c]):
            is_master = (c, e) == (0, 0)
            rd_rt[x][y] = kernel_args.FOLD_READER_RT.pack(
                ROWS=rows_t.buffer_address(),
                W=w_t.buffer_address(),
                C=c,
                E=e,
                STAMPS=est.buffer_address(),
                WRITERS=writers + [master] + ([len(members)] + members if is_master else []),
            )
            wr_rt[x][y] = kernel_args.FOLD_WRITER_RT.pack(
                Y=y_t.buffer_address(), C=c, E=e, STAMPS=est.buffer_address(), FENCE=fence_t.buffer_address()
            )
            cp_rt[x][y] = kernel_args.FOLD_COMPUTE_RT.pack(
                TOKENS=end_tokens(c, e, NE, cfg.NCL, R, T), STAMPS=est.buffer_address()
            )
    return rd_rt, wr_rt, cp_rt


def build_fold(mesh, cfg: SharedConfig, K, x_t, w13_t, w2_t, rows_t, w_t, y_t, fence_t, nbuf=4, pw=6):
    """The fold's mesh program; returns (mesh program, io tensors, stamps (shared, its hubs, end cores)). rows_t: the
    routed rows [T K + spare, H] row-major; w_t: the gate weights [TX, 16] fp32; y_t: [T, H] row-major; fence_t:
    NUM_DRAM_BANKS 64-B pages (the y writes' fence); nbuf: tokens of routed-row reads in flight an end core, pw: their
    pages in flight (QB 400G: unbounded - a token's 12 at once, up to 48 - 9.36 ms, 6 8.76, 4-8 8.76-8.83, 2 9.36)."""
    grid = mesh.compute_with_storage_grid_size()
    ends = [[(x, c) for x in range(grid.x)] for c in range(cfg.NCL)]  # (end row c: cluster c's end cores)
    fidelity = ttnn.MathFidelity.HiFi2
    cl = clusters(mesh, cfg)
    active = [a for _, act, _ in cl for a in act]
    ecores = [c for e in ends for c in e]
    NE, NCL, GC, T, H = len(ends[0]), cfg.NCL, cfg.GC, cfg.T, cfg.H
    R, S, rowb = cfg.R, K + 1, H * 2  # (S: a token's rows, its K routed and the shared)
    # (allocation order sets the L1 addresses: the end cores' flags and the writers' credits / scratch first, then
    # the shared expert's tensors, then the weight scratch and the end cores' stamps)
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
            flags=eflags.buffer_address(),
            fcred=fcred,
            fscr=fscr,
            master=noc(mesh, *ends[0][0])[0] | noc(mesh, *ends[0][0])[1] << 8,
        ),
    )
    w_scr = sharded_l1(mesh, ecores, [1, 16 * nbuf + 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    w_l1 = (w_scr.buffer_address() + 63) // 64 * 64  # (the scratch's first 64 B aligned address: nbuf pages fit)
    est = stamps_tensor(mesh, ecores)
    feeders = sh["feeders"]
    rd_rt, wr_rt, cp_rt = _fold_runtime_args(
        mesh, cfg, cl, ends, ecores, active, feeders, rows_t, w_t, y_t, fence_t, est
    )
    eset = crs(ecores)
    reader_ct = kernel_args.FOLD_READER_CT.pack(
        K=K,
        ROW_BYTES=rowb,
        W_SCRATCH=w_l1,
        NBUF=nbuf,
        W_CB_BYTES=2 * S * 2048,
        NE=NE,
        NCL=NCL,
        R=R,
        T=T,
        END_RING=sh["hring"].buffer_address(),  # (the end ring shares the h ring's L1 address)
        END_FLAGS=eflags.buffer_address(),
        GC=GC,
        WRITER_CREDITS=fcred.buffer_address(),
        ROWS_CB=CB_ROWS,
        W_CB=CB_W,
        ACCESSORS=_accessor_args(rows_t) + _accessor_args(w_t),
    )
    kernels = sh["kernels"] + [
        ttnn.KernelDescriptor(
            kernel_source=kernel("fold_reader.cpp"),
            core_ranges=eset,
            compile_time_args=reader_ct,
            defines=kernel_args.defines(kernel_args.FOLD_READER_CT, kernel_args.FOLD_READER_RT)
            + [("FOLD_PW", str(pw)), ("WS_RVC", "0")],
            runtime_args=rd_rt,
            config=_dm_config(1, 0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("fold_writer.cpp"),
            core_ranges=eset,
            compile_time_args=kernel_args.FOLD_WRITER_CT.pack(
                ROW_BYTES=rowb,
                NE=NE,
                NCL=NCL,
                R=R,
                T=T,
                OUT_CB=CB_OUT,
                ACCESSORS=_accessor_args(y_t) + _accessor_args(fence_t),
            ),
            defines=kernel_args.defines(kernel_args.FOLD_WRITER_CT, kernel_args.FOLD_WRITER_RT),
            runtime_args=wr_rt,
            config=_dm_config(0, 1),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("fold_compute.cpp"),
            core_ranges=eset,
            compile_time_args=kernel_args.FOLD_COMPUTE_CT.pack(S=S),
            defines=kernel_args.defines(kernel_args.FOLD_COMPUTE_CT, kernel_args.FOLD_COMPUTE_RT)
            + [("WE_ROWS_CB", str(CB_ROWS)), ("WE_W_CB", str(CB_W)), ("WE_OUT_CB", str(CB_OUT))],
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
    st, hst = sh["stamps"]
    io = sh["io"][:-1] + [eflags, w_scr, est, w_t, fence_t, rows_t, y_t]
    return _on_whole_mesh(mesh, p), io, (st, hst, est)
