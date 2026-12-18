# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch

import ttnn

from . import kernel_args
from .common import cb, crs, kernel, mclink_defines, noc, noc_rects, sharded_l1, stamps_tensor

EPC = 2  # expert tiles a core (the pair the network sorts in DEST)
BK = 12  # K tiles an x piece
NX, NR, NT2, NT3 = 20, 6, 3, 2
NG = 2  # gather ring slots (an owned row tile's GS run tiles each)
LAG = 2  # row tiles between a row tile's router and its owner's merge


def dm(risc):
    """BRISC on NOC0 (0) or NCRISC on NOC1 (1)."""
    return ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0 if risc == 0 else ttnn.DataMovementProcessor.RISCV_1,
        noc=ttnn.NOC.NOC_0 if risc == 0 else ttnn.NOC.NOC_1,
    )


def mesh_program(mesh, p):
    """The same program on every chip of the mesh."""
    R, Cn = tuple(mesh.shape)
    mpd = ttnn.MeshProgramDescriptor()
    mpd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(R - 1, Cn - 1))] = p
    return mpd


def token_ranges(T, C):
    """T split into C contiguous ranges: [(start, length)]."""
    n = [T // C + (1 if i < T % C else 0) for i in range(C)]
    starts = [sum(n[:i]) for i in range(C)]
    return list(zip(starts, n))


def router_groups(mesh, NET):
    """[group: [GS logical cores, a column segment]], GS."""
    g = mesh.compute_with_storage_grid_size()
    GS = NET // EPC
    assert NET % EPC == 0 and 1 <= GS <= g.y, f"{NET} expert tiles over groups of {EPC} a core in {g.y}-core columns"
    return [[(x, s * GS + c) for c in range(GS)] for x in range(g.x) for s in range(g.y // GS)], GS


def router_inputs(mesh, wr):
    """W_r^T [E, H] bf16 TILE and the expert-id tiles [E, 32] uint16 TILE (element (e, j) = e), replicated."""
    E = wr.shape[1]
    dram = ttnn.DRAM_MEMORY_CONFIG
    wrT = ttnn.from_torch(
        wr.t().contiguous().to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=dram,
    )
    ids = torch.arange(E, dtype=torch.int32).unsqueeze(1).expand(E, 32).contiguous()
    ids_t = ttnn.from_torch(ids, dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=dram)
    return wrT, ids_t


def exchange_shape(mesh, lc):
    """(NC cores, EPO experts a counter, NOWN counters, LMAX the record scratch's page words): the exchange's position
    space is the experts' lists, each padded to 32, concatenated (G <= K T + 31 min(nexp, K T), and each list <= T);
    core w works on the slice [w L, (w + 1) L), L = G / NC rounded up to 32, page w of the record scratch."""
    grp, _ = router_groups(mesh, lc.nexp // 32)
    NC = sum(len(g) for g in grp)
    EPO = -(-lc.nexp // NC)
    NOWN = -(-lc.nexp // EPO)
    KT = lc.K * lc.T
    G = min(KT + 31 * min(lc.nexp, KT), lc.nexp * -(-lc.T // 32) * 32)
    return NC, EPO, NOWN, max(32, -(-G // (32 * NC)) * 32)


def head_outputs(mesh, lc):
    """The head's outputs: token lists / destination lists [nexp, RS], counts [1, nexp] uint32, w [TX, 16] fp32
    (row-major), the fence tensor (NUM_DRAM_BANKS 64-B pages, one a bank), and the exchange's record scratch (a page
    a core: its slice, exchange_shape)."""
    rm, dram = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    e = lambda shape, dt: ttnn.empty(shape, dtype=dt, layout=rm, device=mesh, memory_config=dram)
    NC, _, _, LMAX = exchange_shape(mesh, lc)
    return dict(
        idx_t=e([lc.nexp, lc.RS], ttnn.uint32),
        dest_t=e([lc.nexp, lc.RS], ttnn.uint32),
        counts_t=e([1, lc.nexp], ttnn.uint32),
        w=e([lc.TX, 16], ttnn.float32),
        fence_t=e([16, 16], ttnn.uint32),
        rscr=e([NC, LMAX], ttnn.uint32),
    )


def router_sizes(mesh, lc):
    """The router's sizes shared by the head and the EP-4 router: groups, cores, the exchange's counters, row tiles."""
    K, NE, H = lc.K, lc.nexp, lc.H
    NET, KT = NE // 32, H // 32
    assert KT % BK == 0 and K <= 16
    grp, GS = router_groups(mesh, NET)
    cores = [c for g in grp for c in g]
    NC = len(cores)
    EPO = -(-NE // NC)
    RTX = lc.TX // 32
    rng = token_ranges(RTX, len(grp))
    own_max = max(-(-n // GS) for _, n in rng)  # owned row tiles a core at most
    return SimpleNamespace(
        NET=NET,
        KT=KT,
        grp=grp,
        GS=GS,
        cores=cores,
        NC=NC,
        EPO=EPO,
        NOWN=-(-NE // EPO),
        RTX=RTX,
        rng=rng,
        rcsrc=own_max * 32 * K,  # (a core's records: K a token of its owned row tiles)
    )


def l1_allocators(mesh, cores):
    """(w16, tl): a sharded L1 buffer of at least `words` uint32 words (rows of 16) / of `tiles` tiles a core."""
    w16 = lambda words: sharded_l1(mesh, cores, [-(-words // 16), 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    tl = lambda tiles, dt: sharded_l1(mesh, cores, [tiles * 32, 32], dt, ttnn.TILE_LAYOUT)
    return w16, tl


def group_cores(mesh, grp, rng):
    """Per core, in group order: (me, R0, n, c, (x, y), rect, mxy, h): its chip-wide index, its group's first row
    tile and row tiles, its index in the group, the group's NOC1 multicast rectangle (start x, y, end x, y), its
    cores' NoC x | y << 8 and the hub's group index."""
    xy = lambda c: noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8
    me = 0
    for g, (R0, n) in zip(grp, rng):
        rs = noc_rects(mesh, g)
        assert len(rs) == 1
        x0, y0, x1, y1 = rs[0][:4]
        rect = [x1, y1, x0, y0]  # (NOC1: the multicast starts at the far corner)
        mxy = [xy(c) for c in g]
        h = max(range(len(g)), key=lambda m: noc(mesh, *g[m])[::-1])  # (the hub: the NOC1 start end)
        assert noc(mesh, *g[h]) == (x1, y1)
        for c, core in enumerate(g):
            yield me, R0, n, c, core, rect, mxy, h
            me += 1


def chip_core_xy(mesh, cores):
    """Every core's NoC x | y << 8, in core order."""
    return [noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8 for c in cores]


def router_compute_config():
    """HiFi4 with an fp32 DEST; CBs 5 and 10 unpack straight to DEST as fp32 (the fp32 keys keep every bit)."""
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )
    utd = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode([ttnn.UnpackToDestMode.Default] * 64)
    utd[5] = utd[10] = ttnn.UnpackToDestMode.UnpackToDestFp32
    ccfg.unpack_to_dest_mode = utd
    return ccfg


def accessor_args(*tensors):
    """The TensorAccessorArgs compile-time words of each tensor, concatenated."""
    return [a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def id_mask(NE):
    """The key's expert id bits: enough for NE experts."""
    return 0xFF if NE <= 256 else 0x1FF if NE <= 512 else 0x3FF


def router_cbs(cset, l1, tilized_pieces):
    """The router's circular buffers (the CB indices the kernels use): 0 W_r^T, 1 x ring, 2 tilized x pieces,
    3 x's row-major pieces, 4 run tile, 5 gather ring, 6 id tiles, 7 keys, 8 gate weights / exp."""
    return [
        ttnn.cb_descriptor_from_sharded_tensor(0, l1.wl1),
        ttnn.cb_descriptor_from_sharded_tensor(1, l1.ring),
        cb(2, ttnn.bfloat16, tilized_pieces * BK, cset),
        ttnn.cb_descriptor_from_sharded_tensor(3, l1.xst),
        cb(4, ttnn.float32, 2, cset),
        ttnn.cb_descriptor_from_sharded_tensor(5, l1.gring),
        ttnn.cb_descriptor_from_sharded_tensor(6, l1.idl1),
        cb(7, ttnn.float32, 1, cset),
        cb(8, ttnn.float32, 1, cset),
    ]


def _head_l1(mesh, lc, sz, outs):
    """The head's L1 buffers, allocated in this order (it sets their addresses), and the exchange's region."""
    NE = lc.nexp
    w16, tl = l1_allocators(mesh, sz.cores)
    l1 = SimpleNamespace(
        wl1=tl(EPC * sz.KT, ttnn.bfloat16),  # W_r^T slice (CB 0); after the barrier the exchange's buffers
        ring=tl(NX * BK, ttnn.bfloat16),  # x ring (CB 1)
        relay=tl(NR * BK, ttnn.bfloat16),  # the hub's relay ring
        xst=tl(NT3 * BK, ttnn.bfloat16),  # x's row-major pieces (CB 3; DRAM reads: 64 B aligned)
        gring=tl(NG * sz.GS, ttnn.float32),  # gather ring (CB 5)
        idl1=tl(EPC, ttnn.uint16),  # id tiles (CB 6)
    )
    l1.bufs = dict(
        wst=w16(32 * 16),
        rec=w16(sz.rcsrc),
        hist=w16(sz.NOWN * sz.EPOP),
        starts=w16(NE),
        cnt_in=w16(sz.NC * sz.EPOP),
        off_in=w16(sz.NOWN * sz.EPOP),
        cnt_all=w16(NE),
        bases=w16(NE),
        go_out=w16(4 * sz.NC),
        go_in=w16(4),
        wtab=w16(2 * (NE + 16)),
        xflags=w16(4 * NX),
        xprog=w16(4 * sz.GS),
        gcred=w16(4 * sz.GS),
        garr=w16(4),
        rflags=w16(4 * NR),
        rgrant=w16(4),
        bscr=w16(4),
    )
    # The exchange runs after the chip barrier, when W_r^T's L1 is free: its staging, then its two slice buffers.
    l1.region = (l1.wl1.buffer_address() + 127) // 128 * 128
    assert l1.region + max(sz.rcsrc + 16 * NE + 16, 2 * sz.LMAX) * 4 <= l1.wl1.buffer_address() + EPC * sz.KT * 2048
    assert sz.rcsrc + 16 * NE < 0xFFFF  # (the staging cursors are uint16, 0xFFFF the absent mark)
    assert tuple(outs["rscr"].shape) == (sz.NC, sz.LMAX)
    return l1


def _head_runtime_args(mesh, lc, sz, x_rm, wrT, ids_t, outs, st, logd):
    """Per core runtime args of the reader, compute and route kernels."""
    all_xy = chip_core_xy(mesh, sz.cores)
    rd_rt, cp_rt, rt_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for me, R0, n, c, (x, y), rect, mxy, h in group_cores(mesh, sz.grp, sz.rng):
        rd_rt[x][y] = kernel_args.HEAD_READER_RT.pack(
            X=x_rm.buffer_address(),
            WRT=wrT.buffer_address(),
            IDS=ids_t.buffer_address(),
            FIRST_ROW_TILE=R0,
            ROW_TILES=n,
            C=c,
            STAMPS=st.buffer_address(),
            HUB=mxy[h],
        )
        cp_rt[x][y] = kernel_args.HEAD_COMPUTE_RT.pack(ROW_TILES=n, C=c, STAMPS=st.buffer_address())
        rt_rt[x][y] = kernel_args.HEAD_ROUTE_RT.pack(
            ME=me,
            FIRST_ROW_TILE=R0,
            ROW_TILES=n,
            C=c,
            T=lc.T,
            W=outs["w"].buffer_address(),
            TOKEN_LISTS=outs["idx_t"].buffer_address(),
            ROW_LISTS=outs["dest_t"].buffer_address(),
            COUNTS=outs["counts_t"].buffer_address(),
            FENCE=outs["fence_t"].buffer_address(),
            STAMPS=st.buffer_address(),
            LOGITS=logd.buffer_address(),
            MCAST_START_X=rect[0],
            MCAST_START_Y=rect[1],
            MCAST_END_X=rect[2],
            MCAST_END_Y=rect[3],
            HUB=h,
            # then HEAD_ROUTE_RT_TAIL's words: the record scratch and its page bytes
            XY=mxy + all_xy + [outs["rscr"].buffer_address(), outs["rscr"].shape[1] * 4],
        )
    return rd_rt, cp_rt, rt_rt


def _head_exchange_ct(lc, sz, l1, outs):
    """head_exchange.hpp's compile-time args (first in the route kernel's list)."""
    bufs = l1.bufs
    return kernel_args.HEAD_EXCHANGE_CT.pack(
        K=lc.K,
        NE=lc.nexp,
        S=lc.S,
        EPO=sz.EPO,
        NOWN=sz.NOWN,
        NC=sz.NC,
        EPOP=sz.EPOP,
        RS=lc.RS,
        W_STAGING=bufs["wst"].buffer_address(),
        RECORDS=bufs["rec"].buffer_address(),
        HIST=bufs["hist"].buffer_address(),
        STARTS=bufs["starts"].buffer_address(),
        COUNTS_IN=bufs["cnt_in"].buffer_address(),
        OFFSETS_IN=bufs["off_in"].buffer_address(),
        REGION=l1.region,
        LMAX=sz.LMAX,
        ALL_COUNTS=bufs["cnt_all"].buffer_address(),
        BASES=bufs["bases"].buffer_address(),
        GO_OUT=bufs["go_out"].buffer_address(),
        GO_IN=bufs["go_in"].buffer_address(),
        WTAB=bufs["wtab"].buffer_address(),
        ACCESSORS=accessor_args(*(outs[k] for k in ("w", "idx_t", "dest_t", "counts_t", "fence_t", "rscr"))),
    )


def build_head(mesh, lc, x_rm, wrT, ids_t, outs, east=None):
    """The head's mesh program; returns (mesh program, io tensors, stamps). x_rm: [TX, H] bf16 row-major (rows >= T
    zero); outs: head_outputs; east: chip (r, c) -> its stream's east-half lanes (stream.east_lanes),
    each expert's result rows then on its lane's half's DRAM banks."""
    sz = router_sizes(mesh, lc)
    sz.EPOP = -(-sz.EPO // 4) * 4  # (a counter row's words: 16-B L1 writes)
    sz.LMAX = exchange_shape(mesh, lc)[3]
    KT, GS = sz.KT, sz.GS
    cset = crs(sz.cores)
    l1 = _head_l1(mesh, lc, sz, outs)
    bufs = l1.bufs
    st = stamps_tensor(mesh, sz.cores)
    logd = outs["w"]  # (the debug logits' accessor: a placeholder, not written)
    rd_rt, cp_rt, rt_rt = _head_runtime_args(mesh, lc, sz, x_rm, wrT, ids_t, outs, st, logd)
    ccfg = router_compute_config()
    exch_ct = _head_exchange_ct(lc, sz, l1, outs)
    route_layouts = (
        kernel_args.HEAD_EXCHANGE_CT,
        kernel_args.HEAD_ROUTE_CT,
        kernel_args.HEAD_ROUTE_RT,
        kernel_args.HEAD_ROUTE_RT_TAIL,
    )
    # m: the chip's east-half lanes (None: no side placement)
    route_defs = lambda m: mclink_defines() + (
        [] if m is None else [("HEAD_EAST_LANES", str(m)), ("HEAD_G", str(lc.G))]
    )
    kernels = lambda m: [
        ttnn.KernelDescriptor(
            kernel_source=kernel("head_reader.cpp"),
            core_ranges=cset,
            compile_time_args=kernel_args.HEAD_READER_CT.pack(
                KT=KT,
                BK=BK,
                EPC=EPC,
                GS=GS,
                X_ROW_BYTES=lc.H * 2,
                NR=NR,
                RELAY_RING=l1.relay.buffer_address(),
                RELAY_FLAGS=bufs["rflags"].buffer_address(),
                RELAY_GRANT=bufs["rgrant"].buffer_address(),
                FLAG_SRC=bufs["bscr"].buffer_address(),
                ACCESSORS=accessor_args(x_rm, wrT, ids_t),
            ),
            runtime_args=rd_rt,
            defines=kernel_args.defines(kernel_args.HEAD_READER_CT, kernel_args.HEAD_READER_RT),
            config=dm(0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("head_compute.cpp"),
            core_ranges=cset,
            compile_time_args=kernel_args.HEAD_COMPUTE_CT.pack(
                KT=KT, BK=BK, EPC=EPC, GS=GS, K=lc.K, LAG=LAG, NET=sz.NET
            ),
            runtime_args=cp_rt,
            defines=kernel_args.defines(kernel_args.HEAD_COMPUTE_CT, kernel_args.HEAD_COMPUTE_RT),
            config=ccfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("head_route.cpp"),
            core_ranges=cset,
            compile_time_args=exch_ct
            + kernel_args.HEAD_ROUTE_CT.pack(
                BK=BK,
                NX=NX,
                KT=KT,
                GS=GS,
                NG=NG,
                X_RING=l1.ring.buffer_address(),
                X_FLAGS=bufs["xflags"].buffer_address(),
                X_PROGRESS=bufs["xprog"].buffer_address(),
                GATHER_CREDITS=bufs["gcred"].buffer_address(),
                GATHER_ARRIVALS=bufs["garr"].buffer_address(),
                GATHER_RING=l1.gring.buffer_address(),
                ID_MASK=id_mask(lc.nexp),
                RTX=sz.RTX,
                NR=NR,
                RELAY_RING=l1.relay.buffer_address(),
                RELAY_FLAGS=bufs["rflags"].buffer_address(),
                RELAY_GRANT=bufs["rgrant"].buffer_address(),
                LOGITS_ACCESSOR=accessor_args(logd),
            ),
            defines=kernel_args.defines(*route_layouts) + route_defs(m),
            runtime_args=rt_rt,
            config=dm(1),
        ),
    ]
    cbs = router_cbs(cset, l1, NT2)
    sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cset, initial_value=0) for s in range(7)]
    if east is None:
        mpd = mesh_program(mesh, ttnn.ProgramDescriptor(kernels=kernels(None), semaphores=sems, cbs=cbs))
    else:
        mpd = ttnn.MeshProgramDescriptor()
        for (r, c), m in east.items():
            at = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(at, at)] = ttnn.ProgramDescriptor(kernels=kernels(m), semaphores=sems, cbs=cbs)
    io = [x_rm, wrT, ids_t, l1.wl1, l1.ring, l1.relay, l1.xst, l1.gring, l1.idl1, st] + list(bufs.values())
    io += [outs[k] for k in ("w", "idx_t", "dest_t", "counts_t", "fence_t", "rscr")]
    return mpd, io, st
