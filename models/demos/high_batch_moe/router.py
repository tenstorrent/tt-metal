# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import ttnn

from . import kernel_args
from .common import crs, dm, kernel, stamps_tensor
from .head import (
    accessor_args,
    chip_core_xy,
    group_cores,
    id_mask,
    l1_allocators,
    router_cbs,
    router_compute_config,
    router_sizes,
)

CAP = 16384
EPC = 2  # expert tiles a core (the pair the network sorts in DEST)
BK = 12  # K tiles an x piece
NX = 20  # x ring pieces
NR = 6  # hub relay slots (pieces)
NG = 2  # gather ring slots (an owned row tile's GS run tiles each)
LAG = 2  # row tiles between a row tile's router and its owner's merge


def ep4_rw(mesh):
    """sparse_dispatch_2d's route words a token: 1 up to 16 chips, 2 beyond."""
    return 1 if mesh.get_num_devices() <= 16 else 2


def ep4_outputs(mesh, lc):
    """The head's outputs in expert-parallel mode: the topk rows [TX, 32] uint32 (words 0-15 the gate weights'
    fp32 bits, 16 + k the expert ids, 28 the route word) as [TX / 32, 1024] (4-KB pages of 32 tokens) and the dispatch
    route words [1, 1, 1, TX] uint32 (tokens >= T 0); the WS outputs it does not write as one-page placeholders."""
    rm, dram = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    e = lambda shape: ttnn.empty(shape, dtype=ttnn.uint32, layout=rm, device=mesh, memory_config=dram)
    small = e([1, 32])
    return dict(w=e([lc.TX // 32, 1024]), idx_t=small, dest_t=small, counts_t=small, fence_t=small)


def _router_l1(mesh, lc, sz):
    """The router's L1 buffers, allocated in this order (it sets their addresses), and the exchange's record buffers
    in W_r^T's L1."""
    w16, tl = l1_allocators(mesh, sz.cores)
    l1 = SimpleNamespace(
        wl1=tl(EPC * sz.KT, ttnn.bfloat16),  # W_r^T slice (CB 0); after the barrier the exchange's record buffers
        ring=tl(NX * BK, ttnn.bfloat16),  # x ring (CB 1)
        relay=tl(NR * BK, ttnn.bfloat16),  # the hub's relay ring
        xst=tl(2 * BK, ttnn.bfloat16),  # x's row-major pieces (CB 3; DRAM reads: 64 B aligned)
        gring=tl(NG * sz.GS, ttnn.float32),  # gather ring (CB 5)
        idl1=tl(EPC, ttnn.uint16),  # id tiles (CB 6)
    )
    l1.bufs = dict(
        wst=w16(32 * 32 + 32 * ep4_rw(mesh)),  # 32 topk rows of 32 words, then the row tile's route words
        rec=w16(sz.rcsrc),
        srt=w16(sz.rcsrc + 4 * sz.NOWN),
        cnt_in=w16(sz.NC),
        off_in=w16(sz.NOWN),
        cnt_all=w16(lc.nexp),
        aux=w16(3 * 256),
        xflags=w16(4 * NX),
        xprog=w16(4 * sz.GS),
        gcred=w16(4 * sz.GS),
        garr=w16(4),
        rflags=w16(4 * NR),
        rgrant=w16(4),
        bscr=w16(4),
    )
    # W_r^T's L1 is free after the end barrier: CAP record words, then two lists of CAP + 32 EPO words.
    l1.recbuf = l1.wl1.buffer_address()
    l1.la = l1.recbuf + CAP * 4
    l1.lb = l1.la + (CAP + 32 * sz.EPO) * 4
    assert l1.lb + (CAP + 32 * sz.EPO) * 4 <= l1.recbuf + EPC * sz.KT * 2048
    return l1


def _router_runtime_args(mesh, lc, sz, x_rm, wrT, ids_t, outs, st, logd):
    """Per core runtime args: the reader's and the compute's, and the route kernel's chip-independent part (its
    tail, WSR2_ROUTE_RT_TAIL, depends on the chip)."""
    all_xy = chip_core_xy(mesh, sz.cores)
    rd_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    route_rt = {}
    for me, R0, n, c, (x, y), rect, mxy, h in group_cores(mesh, sz.grp, sz.rng):
        rd_rt[x][y] = kernel_args.WSR2_READER_RT.pack(
            X=x_rm.buffer_address(),
            WRT=wrT.buffer_address(),
            IDS=ids_t.buffer_address(),
            FIRST_ROW_TILE=R0,
            ROW_TILES=n,
            C=c,
            STAMPS=st.buffer_address(),
            HUB=mxy[h],
        )
        cp_rt[x][y] = kernel_args.WSR2_COMPUTE_RT.pack(ROW_TILES=n, C=c, STAMPS=st.buffer_address())
        route_rt[(x, y)] = kernel_args.WSR2_ROUTE_RT.pack(
            ME=me,
            FIRST_ROW_TILE=R0,
            ROW_TILES=n,
            C=c,
            T=lc.T,
            W=outs["w"].buffer_address(),
            IDX=outs["idx_t"].buffer_address(),
            DEST=outs["dest_t"].buffer_address(),
            COUNTS=outs["counts_t"].buffer_address(),
            FENCE=outs["fence_t"].buffer_address(),
            STAMPS=st.buffer_address(),
            LOGITS=logd.buffer_address(),
            MCAST_START_X=rect[0],
            MCAST_START_Y=rect[1],
            MCAST_END_X=rect[2],
            MCAST_END_Y=rect[3],
            HUB=h,
            XY=mxy + all_xy,
        )
    return rd_rt, cp_rt, route_rt


def _route_tail(lc, r, c, Cn, outs):
    """WSR2_ROUTE_RT_TAIL's words of chip (r, c): RB and MC (wsr2_route.cpp: the route bit base and this chip's
    column in sparse_dispatch_2d's chip order, which depends on the mesh's C), then the route pieces' addresses."""
    rb_mc = [0, r * Cn + c] if lc.C == 32 else [c, r] if lc.C == 8 else [r * Cn, c]
    return rb_mc + [t.buffer_address() for t in outs["route_pieces"]]


def build_router(mesh, lc, x_rm, wrT, ids_t, outs):
    """Compute normalized top-k scores and the sparse dispatch mask for each token."""
    sz = router_sizes(mesh, lc)
    KT, GS = sz.KT, sz.GS
    cset = crs(sz.cores)
    l1 = _router_l1(mesh, lc, sz)
    bufs = l1.bufs
    st = stamps_tensor(mesh, sz.cores)
    logd = outs["w"]  # (an accessor's placeholder when not written)
    rd_rt, cp_rt, route_rt = _router_runtime_args(mesh, lc, sz, x_rm, wrT, ids_t, outs, st, logd)
    ccfg = router_compute_config()
    defs = [("WSR_EP4", str(lc.EPC)), ("WSR_EP4_SP", str(outs["route_sp"])), ("WSR_EP4_RW", str(ep4_rw(mesh)))]
    if lc.C == 8:
        defs.append(("WSR_EP_STRIDE", "4"))
    exch_ct = kernel_args.WSR_EXCHANGE_CT.pack(
        K=lc.K,
        NE=lc.nexp,
        S=lc.S,
        EPO=sz.EPO,
        NOWN=sz.NOWN,
        NC=sz.NC,
        CAP=CAP,
        RS=lc.RS,
        WST=bufs["wst"].buffer_address(),
        REC=bufs["rec"].buffer_address(),
        SRT=bufs["srt"].buffer_address(),
        CNT_IN=bufs["cnt_in"].buffer_address(),
        OFF_IN=bufs["off_in"].buffer_address(),
        RECBUF=l1.recbuf,
        LA=l1.la,
        LB=l1.lb,
        CNT_ALL=bufs["cnt_all"].buffer_address(),
        AUX=bufs["aux"].buffer_address(),
        ACCESSORS=accessor_args(*(outs[k] for k in ("w", "idx_t", "dest_t", "counts_t", "fence_t"))),
    )
    route_layouts = (
        kernel_args.WSR_EXCHANGE_CT,
        kernel_args.WSR2_ROUTE_CT,
        kernel_args.WSR2_ROUTE_RT,
        kernel_args.WSR2_ROUTE_RT_TAIL,
    )

    def route_kd(rt):
        return ttnn.KernelDescriptor(
            kernel_source=kernel("wsr2_route.cpp"),
            core_ranges=cset,
            compile_time_args=exch_ct
            + kernel_args.WSR2_ROUTE_CT.pack(
                BK=BK,
                NX=NX,
                KT=KT,
                GS=GS,
                NG=NG,
                XRING=l1.ring.buffer_address(),
                XFLAGS=bufs["xflags"].buffer_address(),
                XPROG=bufs["xprog"].buffer_address(),
                GCRED=bufs["gcred"].buffer_address(),
                GARR=bufs["garr"].buffer_address(),
                GRING=l1.gring.buffer_address(),
                IDM=id_mask(lc.nexp),
                RTX=sz.RTX,
                NR=NR,
                RELAY=l1.relay.buffer_address(),
                RFLAGS=bufs["rflags"].buffer_address(),
                RGRANT=bufs["rgrant"].buffer_address(),
                ACCESSORS=accessor_args(logd, outs["route_pieces"][0]),
            ),
            defines=kernel_args.defines(*route_layouts) + defs,
            runtime_args=rt,
            config=dm(1),
        )

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=kernel("wsr2_reader.cpp"),
            core_ranges=cset,
            compile_time_args=kernel_args.WSR2_READER_CT.pack(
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
            defines=kernel_args.defines(kernel_args.WSR2_READER_CT, kernel_args.WSR2_READER_RT),
            config=dm(0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("wsr2_compute.cpp"),
            core_ranges=cset,
            compile_time_args=kernel_args.WSR2_COMPUTE_CT.pack(
                KT=KT, BK=BK, EPC=EPC, GS=GS, K=lc.K, LAG=LAG, NET=sz.NET
            ),
            defines=kernel_args.defines(kernel_args.WSR2_COMPUTE_CT, kernel_args.WSR2_COMPUTE_RT) + defs,
            runtime_args=cp_rt,
            config=ccfg,
        ),
    ]
    cbs = router_cbs(cset, l1, 3)
    sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cset, initial_value=0) for s in range(7)]
    R, Cn = tuple(mesh.shape)
    mpd = ttnn.MeshProgramDescriptor()
    # A program a chip: only the route kernel's runtime args differ (the tail).
    for r in range(R):
        for c in range(Cn):
            rt = ttnn.RuntimeArgs()
            for x, y in sz.cores:
                rt[x][y] = route_rt[(x, y)] + _route_tail(lc, r, c, Cn, outs)
            ks = list(kernels[:2]) + [route_kd(rt)]
            mc = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(mc, mc)] = ttnn.ProgramDescriptor(kernels=ks, semaphores=sems, cbs=cbs)
    io = [x_rm, wrT, ids_t, l1.wl1, l1.ring, l1.relay, l1.xst, l1.gring, l1.idl1, st] + list(bufs.values())
    io += [outs[k] for k in ("w", "idx_t", "dest_t", "counts_t", "fence_t")]
    io += list(outs["route_pieces"])
    return mpd, io, st
