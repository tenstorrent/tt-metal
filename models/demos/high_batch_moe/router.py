# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
import torch

import ttnn

from .common import cb, crs, dm, kernel, noc, noc_rects, sharded_l1, stamps_tensor, token_ranges
from .head import router_groups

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


def build_router(mesh, lc, x_rm, wrT, ids_t, outs):
    """Compute normalized top-k scores and the sparse dispatch mask for each token."""
    K, NE, S, T, H = lc.K, lc.nexp, lc.S, lc.T, lc.H
    NET, KT = NE // 32, H // 32
    assert KT % BK == 0 and K <= 16
    grp, GS = router_groups(mesh, NET)
    cores = [c for g in grp for c in g]
    NC = len(cores)
    EPO = -(-NE // NC)
    NOWN = -(-NE // EPO)
    RTX = lc.TX // 32
    rng = token_ranges(RTX, len(grp))
    own_max = max(-(-n // GS) for _, n in rng)
    rcsrc = own_max * 32 * K
    cset = crs(cores)
    w16 = lambda words: sharded_l1(mesh, cores, [-(-words // 16), 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    tl = lambda tiles, dt: sharded_l1(mesh, cores, [tiles * 32, 32], dt, ttnn.TILE_LAYOUT)
    wl1 = tl(EPC * KT, ttnn.bfloat16)  # W_r^T slice (CB 0); after the barrier the exchange's record buffers
    ring = tl(NX * BK, ttnn.bfloat16)  # x ring (CB 1)
    relay = tl(NR * BK, ttnn.bfloat16)  # the hub's relay ring
    xst = tl(2 * BK, ttnn.bfloat16)  # x's row-major pieces (CB 3; DRAM reads: 64 B aligned)
    gring = tl(NG * GS, ttnn.float32)  # gather ring (CB 5)
    idl1 = tl(EPC, ttnn.uint16)  # id tiles (CB 6)
    bufs = dict(
        wst=w16(32 * 32 + 32 * ep4_rw(mesh)),
        rec=w16(rcsrc),
        srt=w16(rcsrc + 4 * NOWN),
        cnt_in=w16(NC),
        off_in=w16(NOWN),
        cnt_all=w16(NE),
        aux=w16(3 * 256),
        xflags=w16(4 * NX),
        xprog=w16(4 * GS),
        gcred=w16(4 * GS),
        garr=w16(4),
        rflags=w16(4 * NR),
        rgrant=w16(4),
        bscr=w16(4),
    )
    recbuf = wl1.buffer_address()
    la = recbuf + CAP * 4
    lb = la + (CAP + 32 * EPO) * 4
    assert lb + (CAP + 32 * EPO) * 4 <= recbuf + EPC * KT * 2048
    st = stamps_tensor(mesh, cores)
    logd = outs["w"]  # (an accessor's placeholder when not written)
    xy = lambda c: noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8
    all_xy = [xy(c) for c in cores]
    rd_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    rt_py = {}
    me = 0
    for g, (R0, n) in zip(grp, rng):
        rs = noc_rects(mesh, g)
        assert len(rs) == 1
        x0, y0, x1, y1 = rs[0][:4]
        rect = [x1, y1, x0, y0]  # (NOC1: the multicast starts at the far corner)
        mxy = [xy(c) for c in g]
        h = max(range(len(g)), key=lambda m: noc(mesh, *g[m])[::-1])  # (the hub: the NOC1 start end)
        assert noc(mesh, *g[h]) == (x1, y1)
        for c, (x, y) in enumerate(g):
            rd_rt[x][y] = [x_rm.buffer_address(), wrT.buffer_address(), ids_t.buffer_address(), R0, n, c] + [
                st.buffer_address(),
                mxy[h],
            ]
            cp_rt[x][y] = [n, c, st.buffer_address()]
            rt_py[(x, y)] = (
                [me, R0, n, c, T]
                + [outs[k].buffer_address() for k in ("w", "idx_t", "dest_t", "counts_t", "fence_t")]
                + [st.buffer_address(), logd.buffer_address()]
                + rect
                + [h]
                + mxy
                + all_xy
            )
            me += 1
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    utd = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode([ttnn.UnpackToDestMode.Default] * 64)
    utd[5] = utd[10] = ttnn.UnpackToDestMode.UnpackToDestFp32
    ccfg.unpack_to_dest_mode = utd
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    defs = [("WSR_EP4", str(lc.EPC)), ("WSR_EP4_SP", str(outs["route_sp"])), ("WSR_EP4_RW", str(ep4_rw(mesh)))]
    if lc.C == 8:
        defs.append(("WSR_EP_STRIDE", "4"))
    exch_ct = (
        [K, NE, S, EPO, NOWN, NC, CAP, lc.RS]
        + [bufs[k].buffer_address() for k in ("wst", "rec", "srt", "cnt_in", "off_in")]
        + [recbuf, la, lb, bufs["cnt_all"].buffer_address(), bufs["aux"].buffer_address()]
        + ta(outs["w"])
        + ta(outs["idx_t"])
        + ta(outs["dest_t"])
        + ta(outs["counts_t"])
        + ta(outs["fence_t"])
    )
    idm = 0xFF if NE <= 256 else 0x1FF if NE <= 512 else 0x3FF

    def route_kd(rt):
        return ttnn.KernelDescriptor(
            kernel_source=kernel("wsr2_route.cpp"),
            core_ranges=cset,
            compile_time_args=exch_ct
            + [BK, NX, KT, GS, NG, ring.buffer_address(), bufs["xflags"].buffer_address()]
            + [bufs[k].buffer_address() for k in ("xprog", "gcred", "garr")]
            + [gring.buffer_address(), idm, RTX, NR, relay.buffer_address()]
            + [bufs[k].buffer_address() for k in ("rflags", "rgrant")]
            + ta(logd)
            + (ta(outs["route_pieces"][0])),
            defines=defs,
            runtime_args=rt,
            config=dm(1),
        )

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=kernel("wsr2_reader.cpp"),
            core_ranges=cset,
            compile_time_args=[KT, BK, EPC, GS, H * 2, NR, relay.buffer_address()]
            + [bufs[k].buffer_address() for k in ("rflags", "rgrant", "bscr")]
            + ta(x_rm)
            + ta(wrT)
            + ta(ids_t),
            runtime_args=rd_rt,
            config=dm(0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("wsr2_compute.cpp"),
            core_ranges=cset,
            compile_time_args=[KT, BK, EPC, GS, K, LAG, NET],
            defines=defs,
            runtime_args=cp_rt,
            config=ccfg,
        ),
    ]
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(0, wl1),
        ttnn.cb_descriptor_from_sharded_tensor(1, ring),
        cb(2, ttnn.bfloat16, 3 * BK, cset),
        ttnn.cb_descriptor_from_sharded_tensor(3, xst),
        cb(4, ttnn.float32, 2, cset),
        ttnn.cb_descriptor_from_sharded_tensor(5, gring),
        ttnn.cb_descriptor_from_sharded_tensor(6, idl1),
        cb(7, ttnn.float32, 1, cset),
        cb(8, ttnn.float32, 1, cset),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cset, initial_value=0) for s in range(7)]
    R, Cn = tuple(mesh.shape)
    mpd = ttnn.MeshProgramDescriptor()
    for r in range(R):
        for c in range(Cn):
            rt = ttnn.RuntimeArgs()
            for x, y in cores:
                rt[x][y] = (
                    rt_py[(x, y)]
                    + ([0, r * Cn + c] if lc.C == 32 else [c, r] if lc.C == 8 else [r * Cn, c])
                    + [t.buffer_address() for t in outs["route_pieces"]]
                )
            ks = list(kernels[:2]) + [route_kd(rt)]
            mc = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(mc, mc)] = ttnn.ProgramDescriptor(kernels=ks, semaphores=sems, cbs=cbs)
    io = [x_rm, wrT, ids_t, wl1, ring, relay, xst, gring, idl1, st] + list(bufs.values())
    io += [outs[k] for k in ("w", "idx_t", "dest_t", "counts_t", "fence_t")]
    io += list(outs["route_pieces"])
    return mpd, io, st
