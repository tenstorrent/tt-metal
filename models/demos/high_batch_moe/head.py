# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
import torch

import ttnn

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


def build_head(mesh, lc, x_rm, wrT, ids_t, outs, east=None):
    """The head's mesh program; returns (mesh program, io tensors, stamps). x_rm: [TX, H] bf16 row-major (rows >= T
    zero); outs: head_outputs; east (lc.side_rows): chip (r, c) -> its stream's east-half lanes (stream.east_lanes),
    each expert's result rows then on its lane's half's DRAM banks."""
    K, NE, S, T, H = lc.K, lc.nexp, lc.S, lc.T, lc.H
    NET, KT = NE // 32, H // 32
    assert KT % BK == 0 and K <= 16
    grp, GS = router_groups(mesh, NET)
    cores = [c for g in grp for c in g]
    NC = len(cores)
    EPO = -(-NE // NC)
    NOWN = -(-NE // EPO)
    EPOP = -(-EPO // 4) * 4  # (a counter row's words: 16-B L1 writes)
    LMAX = exchange_shape(mesh, lc)[3]
    RTX = lc.TX // 32
    rng = token_ranges(RTX, len(grp))
    own_max = max(-(-n // GS) for _, n in rng)
    rcsrc = own_max * 32 * K
    cset = crs(cores)
    w16 = lambda words: sharded_l1(mesh, cores, [-(-words // 16), 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    tl = lambda tiles, dt: sharded_l1(mesh, cores, [tiles * 32, 32], dt, ttnn.TILE_LAYOUT)
    wl1 = tl(EPC * KT, ttnn.bfloat16)  # W_r^T slice (CB 0); after the barrier the exchange's buffers
    ring = tl(NX * BK, ttnn.bfloat16)  # x ring (CB 1)
    relay = tl(NR * BK, ttnn.bfloat16)  # the hub's relay ring
    xst = tl(NT3 * BK, ttnn.bfloat16)  # x's row-major pieces (CB 3; DRAM reads: 64 B aligned)
    gring = tl(NG * GS, ttnn.float32)  # gather ring (CB 5)
    idl1 = tl(EPC, ttnn.uint16)  # id tiles (CB 6)
    bufs = dict(
        wst=w16(32 * 16),
        rec=w16(rcsrc),
        hist=w16(NOWN * EPOP),
        starts=w16(NE),
        cnt_in=w16(NC * EPOP),
        off_in=w16(NOWN * EPOP),
        cnt_all=w16(NE),
        bases=w16(NE),
        go_out=w16(4 * NC),
        go_in=w16(4),
        wtab=w16(2 * (NE + 16)),
        xflags=w16(4 * NX),
        xprog=w16(4 * GS),
        gcred=w16(4 * GS),
        garr=w16(4),
        rflags=w16(4 * NR),
        rgrant=w16(4),
        bscr=w16(4),
    )
    region = (wl1.buffer_address() + 127) // 128 * 128  # (the exchange's staging, then its two slice buffers)
    assert region + max(rcsrc + 16 * NE + 16, 2 * LMAX) * 4 <= wl1.buffer_address() + EPC * KT * 2048
    assert rcsrc + 16 * NE < 0xFFFF  # (the staging cursors are uint16, 0xFFFF the absent mark)
    assert tuple(outs["rscr"].shape) == (NC, LMAX)
    st = stamps_tensor(mesh, cores)
    logd = outs["w"]  # (the debug logits' accessor: a placeholder, not written)
    xy = lambda c: noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8
    all_xy = [xy(c) for c in cores]
    rd_rt, cp_rt, rt_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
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
            rt_rt[x][y] = (
                [me, R0, n, c, T]
                + [outs[k].buffer_address() for k in ("w", "idx_t", "dest_t", "counts_t", "fence_t")]
                + [st.buffer_address(), logd.buffer_address()]
                + rect
                + [h]
                + mxy
                + all_xy
                + [outs["rscr"].buffer_address(), outs["rscr"].shape[1] * 4]
            )
            me += 1
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )
    utd = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode([ttnn.UnpackToDestMode.Default] * 64)
    utd[5] = utd[10] = ttnn.UnpackToDestMode.UnpackToDestFp32
    ccfg.unpack_to_dest_mode = utd
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    exch_ct = (
        [K, NE, S, EPO, NOWN, NC, EPOP, lc.RS]
        + [bufs[k].buffer_address() for k in ("wst", "rec", "hist", "starts", "cnt_in", "off_in")]
        + [region, LMAX]
        + [bufs[k].buffer_address() for k in ("cnt_all", "bases", "go_out", "go_in", "wtab")]
        + ta(outs["w"])
        + ta(outs["idx_t"])
        + ta(outs["dest_t"])
        + ta(outs["counts_t"])
        + ta(outs["fence_t"])
        + ta(outs["rscr"])
    )
    idm = 0xFF if NE <= 256 else 0x1FF if NE <= 512 else 0x3FF
    route_defs = lambda m: mclink_defines() + (
        [] if m is None else [("HEAD_EAST_LANES", str(m)), ("HEAD_G", str(lc.G))]
    )
    kernels = lambda m: [
        ttnn.KernelDescriptor(
            kernel_source=kernel("head_reader.cpp"),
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
            kernel_source=kernel("head_compute.cpp"),
            core_ranges=cset,
            compile_time_args=[KT, BK, EPC, GS, K, LAG, NET],
            runtime_args=cp_rt,
            config=ccfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("head_route.cpp"),
            core_ranges=cset,
            compile_time_args=exch_ct
            + [BK, NX, KT, GS, NG, ring.buffer_address(), bufs["xflags"].buffer_address()]
            + [bufs[k].buffer_address() for k in ("xprog", "gcred", "garr")]
            + [gring.buffer_address(), idm, RTX, NR, relay.buffer_address()]
            + [bufs[k].buffer_address() for k in ("rflags", "rgrant")]
            + ta(logd),
            defines=route_defs(m),
            runtime_args=rt_rt,
            config=dm(1),
        ),
    ]
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(0, wl1),
        ttnn.cb_descriptor_from_sharded_tensor(1, ring),
        cb(2, ttnn.bfloat16, NT2 * BK, cset),
        ttnn.cb_descriptor_from_sharded_tensor(3, xst),
        cb(4, ttnn.float32, 2, cset),
        ttnn.cb_descriptor_from_sharded_tensor(5, gring),
        ttnn.cb_descriptor_from_sharded_tensor(6, idl1),
        cb(7, ttnn.float32, 1, cset),
        cb(8, ttnn.float32, 1, cset),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cset, initial_value=0) for s in range(7)]
    if east is None:
        mpd = mesh_program(mesh, ttnn.ProgramDescriptor(kernels=kernels(None), semaphores=sems, cbs=cbs))
    else:
        mpd = ttnn.MeshProgramDescriptor()
        for (r, c), m in east.items():
            at = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(at, at)] = ttnn.ProgramDescriptor(kernels=kernels(m), semaphores=sems, cbs=cbs)
    io = [x_rm, wrT, ids_t, wl1, ring, relay, xst, gring, idl1, st] + list(bufs.values())
    io += [outs[k] for k in ("w", "idx_t", "dest_t", "counts_t", "fence_t", "rscr")]
    return mpd, io, st
