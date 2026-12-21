# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The layer's head as one program, every chip on its own tokens: the router (logits = x W_r), each token's top K and
gate weights, and the per-expert lists the expert stream reads - each expert's tokens, their result rows, the counts.

Kernels: head_reader.cpp (BRISC), head_compute.cpp, head_route.cpp (NCRISC; the exchange in head_exchange.hpp).

- Router groups: column segments of GS = E / (32 EPC) cores (one NOC1 multicast rectangle each); core c of a group
  holds W_r^T's expert tiles [EPC c, EPC (c + 1)) resident. A group takes a contiguous range of row tiles; core c owns
  its group-local row tiles c, c + GS, ..
- x arrives row-major, in pieces of BK K tiles a row tile; piece p of every row tile is group core p % GS's: it reads
  the 32 row pieces (NOC0), tilizes them and writes the tiles into the relay ring of the group's hub (the column's
  NOC1 multicast start end; NOC0 runs toward it: no wrap), posted, the arrival flag after them through the same
  command buffer. The hub alone multicasts the pieces, in stream order, into every group core's x ring (NOC1).
- Every core, every row tile: logits^T for its EPC expert tiles (HiFi4, fp32 DEST), keys (moe_head router_topk_key:
  the expert id in the low mantissa bits) and the bitonic network over the pair, still in DEST -> its best sort_run
  keys, one tile, to the owner's gather ring.
- The owner: the group's GS run tiles through the network -> each token's top K, exp of their logits -> w = e / sum e
  and the records (t, k, e) -> the exchange (head_exchange.hpp: per-expert counts and start positions, each
  record to its list position in a DRAM record scratch, every core a slice of the concatenated lists back into the
  per-expert lists: balanced under any routing), fenced.
DRAM reads on NOC0 (the exchange's scratch on NOC1), DRAM writes posted on NOC1 (fenced), multicasts only inside a
group's rectangle, a chip-wide barrier before the exchange's cross-group traffic."""

import torch
import ttnn

from models.demos.weight_streaming.common import (
    cb,
    crs,
    kernel,
    mclink_defines,
    noc,
    noc_rects,
    sharded_l1,
    stamps_tensor,
)

EPC = 2  # expert tiles a core (the pair the network sorts in DEST)
BK = 12  # K tiles an x piece (build_head: 16 when KT is no multiple of 12)
_E = __import__("os").environ
NX = int(_E.get("WS_HEAD_NX", "20"))  # x ring pieces (scratch override)
HEAD_L1 = 1_200_000  # the head's W_r^T slice, x ring, relay and CB 3 a core (B)
BF16_TILE = 2048
NR = int(_E.get("WS_HEAD_NR", "6"))  # hub relay slots (pieces) (scratch override)
NT2 = int(_E.get("WS_HEAD_CB2", "3"))  # tilized pieces a core (CB 2) (scratch override)
NT3 = int(_E.get("WS_HEAD_CB3", "2"))  # row-major pieces a core (CB 3) (scratch override)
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
    BK = next(b for b in (12, 16, 8, 4) if KT % b == 0)  # (x piece: 12 K tiles; H 2048: 16)
    NB = KT // BK
    assert K <= 16
    if lc.lingbot_groups:
        assert (NE, K, lc.score) == (128, 8, "sigmoid")
    ep_mode = "route_pieces" in outs
    per_core = 2 if lc.lingbot_groups else 1
    group_defs = [("HEAD_LINGBOT", "1")] if lc.lingbot_groups else []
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
    # x ring pieces: NX, fewer when H's W_r^T slice leaves no room (H 3840: 20; H 6144: the W_r slice 768 KB, 10)
    nx = min(NX, (HEAD_L1 - (EPC * KT + (NR + NT3) * BK) * BF16_TILE) // (BK * BF16_TILE))
    assert nx >= 4, f"H {H}: the head's x ring {nx} pieces"
    ring = tl(nx * BK, ttnn.bfloat16)  # x ring (CB 1)
    relay = tl(NR * BK, ttnn.bfloat16)  # the hub's relay ring
    xst = tl(NT3 * BK, ttnn.bfloat16)  # x's row-major pieces (CB 3; DRAM reads: 64 B aligned)
    gring = tl(NG * GS * per_core, ttnn.float32)  # gather ring (CB 5)
    idl1 = tl(EPC, ttnn.uint16)  # id tiles (CB 6)
    bufs = dict(
        wst=w16(32 * (34 if ep_mode else 16)),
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
        xflags=w16(4 * nx),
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
    route_words = {}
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
            rt_rt[x][y] = route_words[x, y] = (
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
        math_fidelity=getattr(ttnn.MathFidelity, __import__("os").environ.get("WS_HEAD_FID", "HiFi4")),  # (scratch)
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
    kernels = lambda m, route_rt=rt_rt: [
        ttnn.KernelDescriptor(
            kernel_source=kernel("head_reader.cpp"),
            core_ranges=cset,
            compile_time_args=[KT, BK, EPC, GS, H * 2, NR, relay.buffer_address()]
            + [bufs[k].buffer_address() for k in ("rflags", "rgrant", "bscr")]
            + ta(x_rm)
            + ta(wrT)
            + ta(ids_t),
            runtime_args=rd_rt,
            defines=[("HEAD_KO_W", "1")] if __import__("os").environ.get("WS_HEAD_KO_W") else [],  # (scratch)
            config=dm(0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("head_compute.cpp"),
            core_ranges=cset,
            compile_time_args=[KT, BK, EPC, GS, K, LAG, NET],
            defines=group_defs
            + ([("HEAD_SIGMOID", "1")] if lc.score == "sigmoid" else [])
            + (
                [("HEAD_WSCALE", hex(torch.tensor([lc.route_scale]).view(torch.int32).item() >> 16))]
                if lc.route_scale != 1.0
                else []
            )
            + [(d, "1") for d in _E.get("WS_HEAD_KO", "").split(",") if d]
            + ([("HEAD_TA", _E["WS_HEAD_TA"])] if _E.get("WS_HEAD_TA") else []),  # (scratch)
            runtime_args=cp_rt,
            config=ccfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("head_route.cpp"),
            core_ranges=cset,
            compile_time_args=exch_ct
            + [BK, nx, KT, GS, NG, ring.buffer_address(), bufs["xflags"].buffer_address()]
            + [bufs[k].buffer_address() for k in ("xprog", "gcred", "garr")]
            + [gring.buffer_address(), idm, RTX, NR, relay.buffer_address()]
            + [bufs[k].buffer_address() for k in ("rflags", "rgrant")]
            + ta(logd),
            defines=route_defs(m)
            + (
                [
                    ("LINGBOT_SP", str(lc.SP)),
                    ("LB_C", str(lc.C)),
                    ("LB_RW", str(1 if mesh.get_num_devices() == 4 else 2)),
                ]
                if ep_mode
                else []
            )
            + group_defs
            + [(d, "1") for d in _E.get("WS_HEAD_KO", "").split(",") if d]
            + ([("HEAD_TAP", _E["WS_HEAD_TAP"])] if _E.get("WS_HEAD_TAP") else []),  # (scratch)
            runtime_args=route_rt,
            config=dm(1),
        ),
    ]
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(0, wl1),
        ttnn.cb_descriptor_from_sharded_tensor(1, ring),
        cb(2, ttnn.bfloat16, NT2 * BK, cset),
        ttnn.cb_descriptor_from_sharded_tensor(3, xst),
        cb(4, ttnn.float32, 2 * per_core, cset),
        ttnn.cb_descriptor_from_sharded_tensor(5, gring),
        ttnn.cb_descriptor_from_sharded_tensor(6, idl1),
        cb(7, ttnn.float32, 1, cset),
        cb(8, ttnn.float32, 1, cset),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cset, initial_value=0) for s in range(7)]
    if ep_mode:
        assert tuple(mesh.shape) in ((1, 4), (8, 4)) and lc.C in (4, 8) and lc.SP % 32 == 0
        mpd = ttnn.MeshProgramDescriptor()
        pieces = [piece.buffer_address() for piece in outs["route_pieces"]]
        for chip in range(mesh.get_num_devices()):
            at = ttnn.MeshCoordinate(*divmod(chip, 4))
            args = ttnn.RuntimeArgs()
            for (x, y), words in route_words.items():
                args[x][y] = words + [chip] + pieces
            mpd[ttnn.MeshCoordinateRange(at, at)] = ttnn.ProgramDescriptor(
                kernels=kernels(None, args), semaphores=sems, cbs=cbs
            )
    elif east is None:
        mpd = mesh_program(mesh, ttnn.ProgramDescriptor(kernels=kernels(None), semaphores=sems, cbs=cbs))
    else:
        mpd = ttnn.MeshProgramDescriptor()
        for (r, c), m in east.items():
            at = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(at, at)] = ttnn.ProgramDescriptor(kernels=kernels(m), semaphores=sems, cbs=cbs)
    io = [x_rm, wrT, ids_t, wl1, ring, relay, xst, gring, idl1, st] + list(bufs.values())
    io += [outs[k] for k in ("w", "idx_t", "dest_t", "counts_t", "fence_t", "rscr")]
    return mpd, io + outs.get("route_pieces", []), st


def head_span_us(st, ci, clk):
    """The head program's stamps on chip ci, us from its earliest start: the weights in, the main loop done (router,
    top-K, records), the exchange's B and C done, the end (latest over the cores); and the cores' wait / work counters
    (max and mean): compute waiting for x blocks, for an owned row tile's runs, tilizing, the router matmuls, the keys
    and the pair's network, the owner's merges; BRISC waiting for x reads, for relay slots; NCRISC x multicasts (issue
    to sent), pieces in the relay waiting for credits / stream order (the hub), runs waiting for the owner's credit,
    the weights and records (QA)."""
    s = ttnn.to_torch(ttnn.get_device_tensors(st)[ci]).to(torch.int64) & 0xFFFFFFFF
    s = s.reshape(-1, 8 * 64)
    s0 = int(s[:, 0].min())
    rel = lambda v: ((v - s0 + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
    out = {k: int(rel(s[:, i]).max()) / clk for k, i in (("weights", 5), ("loop", 2), ("exchange", 3), ("lists", 4))}
    out["end"] = int(rel(s[:, 63]).max()) / clk
    own = ((s[:, 5] - s[:, 0]) & 0xFFFFFFFF).double() / clk  # (weights in, from the core's own start)
    out["w_own_max"], out["w_own_mean"] = float(own.max()), float(own.mean())
    out["start_spread"] = int(rel(s[:, 0]).max()) / clk
    sp = (rel(s[:, 2]) - rel(s[:, 0])).double() / clk  # (the core's loop, from its own start)
    out["loop_own_max"], out["loop_own_mean"] = float(sp.max()), float(sp.mean())
    for k, i in (
        ("x_wait", 10),
        ("gather_wait", 11),
        ("tilize", 12),
        ("matmul", 13),
        ("keys_sort", 14),
        ("owner_merge", 15),
        ("x_read", 6),
        ("relay_grant", 7),
        ("x_mcast", 20),
        ("x_credit", 21),
        ("run_credit", 22),
        ("ncrisc_qa", 23),
        ("tz_wait_rows", 16),
        ("tz_wait_room", 17),
        ("tz_init", 18),
    ):
        v = s[:, i].double() / clk
        out[f"{k}_max"], out[f"{k}_mean"] = float(v.max()), float(v.mean())
    return out


def top_from_lists(lc, idx, dest, counts):
    """The head's routing as [T, K] expert ids, recovered from its destination lists (each (t, k) exactly once;
    None if not)."""
    top = torch.full((lc.T, lc.K), -1, dtype=torch.long)
    for e in range(lc.nexp):
        d = dest[e, : counts[e]]
        t, k = d // lc.S, d % lc.S
        if bool((top[t, k] != -1).any()):
            return None
        top[t, k] = e
    return None if bool((top < 0).any()) else top
