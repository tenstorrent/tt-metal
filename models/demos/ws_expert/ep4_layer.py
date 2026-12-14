# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""EP-4 with weights on Y: the MoE layer's device phases (WORKLOG "EP-4 with weights on Y (LoudBox)", host reference
ep4_ref.py). Mesh R x C, C = 4: a mesh row is an EP group, chip column c holds experts [EPC c, EPC (c + 1)).

- head (A): ws_router in EP-4 mode on the chip's own n tokens - a 128-B topk row a token (uint32: the gate weights'
  fp32 bits in words 0-15, the expert ids in 16 + k, the route word in 28; [TX / 32, 1024], 4-KB pages of 32 tokens) and
  the dispatch route words; then grp, the all-gather of the topk pages along X (cluster_axis 1): [C TX / 32, 1024],
  home c's token t at row c TX + t of the [C TX, 32] view."""

import os
from dataclasses import dataclass

import torch

import ttnn
from models.demos.ws_expert import bench_util
from models.demos.ws_expert.ep4_ref import zipf_bias
from models.demos.ws_expert.ws_layer import LayerCfg
from models.demos.ws_expert.ws_router import build_router, ep4_outputs, router_inputs

C_EP = 4  # chips an EP group (a mesh row)


@dataclass
class EP4Cfg(LayerCfg):
    """LayerCfg with T = n, the tokens a chip owns. The dispatch runs in KP pieces of SP tokens a chip (its manifest
    rings hold a call's every row in L1): token t is in piece t // SP."""

    C: int = C_EP
    SP: int = int(os.environ.get("EP4_SP", "1184"))
    # O rows in the east DRAM column only (ws_lane5 L5Cfg.oeast: the experts' row collectors write them there, the
    # combine reads them there); O holds twice the pages
    oeast: int = 0
    # G 4: the experts' muxes and row collectors placed by the NoC flow model (lane_cfgs)
    muxtop: int = 0
    # O rows in the producing group's side's DRAM column (ws_lane5 L5Cfg.oside, no row collectors); O holds twice the
    # pages, the combine reads each pair's row by its local expert's side (expert_side_masks); 2: three banks a side
    oside: int = 0

    EPC = property(lambda s: s.nexp // s.C)
    KP = property(lambda s: -(-s.TX // s.SP))
    TXP = property(lambda s: s.KP * s.SP)  # (route words a chip: tokens >= T route nowhere)


def xrow(lc: EP4Cfg, N, ch, t):
    """xbuf row of chip ch's token t: piece p = t // SP holds rows [p N SP, (p + 1) N SP), chip ch's at ch SP + t % SP."""
    return (t // lc.SP) * N * lc.SP + ch * lc.SP + t % lc.SP


def x_rows(lc: EP4Cfg, N):
    return lc.KP * N * lc.SP


def make_inputs(mesh, lc: EP4Cfg, routing="uniform", seed=0):
    """Host tensors and the head's device inputs: x [N, TX, H] bf16 per chip (rows >= T zero), the router W_r [H, E]
    bf16; zipf routing: a per-expert logit bias (ep4_ref.zipf_bias) as x column 0 = 1 and W_r row 0 = the bias."""
    N = mesh.get_num_devices()
    g = torch.Generator().manual_seed(seed)
    H, E = lc.H, lc.nexp
    wr = (torch.randn(H, E, generator=g) / H**0.5).to(torch.bfloat16)
    x = torch.zeros(N, lc.TX, H, dtype=torch.bfloat16)
    x[:, : lc.T] = torch.randn(N, lc.T, H, generator=g).to(torch.bfloat16)
    if routing == "zipf":
        x[:, : lc.T, 0] = 1.0
        wr[0, :] = zipf_bias(E, seed).to(torch.bfloat16)
    else:
        assert routing == "uniform", routing
    shard = ttnn.ShardTensorToMesh(mesh, dim=0)
    x_rm = ttnn.from_torch(
        x.reshape(N * lc.TX, H), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=shard
    )
    wrT, ids_t = router_inputs(mesh, wr)
    return dict(x=x, wr=wr), dict(x_rm=x_rm, wrT=wrT, ids_t=ids_t)


def head_outputs(mesh, lc: EP4Cfg):
    """ws_router.ep4_outputs with the route words in KP pieces, each [1, 1, 1, SP] zeroed (tokens >= TX stay 0: no
    route): the head writes them, the dispatch's calls read them (persistent, so a traced layer can replay)."""
    outs = ep4_outputs(mesh, lc)
    from models.demos.ws_expert.ws_router import ep4_rw

    z = lambda: ttnn.zeros(
        [1, 1, 1, lc.SP * ep4_rw(mesh)],
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    outs["route_pieces"] = [z() for _ in range(lc.KP)]
    outs["route_sp"] = lc.SP
    return outs


def head_program(mesh, lc: EP4Cfg, dev, outs):
    """The head's mesh program (EP-4 mode) into outs (ws_router.ep4_outputs): (mesh program, io, stamps)."""
    with bench_util.self_zeroing():
        return build_router(mesh, lc, dev["x_rm"], dev["wrT"], dev["ids_t"], outs, ep4=lc.EPC)


def grp_tensor(mesh, lc: EP4Cfg):
    """The exchange's output: the group's topk rows [C TX / 32, 1024] uint32 (4-KB pages of 32 tokens)."""
    return ttnn.empty(
        [lc.C * lc.TX // 32, 1024],
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def exchange(tk, grp):
    """grp = the all-gather of every chip's topk rows along its mesh row (X)."""
    return ttnn.all_gather(tk, 0, cluster_axis=1, output_tensor=grp)


def unpack_topk(rows, K):
    """[n, 32] uint32 topk rows (torch int32/int64) -> ids [n, K] int64, w [n, K] fp32, route [n] int64."""
    rows = rows.to(torch.int64) & 0xFFFFFFFF
    w = rows[:, :K].to(torch.int32).view(torch.float32)
    return rows[:, 16 : 16 + K], w, rows[:, 28]


# ------------------------------------------------------------------------------------------------- dispatch (B)
mb = ttnn._ttnn.operations.experimental.moe_block  # (the block's model dims, resources, plans and sparse_dispatch_2d)


def dispatch_resources(mesh, lc: EP4Cfg):
    """The MoE block's resources for sparse_dispatch_2d at S = TX slots a chip (the mesh plan, port cores, links)."""
    dims = mb.MoEModelDims(num_experts=lc.nexp, top_k=lc.K, emb_dim=lc.H, routed_expert_hidden_dim=lc.I)
    return mb.MoEBlockResources(mesh, dims, mb.MoEBlockConfig(chunk_tokens=lc.SP * mesh.get_num_devices()))


def xbuf_tensor(mesh, lc: EP4Cfg, x):
    """xbuf [1, 1, KP N SP, H] bf16 row-major: chip ch's own rows (x [N, TX, H], rows >= T zero) at xrow(ch, t), every
    other row zero; the dispatch writes chip home's token t at xrow(home, t) on the chips its route word names. Built a
    piece at a time (piece p: rows [p N SP, (p + 1) N SP), chip ch's own at ch SP) and joined on device, so the host
    holds one piece of every chip at once."""
    N = mesh.get_num_devices()
    SP = lc.SP
    pieces = []
    for p_ in range(lc.KP):
        buf = torch.zeros(N, N * SP, lc.H, dtype=torch.bfloat16)
        for ch in range(N):
            seg = x[ch, p_ * SP : (p_ + 1) * SP]  # (the last piece may run past TX: those rows stay zero)
            buf[ch, ch * SP : ch * SP + seg.shape[0]] = seg
        pieces.append(
            ttnn.from_torch(
                buf.reshape(N, 1, N * SP, lc.H),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            )
        )
        del buf
    out = pieces[0] if len(pieces) == 1 else ttnn.concat(pieces, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if len(pieces) > 1:
        for t_ in pieces:
            ttnn.deallocate(t_)
    return ttnn.reshape(out, [1, 1, x_rows(lc, N), lc.H])


def route_pieces(lc: EP4Cfg, outs):
    """The route words of each dispatch piece (the head's outputs)."""
    return outs["route_pieces"]


def dispatch(lc: EP4Cfg, xbuf, routes, res, N):
    """Each own row to the chips of its mesh row its route word names, piece by piece (sparse_dispatch_2d at row
    offset p N SP; each call a barrier: when it ends on a chip, every row sent to that chip has landed)."""
    for p, rp in enumerate(routes):
        mb.sparse_dispatch_2d(xbuf, rp, res, row_offset=p * N * lc.SP)
    return xbuf


# ------------------------------------------------------------------------------------------------- lists (C)
LISTS_EPO = 2  # local experts an owner core
LISTS_CAP = 24576  # records an owner core takes (its experts' pairs + ready records)
O_SLACK = 1.25  # O rows allocated: O_SLACK x 12 n (the busiest zipf chip measured 1.14 x on the host)


def o_rows(lc: EP4Cfg):
    """O's allocated rows (the last one the lists' pad row)."""
    return -(-int(O_SLACK * lc.K * lc.T) // 32) * 32 + 32


def o_pages(lc: EP4Cfg):
    """O's pages before the fence: o_rows, twice that with oeast / oside, 8 a 3 rows with oside 2."""
    if lc.oside == 2:
        return (o_rows(lc) + 2) // 3 * 8
    return o_rows(lc) * (2 if lc.oeast or lc.oside else 1)


def list_width(lc: EP4Cfg):
    """RS: list page entries (every token of the group fits one expert's list)."""
    return lc.C * lc.TX


def lists_outputs(mesh, lc: EP4Cfg):
    """The lists program's outputs (DRAM, row-major uint32): runs [C TX, 32] (a group token's run record), per local
    expert its token list idx / O rows dest / ready list rdy [EPC, RS], counts [1, EPC] (the lane's counts), rcounts
    [1, EPC + 16] (ready counts; word EPC: the O rows used; EPC + 1 + c: the partials this chip's home pass gets from the
    row's chip c), fence [16, 16]."""
    rm, dram = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    e = lambda shape: ttnn.empty(shape, dtype=ttnn.uint32, layout=rm, device=mesh, memory_config=dram)
    RS = list_width(lc)
    return dict(
        runs=e([lc.C * lc.TX, 32]),
        idx=e([lc.EPC, RS]),
        dest=e([lc.EPC, RS]),
        rdy=e([lc.EPC, RS]),
        counts=e([1, lc.EPC]),
        rcounts=e([1, lc.EPC + 16]),
        fence=e([16, 16]),
    )


def pos_tensor(mesh, pos):
    """[1, EPC] uint32 stream position key of each local expert (the lane's compute order): pos [EPC] (replicated) or
    [N, EPC] (chip ch's row on chip ch)."""
    pos = torch.as_tensor(pos, dtype=torch.int32)
    if pos.dim() == 1:
        return ttnn.from_torch(
            pos.reshape(1, -1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return ttnn.from_torch(
        pos.reshape(-1, pos.shape[-1]),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )


def build_lists(mesh, lc: EP4Cfg, grp, pos_t, outs, cores=None):
    """generic_op mesh program of the receive-side lists (kernels e4_lists_rd.cpp / e4_lists.cpp; one program a
    chip): (mesh program, io, stamps)."""
    from models.demos.ws_expert.bench_util import crs, kpath, stamps_tensor
    from models.demos.ws_expert.ws_end import end_cores, token_ranges
    from models.demos.ws_expert.ws_expert import noc, sharded_l1
    from models.demos.ws_expert.ws_head import dm

    R, Cn = tuple(mesh.shape)
    assert Cn == lc.C
    cores = cores or end_cores(mesh)
    NC, EPC, EPO, CAP = len(cores), lc.EPC, LISTS_EPO, LISTS_CAP
    NOWN = -(-EPC // EPO)
    assert NOWN <= NC
    G = lc.C * lc.TX
    rng = token_ranges(G, NC)
    ntmax = max(n for _, n in rng)
    U = ttnn.uint32
    w16 = lambda words: sharded_l1(mesh, cores, [-(-words // 16), 16], U, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    bufs = dict(
        tok=w16(ntmax * 32),
        srt=w16(2 * (ntmax * (lc.K + 1) + 2 * NOWN)),
        cnt_in=w16(NC),
        off_in=w16(NOWN),
        recbuf=w16(2 * CAP),
        la=w16(CAP + 32 * EPO),
        lb=w16(CAP + 32 * EPO),
        lc=w16(CAP + 32 * EPO),
        cnt_all=w16(2 * EPC + 16),
        aux=w16(3 * 256),
        rstage=w16(32 * 32),
        pos=w16(EPC),
        sb=w16(2 * NC + 48),
    )
    for t in bufs.values():
        assert t.buffer_address() % 64 == 0
    st = stamps_tensor(mesh, cores)
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    b = lambda k: bufs[k].buffer_address()
    ct = [lc.K, EPC, NOWN, NC, CAP, list_width(lc), lc.TX, EPO]
    ct += [b(k) for k in ("tok", "srt", "cnt_in", "off_in", "recbuf", "la", "lb", "lc", "cnt_all", "aux", "rstage")]
    ct += [b("pos"), b("sb"), lc.T, lc.C, lc.SP, R * Cn * lc.SP]
    for k in ("runs", "idx", "dest", "rdy", "counts", "rcounts", "fence"):
        ct += ta(outs[k])
    rd_ct = [b("tok"), b("pos"), EPC] + ta(grp) + ta(pos_t)
    xy = [noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8 for c in cores]
    cset = crs(cores)
    sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cset, initial_value=0) for s in range(5)]
    pad_row = o_rows(lc) - 1
    mpd = ttnn.MeshProgramDescriptor()
    for r in range(R):
        for c in range(Cn):
            ch = r * Cn + c
            rd_rt, rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for me, ((x, y), (a, nt)) in enumerate(zip(cores, rng)):
                rd_rt[x][y] = [a, nt, grp.buffer_address(), pos_t.buffer_address()]
                args = [me, a, nt, r * Cn, c, xrow(lc, R * Cn, ch, lc.T), pad_row]
                args += [outs[k].buffer_address() for k in ("runs", "idx", "dest", "rdy", "counts", "rcounts")]
                rt[x][y] = args + [outs["fence"].buffer_address(), st.buffer_address()] + xy
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=kpath("e4_lists_rd.cpp"),
                    core_ranges=cset,
                    compile_time_args=rd_ct,
                    runtime_args=rd_rt,
                    config=dm(0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=kpath("e4_lists.cpp"),
                    core_ranges=cset,
                    compile_time_args=ct,
                    runtime_args=rt,
                    defines=[("E4L_RELAY", "1")] if relay_rb() else [],
                    config=dm(1),
                ),
            ]
            mc = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(mc, mc)] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=[])
    io = (
        [grp, pos_t, st]
        + list(bufs.values())
        + [outs[k] for k in ("runs", "idx", "dest", "rdy", "counts", "rcounts", "fence")]
    )
    return mpd, io, st


# ------------------------------------------------------------------------------------------------- experts (D + E)
def column_cycles(mesh):
    """The Y rings: one cycle a mesh column, (0, c) .. (R - 1, c)."""
    R, Cn = tuple(mesh.shape)
    return [[(r, c) for r in range(R)] for c in range(Cn)]


def lane_cfgs(mesh, lc: EP4Cfg, G=2, l5kw=None, lkw=None):
    """(GCfg, LCfg, L5Cfg) of the 5 x 5 lane on the Y columns: EPC local experts (lane-local ids), the group's token
    lists (RMAX 32 = C TX entries), row-major O rows through the row collectors. EP4_WSS: wss_cfgs."""
    if wss():
        return wss_cfgs(mesh, lc, G)
    from models.demos.ws_expert.ws_group import GCfg
    from models.demos.ws_expert.ws_lane import LCfg
    from models.demos.ws_expert.ws_lane5 import L5Cfg

    RS = list_width(lc)
    cfg = GCfg(nexp=lc.EPC, G=G, T=RS, MMAX=RS, GC=25, h_dt=ttnn.bfloat8_b, XRM=2, NS=5, dn_lag=3)
    # G 4: one-way lanes, two a (column ring, link), one a direction; their muxes on NOC1 (on NOC0 the partner lane's
    # credits would cross a rectangle on its multicast NoC)
    ow = G == 4
    lkw = dict(CHT=20, slots="d0,d0,any,any" if ow else "d0,d1,d0d1,any", keep=2, sched_c=7, wpoll=1, **(lkw or {}))
    lane = LCfg(cycles=column_cycles(mesh), subcycles=True, oneway=ow, **lkw)
    l5 = L5Cfg(**{**dict(hmc=2, mux_noc=-1 if ow else 0, yrm=1, yc=3, yc_n0=1), **(l5kw or {})})
    if lc.oeast:
        l5.oeast, l5.yc = 1, (l5kw or {}).get("yc", 2)
    if lc.oside:
        l5.oside, l5.yc = lc.oside, 0
    if G == 4 and lc.muxtop:
        # muxes in the top rows of their columns, collectors below them, every row write on NOC1 (the NoC flow model's
        # layout: the muxes' NOC1 path to the ethernet row shares the fewest links with the row writes)
        l5.mux_rows = ((0, 3), (1, 3), (0, 3), (1, 3))
        l5.yc_rows = ((4, 5, 6), (7, 8, 9), (4, 5, 6), (7, 8, 9)) if l5.yc == 3 else ((5, 6), (8, 9), (5, 6), (8, 9))
        l5.yc_rows = tuple(r[: l5.yc] for r in l5.yc_rows)
        l5.yc_n0 = 0
    return cfg, lane, l5


def relay_rb():
    """EP4_RELAY=RB (ring reduce, 0 off): the opposite chip's partial of a token goes 1 hop to a neighbour (relay_of),
    which adds it to its own and sends the sum home (every fabric send is 1 hop: no split, ~3/4 of a chip's 1-hop
    load on each X connection); RB: the source's rows a relay counter increment (a batch the relay's reader waits on).
    The lists' run records and ready counts, the combine and the home pass all follow it."""
    rb = int(os.environ.get("EP4_RELAY", "0"))
    assert 0 <= rb <= 15
    return rb


def relay_of(h, t):
    """The relay chip column of home h's token t (ring reduce): h + 1 for even t, h + 3 for odd t."""
    return (h + 1 + 2 * (t & 1)) % 4


def wss():
    """EP4_WSS=1: the experts on weight_streaming's stream (stream.build_stream: NoC swap, linked multicasts, full K,
    the planned overlap by its WS_* knobs) instead of ws_lane5's lane."""
    return os.environ.get("EP4_WSS") == "1"


WSS_PLACED = {}  # (the last stream build's lane placement, chip -> perm, and its StreamConfig: expert_side_masks)


def wss_cfgs(mesh, lc: EP4Cfg, G=4):
    """(GroupConfig, StreamConfig) of the stream on the Y columns: EPC local experts, one-way lanes on the column rings
    as sub-cycles (two a link), the QuietBox ring's stream defaults (the column ring is a ring too); EP4_SC: JSON of
    StreamConfig fields."""
    import json

    from models.demos.weight_streaming.config import StreamConfig, group_config

    from dataclasses import replace

    from models.demos.weight_streaming.config import bfp8_stream

    assert G == 4 and not lc.oeast, "EP4_WSS: G 4, no EP4_OEAST"
    RS = list_width(lc)
    w8 = os.environ.get("EP4_WDT", "bfp4") == "bfp8"  # (the routed experts' weights; the shared expert's stay bfp4)
    fids = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
    fid = fids[os.environ["EP4_FID"]] if os.environ.get("EP4_FID") else None  # (None: LoFi bfp4, HiFi2 bfp8)
    cfg = group_config(lc.EPC, G, RS, w_dt=ttnn.bfloat8_b if w8 else ttnn.bfloat4_b, fidelity=fid)
    kw = dict(cycles=column_cycles(mesh), subcycles=True, oneway=True, slots="d0,d0,any,any", keep=2, sched_c=7)
    kw |= dict(CHT=20, x_reads=3, own_reads=2, y_ring=3, fk_t4=True, fk_x_ring=3, fk_xst=8, fk_tl=8, nbuf=3)
    sc = StreamConfig(**kw, oside=lc.oside)
    sc = bfp8_stream(sc) if w8 else sc
    return cfg, replace(sc, **json.loads(os.environ.get("EP4_SC", "{}"))), None


def lane_tables(mesh, cfg, lane):
    """ws_lane.make_tables on the Y columns, plus per chip the stream-position key of each local expert (its index in
    its group's compute order x G + g) for the lists' ready records."""
    if wss():
        from models.demos.weight_streaming.schedule import make_tables
    else:
        from models.demos.ws_expert.ws_lane import make_tables

    R, Cn = tuple(mesh.shape)
    T = make_tables((R, Cn), cfg, lane)
    pos = torch.zeros(R * Cn, cfg.nexp, dtype=torch.int64)
    for X in range(R * Cn):
        for g in range(cfg.G):
            for k, le in enumerate(T["meta"][(X, g)]["order"]):
                pos[X, le] = k * cfg.G + g
    return T, pos


def own_slices(cfg, lane, T, lc: EP4Cfg, wg, wu, wd, Cn):
    """Per chip its own experts' slices (ws_lane5.slice_layout5; T["own"][X]: local ids, global EPC c + id)."""
    if wss():
        from models.demos.weight_streaming.weights import slice_layout as slice_layout5
    else:
        from models.demos.ws_expert.ws_lane5 import slice_layout5

    out = []
    for X, own in enumerate(T["own"]):
        ge = [lc.EPC * (X % Cn) + le for le in own]
        out.append(slice_layout5(cfg, lane.CHT, wg[ge].float(), wu[ge].float(), wd[ge].float()).to(torch.bfloat16))
    return out


def o_tensor(mesh, lc: EP4Cfg):
    """O [o_rows + 16, H] bf16 row-major (the last 16 rows the lane's posted-write fence), zero."""
    return ttnn.zeros(
        [o_pages(lc) + 16, lc.H],
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def lane_program(mesh, lc: EP4Cfg, cfg, lane, l5, T, tab_t, xbuf, louts, ws_t, O):
    """The experts' mesh program: ws_lane5.build_lane5 over xbuf's rows and the lists, every down row to its O row."""
    from models.demos.ws_expert.ws_lane5 import build_lane5

    x2 = ttnn.reshape(xbuf, [xbuf.shape[-2], lc.H])
    if wss():
        from models.demos.weight_streaming.stream import build_stream

        from models.demos.weight_streaming.stream import lane_placement

        WSS_PLACED.clear()
        WSS_PLACED.update(lane_placement(mesh, cfg, lane), sc=lane)
        idx, cnt, dst = louts["idx"], louts["counts"], louts["dest"]
        return build_stream(mesh, cfg, lane, x2, idx, cnt, ws_t, O, tab_t, T, dst, o_pages(lc))
    return build_lane5(
        mesh,
        cfg,
        lane,
        l5,
        x2,
        louts["idx"],
        louts["counts"],
        ws_t,
        O,
        tab_t,
        T,
        0,
        dest_t=louts["dest"],
        fence_row=o_pages(lc),
    )


# ------------------------------------------------------------------------------------------------- combine (F, H)
S5 = C_EP + 1  # P slots a token: one a row chip, then the shared expert's
COMB_NBUF = 8  # adder: O rows in flight
COMB_NSL = 1  # adder slots a port
SLOTB = 7744  # a port slot: the row (7680 B), its descriptor, 64 B aligned
COMB_PIPE = 3  # port: packets in flight
COMB_NB = 0  # port: 1 retires each packet by the NoC's sent-write counter (no blocking flush)
# 1: the opposite chip's partials (two hops either way on the 4-ring) half each way (token bit 1), so every X connection
# injects 3/4 of a chip's 1-hop load instead of 1 / 1/2 (the fabric's tie split sends them all one way; one connection
# takes 7.7-KB packets at ~20 GB/s). Off by default: it rewrites this chip's X action in the fabric header's route bytes
# (e4_comb_port.cpp), which the fabric API does not offer for more than one hop.
COMB_SPLIT = 0
# adders' token ranges: 0 in core order, 1 each home's spread over the grid, 2 reversed. In core order the adders of the
# chip's own tokens (local posted writes, no port) are one block of grid rows and the port feeders the rest, a different
# block on every mesh column: the slowest columns' adders set the phase. Spread, every chip's load is the same.
COMB_APERM = 1


def comb_knobs(spec=None):
    """Combine knobs from "k=v,k=v" (EP4_COMB by default): pipe, nb (the port's retire), split, nbuf (an adder's O
    rows in flight), aperm, tbar (no O read before every adder's run table is in), lsel (an adder's rows for a
    direction all on one link, (me >> 2 ^ me) & 1, not the token's parity: each port has about half the adders as
    feeders), nsl (slots a feeder in a port's ring), pull (an adder reads the port's retired count for it instead of
    the port writing credits), rnoc (with EP4_RELAY: 1 the adders' reader on NOC1, the router's NoC for the relayed
    rows, and the writer on NOC0; 0, the default, keeps NOC0 and checks each relayed row's tag instead); diagnostics (e4_comb_port.cpp): syn, synl1, nosend."""
    spec = os.environ.get("EP4_COMB", "") if spec is None else spec
    out = dict(pipe=COMB_PIPE, nb=COMB_NB, split=COMB_SPLIT, nbuf=COMB_NBUF, aperm=COMB_APERM, tbar=0)
    out.update(lsel=0, nsl=COMB_NSL, pull=0, syn=0, synl1=0, nosend=0, rnoc=0)
    for item in filter(None, (s.strip() for s in spec.split(","))):
        k, v = item.split("=")
        assert k in out, k
        out[k] = int(v)
    return out


def p_tensor(mesh, lc: EP4Cfg):
    """P [TX S5 + 16, H] bf16 row-major: row t S5 + c the partial from the row's chip c, t S5 + C the shared expert's;
    16 spare rows (the shared expert's posted-write fence)."""
    return ttnn.empty(
        [lc.TX * S5 + 16, lc.H],
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def gate_core(mesh):
    from models.demos.ws_expert.ws_end import end_cores

    return end_cores(mesh)[0]


def counters_tensor(mesh):
    """The home pass's counters on the gate core: word c (16 B apart) the partials landed from the row's chip c; kept
    across layers (the ports increment it, the home pass's gate clears it)."""
    from models.demos.ws_expert.ws_expert import sharded_l1

    return sharded_l1(mesh, [gate_core(mesh)], [4, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)


def comb_ports(mesh, res):
    """{(r, c): [(dir, link index, (x, y), fabric link, peer)]} the X ports of every chip (resources.port_cores)."""
    R, Cn = tuple(mesh.shape)
    topo = res.topology
    plan = mb.mesh_plan_uniform(R, Cn, topo["wrap_x"], topo["wrap_y"], 2)
    out = {}
    for (r, c, d, li), (x, y, link) in res.port_cores().items():
        if d not in ("X+", "X-"):
            continue
        out.setdefault((r, c), []).append((d, li, (x, y), link, tuple(plan[(r, c)][d]["peer"])))
    return {k: sorted(v) for k, v in out.items()}


def expert_side_masks(mesh, T, G):
    """EP4Cfg.oside: per chip (row-major index) 5 words, bit le set when local expert le's lane sits on an east-half
    rectangle (the east DRAM column's rows), from the last lane build's placement and rectangles (ws_lane5.PLACED,
    RECT_EAST; identity placement without it)."""
    from models.demos.ws_expert.ws_lane5 import PLACED, RECT_EAST

    R, Cn = tuple(mesh.shape)
    out = []
    for X in range(R * Cn):
        if wss():  # (the stream's placement: STREAM_OSIDE's side is the rectangle's chip half)
            pm, sc = WSS_PLACED[(X // Cn, X % Cn)], WSS_PLACED["sc"]
            east = lambda q: sc.origins[q][0] > 6
        else:
            pm = PLACED.get((X // Cn, X % Cn), (tuple(range(G)), None))[0]
            east = lambda q: RECT_EAST[q]
        w = [0] * 5
        swap = os.environ.get("EP4_OSIDE") == "3"  # (OSIDE 3: as 1, each lane on the far half's banks)
        for g in range(G):
            if east(pm[g]) != swap:
                for le in T["meta"][(X, g)]["order"]:
                    w[le >> 5] |= 1 << (le & 31)
        out.append(w)
    return out


LAST_COMBINE = {}  # (the last build_combine's placement: adder cores and ranges, ports, feeders; combviz reads it)


def build_combine(mesh, lc: EP4Cfg, res, louts, O, P, cnt_t, fence, sides=None, knobs=None):
    """generic_op mesh program of the pre-sum and its sends (kernels e4_comb_*.cpp; one program a chip): adders on every
    core but the X ports (each a range of the group's tokens), the ports' fabric sends into the home chips' P; knobs
    (comb_knobs) the ports' settings. Returns (mesh program, io, stamps of the adders, stamps of the ports)."""
    from models.demos.ws_expert.bench_util import cb, crs, kpath, stamps_tensor
    from models.demos.ws_expert.ws_end import end_cores, token_ranges
    from models.demos.ws_expert.ws_expert import noc, sharded_l1
    from models.demos.ws_expert.ws_fab import FAB_DEFS, node
    from models.demos.ws_expert.ws_head import dm

    def dm_noc(risc, noc_id):
        """A data movement RISC (0 BRISC, 1 NCRISC) on a given NoC."""
        return ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0 if risc == 0 else ttnn.DataMovementProcessor.RISCV_1,
            noc=ttnn.NOC.NOC_0 if noc_id == 0 else ttnn.NOC.NOC_1,
        )

    R, Cn = tuple(mesh.shape)
    ports = comb_ports(mesh, res)
    hops = res.first_hops()
    pcores = sorted({p[2] for v in ports.values() for p in v})
    acores = [c for c in end_cores(mesh) if c not in pcores]
    NA = len(acores)
    G = lc.C * lc.TX
    kn = comb_knobs() if knobs is None else knobs
    RB = relay_rb()
    assert not (RB and (kn["split"] or Cn != 4)), "the ring reduce: a 4-ring, no split"
    rng = token_ranges(G, NA)
    if kn["aperm"] == 1:  # (each home's ranges spread over the grid: core i takes range (i % C) NA / C + i // C)
        q = NA // lc.C
        order = [(i % lc.C) * q + i // lc.C for i in range(q * lc.C)] + list(range(q * lc.C, NA))
        rng = [rng[j] for j in order]
    elif kn["aperm"] == 2:
        rng = rng[::-1]
    ntmax = max(n for _, n in rng)
    U, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
    rb = lc.H * 2
    a16 = lambda cores, words: sharded_l1(mesh, cores, [-(-words // 16), 16], U, RM, torch.int32)
    tab = a16(acores, ntmax * 32 + 16)  # (the run table, then the flag word)
    tab_flag = tab.buffer_address() + ntmax * 128
    cred = a16(acores, 4 * 8)
    scr = a16(acores, 4 * 9)
    bar = a16(acores, 16)  # (tbar: word 0 on the first adder the count, word 4 a core's runs, word 8 its poll)
    relay_io = []
    if RB:  # (the relayed rows R [2 TX, H + 32]: page side TX + t, the row then its tag; the adders' counters)
        R_t = ttnn.empty([2 * lc.TX, lc.H + 32], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
        rcnt = a16(acores, 16)
        relay_io = [R_t, rcnt]
    NBUF = kn["nbuf"]
    rows_l1 = sharded_l1(mesh, acores, [NBUF * 4 * 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT)

    def port_index(c):
        """{(home, link): port index} on chip column c: the fabric's first hop toward home (on a ring it splits the tie
        itself), link li."""
        pidx = {}
        for pi, (d, li, _, _, _) in enumerate(ports[(0, c)]):
            for h in range(Cn):
                if h != c and hops[(0, c, 0, h)] == d:
                    pidx[(h, li)] = pi
        return pidx

    def alt_index(c):
        """kn split: {(home, link): port index} of the port the other way round the ring, for the opposite chip."""
        if not kn["split"] or Cn != 4:
            return {}
        pl0, h = ports[(0, c)], (c + 2) % Cn
        other = {"X+": "X-", "X-": "X+"}[hops[(0, c, 0, h)]]
        return {(h, li): pi for pi, (d, li, _, _, _) in enumerate(pl0) if d == other}

    def feeders(c):
        """Per port of chip column c: the adders whose token range sends it rows (the port scans only these)."""
        pidx, alt = port_index(c), alt_index(c)
        out = [[] for _ in ports[(0, c)]]
        for me, (a, nt) in enumerate(rng):
            hit = set()
            for h in range(Cn):  # (the range's tokens of home h, both parities once it has two, both ways if split)
                g0, g1 = max(a, h * lc.TX), min(a + nt, (h + 1) * lc.TX)
                if RB and h == (c + 2) % Cn and g1 > g0:  # (to the relays, 1 hop: relay_of, link as e4_comb_wr.cpp)
                    lk = lambda g: ((me >> 2) ^ me) & 1 if kn["lsel"] else (g >> 1) & 1
                    hit |= {pidx[(relay_of(h, g % lc.TX), lk(g))] for g in range(g0, min(g1, g0 + 4))}
                elif h != c and g1 > g0 and kn["lsel"]:  # (link (me >> 2 ^ me) & 1; split: odd tokens the other way)
                    lk = ((me >> 2) ^ me) & 1
                    way = lambda g: alt[(h, lk)] if g & 1 and (h, lk) in alt else pidx[(h, lk)]
                    hit |= {way(g) for g in range(g0, min(g1, g0 + 2))}
                elif h != c and g1 > g0:
                    hit |= {pidx[(h, g & 1)] for g in range(g0, min(g1, g0 + 2))}
                    hit |= {alt[(h, g & 1)] for g in range(g0, min(g1, g0 + 4)) if (h, g & 1) in alt}
            for pi in sorted(hit):
                out[pi].append(me)
        return out

    feed_c = {c: feeders(c) for c in range(Cn)}
    NFMAX = max(len(f) for fc in feed_c.values() for f in fc)  # (a port's ring: NSL slots a feeder)
    ring = sharded_l1(mesh, pcores, [NFMAX * kn["nsl"] * SLOTB // 4 // 16, 16], U, RM, torch.int32)
    pfl = a16(pcores, 4 * NA)
    pend = a16(pcores, 4 * NA)
    for t in (tab, rows_l1, ring, pfl, pend, scr):
        assert t.buffer_address() % 64 == 0
    hdrs = a16(pcores, (4 * kn["pipe"] + 1) * 64 + 4 * NA)  # (the ports' header rings, 256 B a header; scan state)
    syn_l1 = a16(pcores, rb // 4) if kn["synl1"] else None
    pt_defs = [("E4C_PIPE", str(kn["pipe"])), ("E4C_NB", str(kn["nb"])), ("E4C_HDR", str(hdrs.buffer_address()))]
    pt_defs += [("E4C_TX", str(lc.TX)), ("E4C_SYN", str(kn["syn"])), ("E4C_NOSEND", str(kn["nosend"]))]
    pt_defs.append(("E4C_MESH_Y", str(R)))
    ret_l1 = hdrs.buffer_address() + (4 * kn["pipe"] + 1) * 256 + NA * 4  # (the ports' retired counts an adder)
    pt_defs.append(("E4C_PULL", str(ret_l1 if kn["pull"] else 0)))
    if syn_l1 is not None:
        pt_defs.append(("E4C_SYN_L1", str(syn_l1.buffer_address())))
    ast = stamps_tensor(mesh, acores)
    pst = stamps_tensor(mesh, pcores)
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    xy = lambda c: noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8
    gx = xy(gate_core(mesh))
    aset = crs(acores)
    rd_ct = [NBUF, tab.buffer_address(), tab_flag, rb, NBUF * 2048] + ta(louts["runs"]) + ta(O)
    rel_rd, rel_wr, rel_pt = [], [], []
    if RB:
        rd_ct += ta(R_t)
        rel_rd = [("E4_RELAY", "1"), ("E4_R_ADDR", str(R_t.buffer_address())), ("E4_RCNT", str(rcnt.buffer_address()))]
        rel_rd += [("E4_TX", str(lc.TX)), ("E4_LSEL", str(kn["lsel"]))]
        rel_wr = [("E4C_RELAY", str(RB))]
        rel_pt = [("E4C_RELAY", "1"), ("E4C_R_ADDR", str(R_t.buffer_address())), ("E4C_RCNT", str(rcnt.buffer_address()))]
    rd_bar = []
    if kn["tbar"]:
        rd_bar = [("E4_TBAR", str(bar.buffer_address())), ("E4_TBAR_XY", str(xy(acores[0]))), ("E4_TBAR_N", str(NA))]
    cp_ct = [tab.buffer_address(), tab_flag]
    mpd = ttnn.MeshProgramDescriptor()
    for r in range(R):
        for c in range(Cn):
            pl = ports[(r, c)]
            NP = len(pl)
            assert [p_[:2] for p_ in pl] == [p_[:2] for p_ in ports[(0, c)]]
            assert all(hops[(r, c, r, h)] == hops[(0, c, 0, h)] for h in range(Cn) if h != c)
            pidx, alt = port_index(c), alt_index(c)
            feed = feed_c[c]
            wr_ct = [lc.TX, rb, tab.buffer_address(), tab_flag, NP, kn["nsl"], SLOTB, ring.buffer_address()]
            wr_ct += [pfl.buffer_address(), pend.buffer_address(), cred.buffer_address(), S5, scr.buffer_address()]
            wr_ct += ta(P) + ta(fence)
            rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for me, ((x, y), (a, nt)) in enumerate(zip(acores, rng)):
                rd_rt[x][y] = [louts["runs"].buffer_address(), O.buffer_address(), a, nt, ast.buffer_address()] + (
                    list(sides[r * Cn + c]) if lc.oside else [0] * 5
                ) + [c, me]
                cp_rt[x][y] = [nt, ast.buffer_address()]
                args = [me, a, nt, c, P.buffer_address(), fence.buffer_address(), ast.buffer_address()]
                args += [pidx.get((h, l), 0xFF) for h in range(4) for l in range(2)]
                wr_rt[x][y] = args + [xy(p[2]) for p in pl] + [0] * (8 - NP)
                wr_rt[x][y].extend([alt.get((h, l), 0xFF) for h in range(4) for l in range(2)])
                wr_rt[x][y].extend([feed[pi].index(me) if pi < NP and me in feed[pi] else 0 for pi in range(8)])
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=kpath("e4_comb_rd.cpp"),
                    core_ranges=aset,
                    compile_time_args=rd_ct,
                    defines=([("E4_OEAST", "1")] if lc.oeast else [("E4_OSIDE", str(lc.oside))] if lc.oside else [])
                    + rd_bar
                    + rel_rd,
                    runtime_args=rd_rt,
                    config=dm_noc(0, 1 if RB and kn["rnoc"] else 0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=kpath("e4_comb_cp.cpp"),
                    core_ranges=aset,
                    compile_time_args=cp_ct,
                    runtime_args=cp_rt,
                    config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=kpath("e4_comb_wr.cpp"),
                    core_ranges=aset,
                    compile_time_args=wr_ct,
                    runtime_args=wr_rt,
                    defines=[("E4C_LSEL", str(kn["lsel"])), ("E4C_PULL", str(ret_l1 if kn["pull"] else 0))] + rel_wr,
                    config=dm_noc(1, 0 if RB and kn["rnoc"] else 1),
                ),
            ]
            mycores = [p[2] for p in pl]
            pt_ct = [NA, kn["nsl"], SLOTB, ring.buffer_address(), pfl.buffer_address(), pend.buffer_address(), rb, S5]
            pt_ct += [cnt_t.buffer_address(), cred.buffer_address()] + ta(P) + (ta(R_t) if RB else [])
            pt_rt = ttnn.RuntimeArgs()
            chip_ids = [int(node(mesh, (r, h)).chip_id) if h != c else 0xFF for h in range(4)]
            for pi, (d, li, (x, y), link, peer) in enumerate(pl):
                args = [P.buffer_address(), pi, c, gx, int(node(mesh, (r, c)).mesh_id)] + chip_ids
                pt_rt[x][y] = args + [pst.buffer_address()] + [xy(ac) for ac in acores]
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=kpath("e4_comb_port.cpp"),
                    core_ranges=crs(mycores),
                    compile_time_args=pt_ct,
                    runtime_args=pt_rt,
                    defines=FAB_DEFS + pt_defs + rel_pt,
                    config=dm(1),
                )
            )
            cbs = [
                ttnn.cb_descriptor_from_sharded_tensor(0, rows_l1),
                cb(1, ttnn.bfloat16, NBUF, aset),
                cb(16, ttnn.bfloat16, 2 * 4, aset),
                cb(17, ttnn.bfloat16, 1, aset),
            ]
            sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=aset, initial_value=0)]
            p = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
            for pi, (d, li, (x, y), link, peer) in enumerate(pl):
                p.kernels[3].runtime_args[x][y].extend(
                    ttnn.setup_fabric_connection(
                        mesh_device=mesh,
                        src_fabric_node_id=node(mesh, (r, c)),
                        dst_fabric_node_id=node(mesh, peer),
                        link_idx=link,
                        program_descriptor=p,
                        worker_core=ttnn.CoreCoord(x, y),
                    )
                )
                hm = sum(1 << h for (h, l_), q in pidx.items() if q == pi)
                flip = sum(1 << h for (h, l_), q in alt.items() if q == pi)
                p.kernels[3].runtime_args[x][y].extend(
                    [hm, li, xy((x, y)), len(feed[pi])] + feed[pi] + [0] * (NA - len(feed[pi])) + [flip]
                )
            mc = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(mc, mc)] = p
    io = [louts["runs"], O, P, cnt_t, fence, tab, cred, scr, bar, rows_l1, ring, pfl, pend, hdrs] + relay_io + [ast, pst]
    LAST_COMBINE.clear()
    LAST_COMBINE.update(
        acores=acores, rng=rng, ports=ports, feed=feed_c, knobs=dict(kn),
        pidx={c: port_index(c) for c in range(Cn)}, alt={c: alt_index(c) for c in range(Cn)},
    )
    if syn_l1 is not None:
        io.insert(-2, syn_l1)
    return mpd, io, ast, pst


# ------------------------------------------------------------------------------------------------- home pass (G)
HOME_NBUF = 4


def build_home(mesh, lc: EP4Cfg, P, tk, rcounts, cnt_t, y_t):
    """generic_op mesh program of the home pass (kernels e4_home_rd.cpp, we_compute.cpp with S5 rows, we_writer.cpp;
    one program a chip): the gate on the ports' counters, then y[t] = the present partials + the shared row."""
    from models.demos.ws_expert.bench_util import cb, crs, kpath, stamps_tensor
    from models.demos.ws_expert.ws_end import end_cores, token_ranges
    from models.demos.ws_expert.ws_expert import noc, sharded_l1
    from models.demos.ws_expert.ws_head import dm

    R, Cn = tuple(mesh.shape)
    cores = end_cores(mesh)
    assert cores[0] == gate_core(mesh)
    NC = len(cores)
    rng = token_ranges(lc.T, NC)
    ntmax = max(n for _, n in rng)
    rb = lc.H * 2
    U, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
    rows_l1 = sharded_l1(mesh, cores, [HOME_NBUF * S5 * 4 * 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT)
    out_l1 = sharded_l1(mesh, cores, [2 * 4 * 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT)
    tks = sharded_l1(mesh, cores, [ntmax * 2, 16], U, RM, torch.int32)
    rc_bytes = (lc.EPC + 16) * 4
    rcs = sharded_l1(mesh, cores, [-(-rc_bytes // 64), 16], U, RM, torch.int32)
    for t in (rows_l1, out_l1, tks, rcs):
        assert t.buffer_address() % 64 == 0
    st = stamps_tensor(mesh, cores)
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    xy = [noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8 for c in cores]
    cset = crs(cores)
    rd_ct = [S5, lc.C, rb, lc.EPC, lc.K, HOME_NBUF, tks.buffer_address(), cnt_t.buffer_address()]
    rd_ct += [rcs.buffer_address(), rc_bytes] + ta(P) + ta(tk) + ta(rcounts)
    wr_ct = [rb] + ta(y_t)
    mpd = ttnn.MeshProgramDescriptor()
    for r in range(R):
        for c in range(Cn):
            rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for me, ((x, y), (t0, n)) in enumerate(zip(cores, rng)):
                args = [P.buffer_address(), tk.buffer_address(), rcounts.buffer_address(), t0, n, c, me, NC]
                rd_rt[x][y] = args + [st.buffer_address()] + xy
                cp_rt[x][y] = [n, st.buffer_address()]
                wr_rt[x][y] = [y_t.buffer_address(), t0, n, st.buffer_address()]
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=kpath("e4_home_rd.cpp"),
                    core_ranges=cset,
                    compile_time_args=rd_ct,
                    runtime_args=rd_rt,
                    defines=[("E4H_RELAY", "1")] if relay_rb() else [],
                    config=dm(0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=kpath("we_compute.cpp"),
                    core_ranges=cset,
                    compile_time_args=[S5],
                    runtime_args=cp_rt,
                    config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=kpath("we_writer.cpp"),
                    core_ranges=cset,
                    compile_time_args=wr_ct,
                    runtime_args=wr_rt,
                    config=dm(1),
                ),
            ]
            cbs = [
                ttnn.cb_descriptor_from_sharded_tensor(0, rows_l1),
                cb(1, ttnn.bfloat16, 2 * S5, cset),
                ttnn.cb_descriptor_from_sharded_tensor(16, out_l1),
            ]
            sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=cset, initial_value=0)]
            mc = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(mc, mc)] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    io = [P, tk, rcounts, cnt_t, y_t, rows_l1, out_l1, tks, rcs, st]
    return mpd, io, st


# ------------------------------------------------------------------------------------------------- dispatch beside the shared expert
def port_cores_xy(res):
    """The logical cores of every port sparse_dispatch_2d uses (resources.port_cores, every direction and link)."""
    return sorted({(x, y) for (x, y, _l) in res.port_cores().values()})


def port_subdevices(mesh, res, local_l1=0):
    """A sub-device manager of two: 0 the dispatch's port cores, 1 every other worker core. Loaded, sparse_dispatch_2d
    (sub-device 0) and a program on the other cores (the shared expert, sub-device 1) run at once on one command
    queue: a program waits only for the earlier programs of its own sub-device. Returns (manager, port cores)."""
    g = mesh.compute_with_storage_grid_size()
    pc = port_cores_xy(res)
    pcs = set(pc)
    one = lambda x0, x1, y: ttnn.CoreRange(ttnn.CoreCoord(x0, y), ttnn.CoreCoord(x1, y))
    rest = []
    for y in range(g.y):
        x = 0
        while x < g.x:
            if (x, y) in pcs:
                x += 1
                continue
            x1 = x
            while x1 + 1 < g.x and (x1 + 1, y) not in pcs:
                x1 += 1
            rest.append(one(x, x1, y))
            x = x1 + 1
    ports = ttnn.CoreRangeSet({one(x, x, y) for x, y in pc})
    mgr = mesh.create_sub_device_manager(
        [ttnn.SubDevice([ports]), ttnn.SubDevice([ttnn.CoreRangeSet(set(rest))])], local_l1
    )
    return mgr, pc
