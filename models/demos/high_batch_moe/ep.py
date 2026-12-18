# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Sparse dispatch and on-device lists. Logical EP ranks form rows (4), columns (8), or the entire mesh (32)."""
from dataclasses import dataclass
from types import SimpleNamespace

import torch

import ttnn

from . import common, kernel_args
from .common import FABRIC_DEFINES as FAB_DEFS
from .common import cb, crs, dm, end_cores, kernel, noc, node, sharded_l1, stamps_tensor, token_ranges
from .config import LayerConfig, east_half
from .router import build_router, ep4_outputs, ep4_rw
from .schedule import make_tables

mb = ttnn._ttnn.operations.experimental.moe_block


@dataclass
class EPConfig(LayerConfig):
    C: int = 4  # chips that share one copy of the experts (a group)
    SP: int = 1184  # tokens a dispatch piece (call); tuning.py overrides it for some shapes
    EPC = property(lambda s: s.nexp // s.C)  # experts a chip owns
    KP = property(lambda s: -(-s.TX // s.SP))  # dispatch pieces
    TXP = property(lambda s: s.KP * s.SP)  # x rows rounded up to whole pieces

    def physical(self, group, home):
        return (home, group) if self.C == 8 else (group, home)


def e8_defs(lc):
    return [("E8_RELAY", "1")] if lc.C == 8 else []


def xrow(lc: EPConfig, N, ch, t):
    """xbuf row of chip ch's token t: piece p = t // SP holds rows [p N SP, (p + 1) N SP), chip ch's at ch SP + t % SP."""
    return (t // lc.SP) * N * lc.SP + ch * lc.SP + t % lc.SP


def x_rows(lc: EPConfig, N):
    return lc.KP * N * lc.SP


def head_outputs(mesh, lc: EPConfig):
    """ws_router.ep4_outputs with the route words in KP pieces, each [1, 1, 1, SP] zeroed (tokens >= TX stay 0: no
    route): the head writes them, the dispatch's calls read them (persistent, so a traced layer can replay)."""
    outs = ep4_outputs(mesh, lc)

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


def head_program(mesh, lc: EPConfig, dev, outs):
    """The head's mesh program (EP-4 mode) into outs (ws_router.ep4_outputs): (mesh program, io, stamps)."""
    with common.self_zeroing():
        return build_router(mesh, lc, dev["x_rm"], dev["wrT"], dev["ids_t"], outs)


def grp_tensor(mesh, lc: EPConfig):
    """The exchange's output: the group's topk rows [C TX / 32, 1024] uint32 (4-KB pages of 32 tokens)."""
    return ttnn.empty(
        [lc.C * lc.TX // 32, 1024],
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def dispatch_resources(mesh, lc: EPConfig):
    """The MoE block's resources for sparse_dispatch_2d at S = TX slots a chip (the mesh plan, port cores, links)."""
    dims = mb.MoEModelDims(num_experts=lc.nexp, top_k=lc.K, emb_dim=lc.H, routed_expert_hidden_dim=lc.I)
    return mb.MoEBlockResources(mesh, dims, mb.MoEBlockConfig(chunk_tokens=lc.SP * mesh.get_num_devices()))


def dispatch(lc: EPConfig, xbuf, routes, res, N, after=None, submit=None):
    """Each own row to the chips of its mesh row its route word names, piece by piece (sparse_dispatch_2d at row
    offset p N SP; each call a barrier: when it ends on a chip, every row sent to that chip has landed)."""
    for p, rp in enumerate(routes):
        mb.sparse_dispatch_2d(xbuf, rp, res, row_offset=p * N * lc.SP)
        if p + 1 == after:
            submit()
    return xbuf


LISTS_EPO = 2  # local experts an owner core
LISTS_CAP = 28672  # records an owner core takes (its experts' pairs + ready records)


def o_rows(lc: EPConfig):
    """O's allocated rows (the last one the lists' pad row)."""
    return -(-int((2.5 if lc.C == 8 else 1.65) * lc.K * lc.T) // 32) * 32 + 32


def o_pages(lc: EPConfig):
    """Separate banks for each side of the chip."""
    return 2 * o_rows(lc)


def list_width(lc: EPConfig):
    """RS: list page entries (every token of the group fits one expert's list)."""
    return lc.C * lc.TX


def lists_outputs(mesh, lc: EPConfig):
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


LISTS_OUTPUTS = ("runs", "idx", "dest", "rdy", "counts", "rcounts", "fence")


def _arena_plan(lc, ntmax, NOWN, nx, nh):
    """Where the lists' scratch goes inside the shared expert's two rings, dead while the lists run (x: nx bytes, h: nh
    bytes): (compact, reuse_sort, reuse_tokens, {buffer: (ring, byte offset)}). Raises ValueError when it does not fit.

    The BF16 X ring (bits 8) is too small for the records: then ("compact") H holds the records and the sort data and X
    the tokens and lb. Otherwise X holds the records and H the three lists, plus the sort data (and tokens) for big
    groups. Phase B retires tok and srt before phase C writes la and lb, so they may share bytes."""
    CAP, words = LISTS_CAP, LISTS_CAP + 32 * LISTS_EPO
    stride, sort_bytes = words * 4, 4 * 2 * (ntmax * lc.K + 2 * NOWN)
    compact = nx < 8 * CAP
    reuse_sort = compact or ntmax > 512
    reuse_tokens = compact or (reuse_sort and lc.C * lc.TX > 100000)

    def need(ring, have, used):
        if used > have:
            raise ValueError(
                f"EP lists borrow the shared expert's {ring} ring: need {used} B, it has {have} B "
                f"(SharedConfig NX/NS, or LISTS_CAP)"
            )

    if compact:
        need("X", nx, max(128 * ntmax, stride))
        need("H", nh, 8 * CAP + max(sort_bytes, stride))
        at = dict(recbuf=("h", 0), tok=("x", 0), srt=("h", 8 * CAP), la=("h", 8 * CAP), lb=("x", 0), lc=("h", 8 * CAP))
        return compact, reuse_sort, reuse_tokens, at
    need("X", nx, 8 * CAP)
    need("H", nh, 2 * stride)
    at = dict(recbuf=("x", 0), la=("h", 0), lb=("h", stride), lc=("h", 0))
    if reuse_sort:
        need("H", nh, sort_bytes)
        at["srt"] = ("h", 0)
        if reuse_tokens:
            need("H", nh, 128 * ntmax + sort_bytes)
            at["tok"], at["srt"] = ("h", 0), ("h", ntmax * 128)
    return compact, reuse_sort, reuse_tokens, at


def _list_shape(lc, ncores):
    """(owner cores, the largest token range a core takes) of the lists on ncores cores."""
    NOWN = -(-lc.EPC // LISTS_EPO)  # (owner cores: EPO local experts each)
    return NOWN, max(n for _, n in token_ranges(lc.C * lc.TX, ncores))


def check_lists_arena(lc, ncores, nx, nh):
    """Raise ValueError unless the lists on ncores cores fit the shared expert's rings of nx and nh bytes (MoE() checks
    this when it is built, before any buffer exists)."""
    NOWN, ntmax = _list_shape(lc, ncores)
    if NOWN > ncores:
        raise ValueError(f"EP lists need {NOWN} owner cores, have {ncores}")
    _arena_plan(lc, ntmax, NOWN, nx, nh)


def _lists_scratch(mesh, lc, cores, ntmax, NOWN, arena):
    """The lists' L1 scratch: (bufs, borrowed). bufs: the tensors allocated here, in this order (it sets their
    addresses); borrowed: {name: L1 address} taken from arena (x, x bytes, h, h bytes: Shared's two rings) instead."""
    NC, EPC, EPO, CAP = len(cores), lc.EPC, LISTS_EPO, LISTS_CAP
    w16 = lambda words: sharded_l1(mesh, cores, [-(-words // 16), 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    sort_words = 2 * (ntmax * lc.K + 2 * NOWN)
    if arena is None:
        reuse_sort = reuse_tokens = False
    else:
        x, nx, h, nh = arena
        _, reuse_sort, reuse_tokens, at = _arena_plan(lc, ntmax, NOWN, nx, nh)
    bufs = dict(
        **({} if reuse_tokens else dict(tok=w16(ntmax * 32))),
        **({} if reuse_sort else dict(srt=w16(sort_words))),
        cnt_in=w16(NC),
        off_in=w16(NOWN),
        cnt_all=w16(2 * EPC + 16),
        aux=w16(3 * 256),
        rstage=w16(32 * 32),
        pos=w16(EPC),
        sb=w16(2 * NC + 48),
    )
    # On the same sub-device Shared and Lists are ordered. Borrow its two rings
    # only for scratch overwritten before use. The caller holds both tensors.
    words = CAP + 32 * EPO
    borrowed = {}
    if arena is None:
        bufs.update(recbuf=w16(2 * CAP), la=w16(words), lb=w16(words), lc=w16(words))
    else:
        borrowed = {name: (x if ring == "x" else h) + off for name, (ring, off) in at.items()}
        assert all(addr % 64 == 0 for addr in borrowed.values())
    return bufs, borrowed


def _lists_programs(mesh, lc, grp, pos_t, outs, cores, rng, ct, rd_ct, st):
    """The per-chip programs of build_lists (the same kernels; the runtime args name the chip's row and home)."""
    R, Cn = tuple(mesh.shape)
    xy = [noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8 for c in cores]
    cset = crs(cores)
    sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cset, initial_value=0) for s in range(5)]
    pad_row = o_rows(lc) - 1
    mpd = ttnn.MeshProgramDescriptor()
    for r in range(R):
        for c in range(Cn):
            ch = r * Cn + c
            rd_rt, rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for me, ((x, y), (first, ntok)) in enumerate(zip(cores, rng)):
                rd_rt[x][y] = kernel_args.E4_LISTS_RD_RT.pack(
                    FIRST=first, TOKENS=ntok, GRP_ADDR=grp.buffer_address(), POS_ADDR=pos_t.buffer_address()
                )
                # (the group's first chip and this chip's home: a mesh row with C == 4, a mesh column with C == 8)
                base, home = (c, r) if (lc.C == 8) else (r * Cn, c)
                rt[x][y] = kernel_args.E4_LISTS_RT.pack(
                    ME=me,
                    FIRST=first,
                    TOKENS=ntok,
                    RB=base,
                    CS=home,
                    PADT=xrow(lc, R * Cn, ch, lc.T),
                    PADR=pad_row,
                    RUNS=outs["runs"].buffer_address(),
                    IDX=outs["idx"].buffer_address(),
                    DEST=outs["dest"].buffer_address(),
                    RDY=outs["rdy"].buffer_address(),
                    COUNTS=outs["counts"].buffer_address(),
                    RCOUNTS=outs["rcounts"].buffer_address(),
                    FENCE=outs["fence"].buffer_address(),
                    STAMPS=st.buffer_address(),
                    CORES=xy,
                )
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=kernel("e4_lists_rd.cpp"),
                    core_ranges=cset,
                    compile_time_args=rd_ct,
                    runtime_args=rd_rt,
                    defines=kernel_args.defines(kernel_args.E4_LISTS_RD_CT, kernel_args.E4_LISTS_RD_RT),
                    config=dm(0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=kernel("e4_lists.cpp"),
                    core_ranges=cset,
                    compile_time_args=ct,
                    runtime_args=rt,
                    defines=e8_defs(lc)
                    + [("E4L_RELAY", "1")]
                    + kernel_args.defines(kernel_args.E4_LISTS_CT, kernel_args.E4_LISTS_RT),
                    config=dm(1),
                ),
            ]
            mc = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(mc, mc)] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=[])
    return mpd


def build_lists(mesh, lc: EPConfig, grp, pos_t, outs, cores=None, arena=None):
    """generic_op mesh program of the receive-side lists (kernels e4_lists_rd.cpp / e4_lists.cpp; one program a
    chip): (mesh program, io, stamps)."""

    R, Cn = tuple(mesh.shape)
    assert (R, Cn) == (8, 4) if (lc.C == 8) else Cn == lc.C
    cores = cores or end_cores(mesh)
    NC, EPC, EPO, CAP = len(cores), lc.EPC, LISTS_EPO, LISTS_CAP
    NOWN = -(-EPC // EPO)  # (owner cores: EPO local experts each)
    assert NOWN <= NC
    G = lc.C * lc.TX
    rng = token_ranges(G, NC)
    ntmax = max(n for _, n in rng)
    bufs, borrowed = _lists_scratch(mesh, lc, cores, ntmax, NOWN, arena)
    for t in bufs.values():
        assert t.buffer_address() % 64 == 0
    st = stamps_tensor(mesh, cores)
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    b = lambda k: borrowed[k] if k in borrowed else bufs[k].buffer_address()
    ct = kernel_args.E4_LISTS_CT.pack(
        K=lc.K,
        EPC=EPC,
        NOWN=NOWN,
        NC=NC,
        CAP=CAP,
        RS=list_width(lc),
        TX=lc.TX,
        EPO=EPO,
        TOK_BUF=b("tok"),
        SRT=b("srt"),
        CNT_IN=b("cnt_in"),
        OFF_IN=b("off_in"),
        RECBUF=b("recbuf"),
        LA=b("la"),
        LB=b("lb"),
        LC=b("lc"),
        CNT_ALL=b("cnt_all"),
        AUX=b("aux"),
        RSTAGE=b("rstage"),
        POS=b("pos"),
        SB=b("sb"),
        T=lc.T,
        C=lc.C,
        SP=lc.SP,
        NSP=R * Cn * lc.SP,
        ACCESSORS=[v for k in LISTS_OUTPUTS for v in ta(outs[k])],
    )
    rd_ct = kernel_args.E4_LISTS_RD_CT.pack(TOK_BUF=b("tok"), POS=b("pos"), EPC=EPC, ACCESSORS=ta(grp) + ta(pos_t))
    mpd = _lists_programs(mesh, lc, grp, pos_t, outs, cores, rng, ct, rd_ct, st)
    io = [grp, pos_t, st] + list(bufs.values()) + [outs[k] for k in LISTS_OUTPUTS]
    return mpd, io, st


# ------------------------------------------------------------------------------------------------- experts (D + E)
def column_cycles(mesh, lc):
    """Weight cycles follow columns for EP4 and rows for (lc.C == 8)."""
    R, Cn = tuple(mesh.shape)
    if lc.C == 8:
        assert (R, Cn) == (8, 4)
        return [[(r, c) for c in range(Cn)] for r in range(R)]
    return [[(r, c) for r in range(R)] for c in range(Cn)]


def lane_tables(mesh, cfg, lane):
    """ws_lane.make_tables on the Y columns, plus per chip the stream-position key of each local expert (its index in
    its group's compute order x G + g) for the lists' ready records."""
    R, Cn = tuple(mesh.shape)
    T = make_tables((R, Cn), cfg, lane)
    pos = torch.zeros(R * Cn, cfg.nexp, dtype=torch.int64)
    for X in range(R * Cn):
        for g in range(cfg.G):
            for k, le in enumerate(T["meta"][(X, g)]["order"]):
                pos[X, le] = k * cfg.G + g
    return T, pos


def o_tensor(mesh, lc: EPConfig):
    """O [o_rows + 16, H] bf16 row-major (the last 16 rows the lane's posted-write fence), zero."""
    return ttnn.zeros(
        [o_pages(lc) + 16, lc.H],
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


SLOTB = 7744
HOME_NBUF = 4


def e8_parent(c, h, t):
    # Move toward the home on the chosen arm.
    sign = -1 if t & 1 else 1
    d = ((c - h) * sign) % 8
    if d == 0:
        return h
    return (c - sign if d <= 4 else c + sign) % 8


def relay_of(h, t):
    """The relay chip column of home h's token t (ring reduce): h + 1 for even t, h + 3 for odd t."""
    return (h + 1 + 2 * (t & 1)) % 4


def p_tensor(mesh, lc: EPConfig):
    """P [TX (lc.C+1) + 16, H] bf16 row-major: row t (lc.C+1) + c the partial from the row's chip c, t (lc.C+1) + C the shared expert's;
    16 spare rows (the shared expert's posted-write fence)."""
    return ttnn.empty(
        [lc.TX * (lc.C + 1) + 16, lc.H],
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def gate_core(mesh):
    return end_cores(mesh)[0]


def counters_tensor(mesh, lc):
    """The home pass's counters on the gate core: word c (16 B apart) the partials landed from the row's chip c; kept
    across layers (the ports increment it, the home pass's gate clears it)."""

    return sharded_l1(mesh, [gate_core(mesh)], [lc.C, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)


def comb_ports(mesh, res, lc):
    """{(r, c): [(dir, link index, (x, y), fabric link, peer)]} the X ports of every chip (resources.port_cores)."""
    R, Cn = tuple(mesh.shape)
    topo = res.topology
    plan = mb.mesh_plan_uniform(R, Cn, topo["wrap_x"], topo["wrap_y"], 2)
    out = {}
    for (r, c, d, li), (x, y, link) in res.port_cores().items():
        if d not in (("Y+", "Y-") if (lc.C == 8) else ("X+", "X-")):
            continue
        out.setdefault((r, c), []).append((d, li, (x, y), link, tuple(plan[(r, c)][d]["peer"])))
    return {k: sorted(v) for k, v in out.items()}


def expert_side_masks(mesh, T, G, placement, sc):
    """Five bitmasks per chip denote experts writing to east-side DRAM banks."""
    R, Cn = tuple(mesh.shape)
    out = []
    for X in range(R * Cn):
        pm = placement[X // Cn, X % Cn]
        east = lambda q: east_half(sc.origins[q])
        w = [0] * 5
        for g in range(G):
            if east(pm[g]):
                for le in T["meta"][(X, g)]["order"]:
                    w[le >> 5] |= 1 << (le & 31)
        out.append(w)
    return out


def _combine_partition(lc, free_cores, Cn, fan):
    """Split the cores left after the ports into home workers and adders: (groups, home cores, adders, width). The TX
    tokens of each home are cut in groups slices of width tokens; each slice has fan home workers and Cn adders (one
    per home), the largest group count whose last slice still holds a real token."""
    groups = max(g for g in range(1, len(free_cores) // (Cn + fan) + 1) if -(-lc.TX // g) * (g - 1) < lc.T)
    nh = groups * fan
    # One contiguous slice per adder for each home. Fan home workers
    # consume interleaved rows within the same slice.
    hc = [free_cores[i * len(free_cores) // nh] for i in range(nh)]
    adders = [a for a in free_cores if a not in hc][: groups * Cn]
    width = -(-lc.TX // groups)
    return groups, hc, adders, width


def _join_state(mesh, lc, hc, allc, width, fan, batch):
    """The home workers' join (e4_join.hpp): the ready counters on the home workers, then the L1 cache of the first
    JOIN_KEEP tokens' partial rows (3 a token, spread over every core). Returns (JOIN_* defines, the tensors, in
    allocation order)."""
    coord = lambda c: noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8
    ready = sharded_l1(mesh, hc, [-(-width // (fan * 4)), 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    tensors = [ready]
    # Run tables grow with the sequence. Reserve space for the port rings
    # and the home workers before caching three partial rows per token.
    if lc.C == 8:
        budget = 3200 if lc.T <= 2400 else 3400 if lc.T <= 9500 else 1200
    else:
        budget = 3500 if lc.T < 10000 else 3000 if lc.T <= 15000 else 1200
    cache = min(lc.T, budget)
    assert cache >= 0 and lc.H == 3840
    base = 0
    if cache:
        buf = sharded_l1(mesh, allc, [-(-3 * cache // len(allc)), lc.H], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        tensors.append(buf)
        base = buf.buffer_address()

    def coords(cs):
        return "{" + ",".join(str(coord(c)) for c in cs) + "}"

    defines = [
        ("JOIN_WIDTH", str(width)),
        ("JOIN_FAN", str(fan)),
        ("JOIN_BATCH", str(batch)),
        ("JOIN_HOME", coords(hc)),
        ("JOIN_READY", str(ready.buffer_address())),
        ("JOIN_BASE", str(base)),
        ("JOIN_KEEP", str(cache)),
        ("JOIN_CORES", coords(allc)),
    ]
    return defines, tensors


def _home_ranges(lc, nh, fan, width):
    """Home worker i's tokens (first, count): every fan-th token of its slice (i // fan), from offset i % fan."""
    hrng = [
        (a, len(range(a, min(lc.T, (i // fan + 1) * width), fan)))
        for i in range(nh)
        for a in [(i // fan) * width + i % fan]
    ]
    assert sum(n for a, n in hrng) == lc.T
    return hrng


def _port_index(ports, hops, Cn, c, group=0):
    """{(home, link): port index} on chip column c: the fabric's first hop toward home (on a ring it splits the tie
    itself), link li."""
    pidx = {}
    for pi, (d, li, _, _, _) in enumerate(ports[(group, c)]):
        for h in range(Cn):
            if h != c and hops[(group, c, group, h)] == d:
                pidx[(h, li)] = pi
    return pidx


def _feeders(lc, ports, hops, rng, Cn, c, group=0):
    """Per port of chip column c: the adders whose token range sends it rows (the port scans only these)."""
    pidx = _port_index(ports, hops, Cn, c, group)
    out = [[] for _ in ports[(group, c)]]
    for me, (a, nt) in enumerate(rng):
        hit = set()
        for h in range(Cn):  # (the range's tokens of home h, both parities once it has two, both ways if split)
            g0, g1 = max(a, h * lc.TX), min(a + nt, (h + 1) * lc.TX)
            if h == c or g1 <= g0:
                continue
            # (a row's first hop: its home, or with a relay the next chip toward it; its link is bit 1 of g)
            for g in range(g0, min(g1, g0 + 4)):
                if lc.C == 8:
                    dest = e8_parent(c, h, g % lc.TX)
                elif h == (c + 2) % 4:
                    dest = relay_of(h, g % lc.TX)
                else:
                    dest = h
                hit.add(pidx[dest, (g >> 1) & 1])
        for pi in sorted(hit):
            out[pi].append(me)
    return out


def _combine_chip_program(mesh, lc, k, r, c):
    """One chip's combine program: the adders' reader / compute / writer, the port kernel on each port core, the
    home pass's kernels (k.home_desc), then the ports' fabric connections and per-port tail. k: build_combine's
    shared state (a SimpleNamespace)."""
    xy = lambda core: noc(mesh, *core)[0] | noc(mesh, *core)[1] << 8
    Cn = k.Cn
    rc = lc.physical(r, c)
    pl = k.ports[(r, c)]
    NP = len(pl)
    assert [p_[:2] for p_ in pl] == [p_[:2] for p_ in k.ports[(0, c)]]
    pidx = _port_index(k.ports, k.hops, Cn, c, r)
    feed = k.feeds[r, c]
    wr_ct = kernel_args.E4_COMB_WR_CT.pack(
        TX=lc.TX,
        ROW_BYTES=k.rb,
        TAB=k.tab.buffer_address(),
        TAB_FLAG=k.tab_flag,
        NPORT=NP,
        NSL=1,
        SLOTB=SLOTB,
        PORT_RING=k.ring.buffer_address(),
        PORT_FLAGS=k.pfl.buffer_address(),
        PORT_ENDS=k.pend.buffer_address(),
        CREDITS=k.cred.buffer_address(),
        S5=(lc.C + 1),
        SCRATCH=k.scr.buffer_address(),
        ACCESSORS=k.ta(k.P) + k.ta(k.fence),
    )
    rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for me, ((x, y), (a, nt)) in enumerate(zip(k.acores, k.rng)):
        rd_rt[x][y] = kernel_args.E4_COMB_RD_RT.pack(
            RUNS_ADDR=k.louts["runs"].buffer_address(),
            O_ADDR=k.O.buffer_address(),
            A=a,
            NT=nt,
            STAMPS=k.ast.buffer_address(),
            SIDES=list(k.sides[rc[0] * k.physical_cols + rc[1]]),
            CS=c,
            ME=me,
        )
        cp_rt[x][y] = kernel_args.E4_COMB_CP_RT.pack(NT=nt, STAMPS=k.ast.buffer_address())
        wr_args = kernel_args.E4_COMB_WR_RT.pack(
            ME=me,
            A=a,
            NT=nt,
            CS=c,
            P_ADDR=k.P.buffer_address(),
            FENCE_ADDR=k.fence.buffer_address(),
            STAMPS=k.ast.buffer_address(),
            PORTS=[pidx.get((h, l), 0xFF) for h in range(Cn) for l in range(2)],
            PORT_XY=[xy(p[2]) for p in pl] + [0] * (8 - NP),
            ALT_PORTS=[0xFF] * (2 * Cn),  # (no port the other way round the ring)
            # (its slots in each port's ring)
            FEEDERS=[feed[pi].index(me) if pi < NP and me in feed[pi] else 0 for pi in range(8)],
        )
        wr_rt[x][y] = wr_args
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=kernel("e4_comb_rd.cpp"),
            core_ranges=k.aset,
            compile_time_args=k.rd_ct,
            defines=k.rel_rd + kernel_args.defines(kernel_args.E4_COMB_RD_CT, kernel_args.E4_COMB_RD_RT),
            runtime_args=rd_rt,
            config=dm(0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("e4_comb_cp.cpp"),
            core_ranges=k.aset,
            compile_time_args=k.cp_ct,
            runtime_args=cp_rt,
            defines=kernel_args.defines(kernel_args.E4_COMB_CP_CT, kernel_args.E4_COMB_CP_RT),
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("e4_comb_wr.cpp"),
            core_ranges=k.aset,
            compile_time_args=wr_ct,
            runtime_args=wr_rt,
            defines=k.rel_wr + k.extra + kernel_args.defines(kernel_args.E4_COMB_WR_CT, kernel_args.E4_COMB_WR_RT),
            config=dm(1),
        ),
    ]
    port_cores = [p[2] for p in pl]
    pt_ct = kernel_args.E4_COMB_PORT_CT.pack(
        NA=k.NA,
        NSL=1,
        SLOTB=SLOTB,
        RING=k.ring.buffer_address(),
        FLAGS=k.pfl.buffer_address(),
        ENDS=k.pend.buffer_address(),
        ROW_BYTES=k.rb,
        S5=(lc.C + 1),
        COUNTERS=k.cnt_t.buffer_address(),
        ADDER_CREDITS=k.cred.buffer_address(),
        ACCESSORS=k.ta(k.P) + k.ta(k.R_t),
    )
    pt_rt = ttnn.RuntimeArgs()
    chip_ids = [int(node(mesh, lc.physical(r, h)).chip_id) if h != c else 0xFF for h in range(Cn)]
    for pi, (d, li, (x, y), link, peer) in enumerate(pl):
        pt_args = kernel_args.E4_COMB_PORT_RT.pack(
            P_ADDR=k.P.buffer_address(),
            PORT=pi,
            CS=c,
            GATE_XY=k.gx,
            MESH_ID=int(node(mesh, rc).mesh_id),
            CHIPS=chip_ids,
            STAMPS=k.pst.buffer_address(),
            ADDERS=[xy(ac) for ac in k.acores],
        )
        pt_rt[x][y] = pt_args
    kernels.append(
        ttnn.KernelDescriptor(
            kernel_source=kernel("e4_comb_port.cpp"),
            core_ranges=crs(port_cores),
            compile_time_args=pt_ct,
            runtime_args=pt_rt,
            defines=FAB_DEFS
            + k.pt_defs
            + k.rel_pt
            + k.extra
            + kernel_args.defines(
                kernel_args.E4_COMB_PORT_CT, kernel_args.E4_COMB_PORT_RT, kernel_args.E4_COMB_PORT_TAIL
            ),
            config=dm(1),
        )
    )
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(0, k.rows_l1),
        cb(1, ttnn.bfloat16, k.NBUF, k.aset),
        cb(16, ttnn.bfloat16, 2 * 4, k.aset),
        cb(17, ttnn.bfloat16, 1, k.aset),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=k.aset, initial_value=0)]
    hk, hb = k.home_desc[rc]
    kernels += hk
    cbs += hb
    p = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    # (the fabric connection needs the program descriptor, so the ports' runtime args end after it exists;
    # kernels[3] is e4_comb_port.cpp)
    for pi, (d, li, (x, y), link, peer) in enumerate(pl):
        p.kernels[3].runtime_args[x][y].extend(
            ttnn.setup_fabric_connection(
                mesh_device=mesh,
                src_fabric_node_id=node(mesh, rc),
                dst_fabric_node_id=node(mesh, peer),
                link_idx=link,
                program_descriptor=p,
                worker_core=ttnn.CoreCoord(x, y),
            )
        )
        hm = sum(1 << h for (h, l_), q in pidx.items() if q == pi)

        p.kernels[3].runtime_args[x][y].extend(
            kernel_args.E4_COMB_PORT_TAIL.pack(
                HOMES=hm,
                LINK=li,
                SELF_XY=xy((x, y)),
                NF=len(feed[pi]),
                # (NA feeder slots, then the homes reached the other way round the ring: none)
                FEEDERS=feed[pi] + [0] * (k.NA - len(feed[pi])) + [0],
            )
        )
    return rc, p


def build_combine(mesh, lc: EPConfig, res, louts, O, P, cnt_t, fence, sides, overlap):
    """Sum on the owner, relay around the ring and finish ready rows on the home chip."""
    R, Cn = tuple(mesh.shape)
    # Use logical (group, home) coordinates for feeder selection only.
    # Device, fabric and bank-placement lookups use physical (row, col).
    physical_cols = Cn
    if lc.C == 8:
        R, Cn = Cn, R
    ports = {lc.physical(*rc): v for rc, v in comb_ports(mesh, res, lc).items()}
    hops = {(*lc.physical(r, c), *lc.physical(rr, cc)): d for (r, c, rr, cc), d in res.first_hops().items()}
    pcores = sorted({p[2] for v in ports.values() for p in v})
    free_cores = [c for c in end_cores(mesh) if c not in pcores]
    home_desc = {}
    fan = 2 if (lc.C == 8) else 1  # home workers a slice
    batch = 8  # tokens a join counter
    assert 1 <= batch <= 32 and 1 <= fan <= 3
    groups, hc, acores, width = _combine_partition(lc, free_cores, Cn, fan)
    nh = groups * fan
    allc = end_cores(mesh)
    assert width * (groups - 1) < lc.T

    # Allocation order matters (it sets the L1 addresses): join state, the home pass, adders, ports, stamps.
    extra, overlap_io = _join_state(mesh, lc, hc, allc, width, fan, batch)
    hrng = _home_ranges(lc, nh, fan, width)
    _, io2, hs = build_home(mesh, lc, P, overlap[0], overlap[1], cnt_t, overlap[2], fused=(hc, hrng, extra, home_desc))
    overlap_io += [t for t in io2 if t is not P and t is not cnt_t]
    NA = len(acores)
    pipe = 3
    # (adder k's tokens: slice k // Cn of home k % Cn, as group tokens home TX + t)
    rng = [(h * lc.TX + a, min(width, lc.TX - a)) for a in range(0, lc.TX, width) for h in range(Cn)]
    assert len(rng) == NA
    ntmax = max(n for _, n in rng)
    U, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
    rb = lc.H * 2
    a16 = lambda cores, words: sharded_l1(mesh, cores, [-(-words // 16), 16], U, RM, torch.int32)
    tab = a16(acores, ntmax * 32 + 16)  # (the run table, then the flag word)
    tab_flag = tab.buffer_address() + ntmax * 128
    cred = a16(acores, 4 * 8)
    scr = a16(acores, 4 * 9)
    R_t = louts["trace_relay"]
    rcnt = a16(acores, 64 if lc.C == 8 else 16)
    NBUF = 8
    rows_l1 = sharded_l1(mesh, acores, [NBUF * 4 * 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT)

    feeds = {(r, c): _feeders(lc, ports, hops, rng, Cn, c, r) for r in range(R) for c in range(Cn)}
    NFMAX = max(len(f) for fc in feeds.values() for f in fc)  # (a port's ring: NSL slots a feeder)
    ring = sharded_l1(mesh, pcores, [NFMAX * SLOTB // 4 // 16, 16], U, RM, torch.int32)
    pfl = a16(pcores, 4 * NA)
    pend = a16(pcores, 4 * NA)
    for t in (tab, rows_l1, ring, pfl, pend, scr):
        assert t.buffer_address() % 64 == 0
    hdrs = a16(pcores, (Cn * pipe + 1) * 64 + 4 * NA)  # (the ports' header rings, 256 B a header; scan state)
    pt_defs = [
        ("E4C_PIPE", str(pipe)),
        ("E4C_HDR", str(hdrs.buffer_address())),
        ("E4C_TX", str(lc.TX)),
        ("E4C_MESH_Y", str(tuple(mesh.shape)[0])),
    ]
    ast = stamps_tensor(mesh, acores)
    pst = stamps_tensor(mesh, pcores)
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    xy = lambda c: noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8
    rd_ct = kernel_args.E4_COMB_RD_CT.pack(
        NBUF=NBUF,
        TAB=tab.buffer_address(),
        TAB_FLAG=tab_flag,
        ROW_BYTES=rb,
        W_CB_BYTES=NBUF * 2048,
        ACCESSORS=ta(louts["runs"]) + ta(O) + ta(R_t),
    )
    rel_rd = [
        ("E4_RELAY", "1"),
        ("E4_R_ADDR", str(R_t.buffer_address())),
        ("E4_RCNT", str(rcnt.buffer_address())),
        ("E4_TX", str(lc.TX)),
        ("E4_OSIDE", "1"),
    ] + e8_defs(lc)
    rel_wr = [("E4C_RELAY", "8")] + e8_defs(lc)
    rel_pt = [("E4C_RELAY", "1"), ("E4C_R_ADDR", str(R_t.buffer_address())), ("E4C_RCNT", str(rcnt.buffer_address()))]
    cp_ct = kernel_args.E4_COMB_CP_CT.pack(TAB=tab.buffer_address(), TAB_FLAG=tab_flag)
    shared = SimpleNamespace(
        Cn=Cn,
        physical_cols=physical_cols,
        ports=ports,
        hops=hops,
        feeds=feeds,
        acores=acores,
        aset=crs(acores),
        rng=rng,
        NA=NA,
        NBUF=NBUF,
        rb=rb,
        louts=louts,
        O=O,
        P=P,
        R_t=R_t,
        cnt_t=cnt_t,
        fence=fence,
        sides=sides,
        tab=tab,
        tab_flag=tab_flag,
        cred=cred,
        scr=scr,
        rows_l1=rows_l1,
        ring=ring,
        pfl=pfl,
        pend=pend,
        ast=ast,
        pst=pst,
        gx=xy(gate_core(mesh)),
        ta=ta,
        rd_ct=rd_ct,
        cp_ct=cp_ct,
        rel_rd=rel_rd,
        rel_wr=rel_wr,
        rel_pt=rel_pt,
        pt_defs=pt_defs,
        extra=extra,
        home_desc=home_desc,
    )
    mpd = ttnn.MeshProgramDescriptor()
    for r in range(R):
        for c in range(Cn):
            rc, p = _combine_chip_program(mesh, lc, shared, r, c)
            mc = ttnn.MeshCoordinate(*rc)
            mpd[ttnn.MeshCoordinateRange(mc, mc)] = p
    io = [louts["runs"], O, P, cnt_t, fence, tab, cred, scr, rows_l1, ring, pfl, pend, hdrs] + [R_t, rcnt, ast, pst]
    return mpd, io + overlap_io, ast, pst


def _home_chip_kernels(lc, k, r, c):
    """One chip's home pass kernels (e4_home_rd.cpp, we_compute.cpp, we_writer.cpp). k: build_home's shared state."""
    rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for me, ((x, y), (t0, n)) in enumerate(zip(k.cores, k.rng)):
        rd_rt[x][y] = kernel_args.E4_HOME_RD_RT.pack(
            P_ADDR=k.P.buffer_address(),
            TK_ADDR=k.tk.buffer_address(),
            RCOUNTS_ADDR=k.rcounts.buffer_address(),
            T0=t0,
            NT=n,
            CS=r if (lc.C == 8) else c,
            ME=me,
            NC=len(k.cores),
            STAMPS=k.st.buffer_address(),
            CORES=k.xy,
        )
        cp_rt[x][y] = kernel_args.WE_COMPUTE_RT.pack(NT=n, STAMPS=k.st.buffer_address())
        wr_rt[x][y] = kernel_args.WE_WRITER_RT.pack(
            Y_ADDR=k.y_t.buffer_address(), T0=t0, NT=n, STAMPS=k.st.buffer_address()
        )
    return [
        ttnn.KernelDescriptor(
            kernel_source=kernel("e4_home_rd.cpp"),
            core_ranges=k.cset,
            compile_time_args=k.rd_ct,
            runtime_args=rd_rt,
            defines=k.extra
            + e8_defs(lc)
            + [("E4H_RELAY", "1")]
            + kernel_args.defines(kernel_args.E4_HOME_RD_CT, kernel_args.E4_HOME_RD_RT),
            config=dm(0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("we_compute.cpp"),
            core_ranges=k.cset,
            compile_time_args=kernel_args.WE_COMPUTE_CT.pack(S=k.slots),
            runtime_args=cp_rt,
            defines=kernel_args.defines(kernel_args.WE_COMPUTE_CT, kernel_args.WE_COMPUTE_RT),
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
        ),
        ttnn.KernelDescriptor(
            kernel_source=kernel("we_writer.cpp"),
            defines=k.extra + kernel_args.defines(kernel_args.WE_WRITER_CT, kernel_args.WE_WRITER_RT),
            core_ranges=k.cset,
            compile_time_args=k.wr_ct,
            runtime_args=wr_rt,
            config=dm(1),
        ),
    ]


def build_home(mesh, lc: EPConfig, P, tk, rcounts, cnt_t, y_t, fused):
    """generic_op mesh program of the home pass (kernels e4_home_rd.cpp, we_compute.cpp with (lc.C+1) rows, we_writer.cpp;
    one program a chip): the gate on the ports' counters, then y[t] = the present partials + the shared row."""

    R, Cn = tuple(mesh.shape)
    cores, rng, extra, home_desc = fused
    ntmax = max(n for _, n in rng)
    rb = lc.H * 2
    U, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
    slots = 4  # (S5: the P rows summed a token)
    rows_l1 = sharded_l1(mesh, cores, [HOME_NBUF * slots * 4 * 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT)
    out_l1 = sharded_l1(mesh, cores, [2 * 4 * 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT)
    tks = sharded_l1(mesh, cores, [ntmax * 2, 16], U, RM, torch.int32)
    rc_bytes = (lc.EPC + 16) * 4
    scratch = rb
    rcs = sharded_l1(mesh, cores, [-(-scratch // 64), 16], U, RM, torch.int32)
    for t in (rows_l1, out_l1, tks, rcs):
        assert t.buffer_address() % 64 == 0
    st = stamps_tensor(mesh, cores)
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    cset = crs(cores)
    rd_ct = kernel_args.E4_HOME_RD_CT.pack(
        S5=slots,
        C=lc.C,
        ROW_BYTES=rb,
        EPC=lc.EPC,
        K=lc.K,
        NBUF=HOME_NBUF,
        TKS=tks.buffer_address(),
        COUNTERS=cnt_t.buffer_address(),
        RCS=rcs.buffer_address(),
        RC_BYTES=rc_bytes,
        ACCESSORS=ta(P) + ta(tk) + ta(rcounts),
    )
    wr_ct = kernel_args.WE_WRITER_CT.pack(ROW_BYTES=rb, Y_ACCESSOR=ta(y_t))
    shared = SimpleNamespace(
        cores=cores,
        rng=rng,
        cset=cset,
        xy=[noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8 for c in cores],
        P=P,
        tk=tk,
        rcounts=rcounts,
        y_t=y_t,
        st=st,
        slots=slots,
        rd_ct=rd_ct,
        wr_ct=wr_ct,
        extra=extra,
    )
    mpd = ttnn.MeshProgramDescriptor()
    for r in range(R):
        for c in range(Cn):
            kernels = _home_chip_kernels(lc, shared, r, c)
            cbs = [
                ttnn.cb_descriptor_from_sharded_tensor(0, rows_l1),
                cb(1, ttnn.bfloat16, 2 * slots, cset),
                ttnn.cb_descriptor_from_sharded_tensor(16, out_l1),
            ]
            sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=cset, initial_value=0)]
            mc = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(mc, mc)] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
            # (build_combine fuses these into its own program on the same chip)
            home_desc[r, c] = kernels, cbs
    io = [P, tk, rcounts, cnt_t, y_t, rows_l1, out_l1, tks, rcs, st]
    return mpd, io, st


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


def local_rows(mesh, lc, x, buf):
    """Refresh each chip's own rows before sparse dispatch, including padding."""
    cores = end_cores(mesh)
    tmp = common.sharded_l1(mesh, cores, [1, lc.H], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, torch.bfloat16)
    mpd = ttnn.MeshProgramDescriptor()
    for c in range(32):
        rt = ttnn.RuntimeArgs()
        for i, (u, v) in enumerate(cores):
            # (core i copies tokens i, i + len(cores), ...)
            rt[u][v] = kernel_args.LOCAL_ROWS_RT.pack(
                X_ADDR=x.buffer_address(),
                BUF_ADDR=buf.buffer_address(),
                SCRATCH=tmp.buffer_address(),
                CHIP=c,
                TX=lc.TX,
                SP=lc.SP,
                FIRST=i,
                STRIDE=len(cores),
            )
        kd = ttnn.KernelDescriptor(
            kernel_source=common.kernel("local_rows.cpp"),
            core_ranges=common.crs(cores),
            compile_time_args=kernel_args.LOCAL_ROWS_CT.pack(
                ACCESSOR=list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
            ),
            runtime_args=rt,
            defines=kernel_args.defines(kernel_args.LOCAL_ROWS_CT, kernel_args.LOCAL_ROWS_RT),
            config=dm(0),
        )
        coord = ttnn.MeshCoordinate(*divmod(c, 4))
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=[])
    return mpd, [x, buf, tmp]
