# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Sparse dispatch and on-device lists. Logical EP ranks form rows (4), columns (8), or the entire mesh (32)."""
from dataclasses import dataclass

import torch

import ttnn

from . import common
from .common import FABRIC_DEFINES as FAB_DEFS
from .common import cb, crs, dm, end_cores, kernel, noc, node, sharded_l1, stamps_tensor, token_ranges
from .config import LayerConfig
from .router import build_router, ep4_outputs, ep4_rw
from .schedule import make_tables

mb = ttnn._ttnn.operations.experimental.moe_block


@dataclass
class EPConfig(LayerConfig):
    C: int = 4
    SP: int = 1184
    EPC = property(lambda s: s.nexp // s.C)
    KP = property(lambda s: -(-s.TX // s.SP))
    TXP = property(lambda s: s.KP * s.SP)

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


def build_lists(mesh, lc: EPConfig, grp, pos_t, outs, cores=None, arena=None):
    """generic_op mesh program of the receive-side lists (kernels e4_lists_rd.cpp / e4_lists.cpp; one program a
    chip): (mesh program, io, stamps)."""

    R, Cn = tuple(mesh.shape)
    assert (R, Cn) == (8, 4) if (lc.C == 8) else Cn == lc.C
    cores = cores or end_cores(mesh)
    NC, EPC, EPO, CAP = len(cores), lc.EPC, LISTS_EPO, LISTS_CAP
    NOWN = -(-EPC // EPO)
    assert NOWN <= NC
    G = lc.C * lc.TX
    rng = token_ranges(G, NC)
    ntmax = max(n for _, n in rng)
    U = ttnn.uint32
    w16 = lambda words: sharded_l1(mesh, cores, [-(-words // 16), 16], U, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    sort_words = 2 * (ntmax * lc.K + 2 * NOWN)
    # The BF16 X ring is too small for recbuf. Use H for records and sort data.
    compact = arena is not None and arena[1] < 8 * CAP
    reuse_sort = compact or (arena is not None and ntmax > 512)
    reuse_tokens = compact or (reuse_sort and G > 100000)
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
        x, nx, h, nh = arena
        stride = words * 4
        if compact:
            # Phase B retires tok and srt before phase C uses lb and la. Keep recbuf live.
            assert max(128 * ntmax, stride) <= nx and 8 * CAP + max(sort_words * 4, stride) <= nh
            scratch = h + 8 * CAP
            borrowed = dict(recbuf=h, tok=x, srt=scratch, la=scratch, lb=x, lc=scratch)
        else:
            assert 8 * CAP <= nx and 2 * stride <= nh
            borrowed = dict(recbuf=x, la=h, lb=h + stride, lc=h)
            if reuse_sort:
                # The phase B write barrier retires every use of srt before phase C writes la.
                assert sort_words * 4 <= nh
                borrowed["srt"] = h
                if reuse_tokens:
                    assert 128 * ntmax + sort_words * 4 <= nh
                    borrowed["tok"] = h
                    borrowed["srt"] = h + ntmax * 128
        assert all(addr % 64 == 0 for addr in borrowed.values())
    for t in bufs.values():
        assert t.buffer_address() % 64 == 0
    st = stamps_tensor(mesh, cores)
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    b = lambda k: borrowed[k] if k in borrowed else bufs[k].buffer_address()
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
                base, home = (c, r) if (lc.C == 8) else (r * Cn, c)
                args = [me, a, nt, base, home, xrow(lc, R * Cn, ch, lc.T), pad_row]
                args += [outs[k].buffer_address() for k in ("runs", "idx", "dest", "rdy", "counts", "rcounts")]
                rt[x][y] = args + [outs["fence"].buffer_address(), st.buffer_address()] + xy
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=kernel("e4_lists_rd.cpp"),
                    core_ranges=cset,
                    compile_time_args=rd_ct,
                    runtime_args=rd_rt,
                    config=dm(0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=kernel("e4_lists.cpp"),
                    core_ranges=cset,
                    compile_time_args=ct,
                    runtime_args=rt,
                    defines=e8_defs(lc) + [("E4L_RELAY", "1")],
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
        east = lambda q: sc.origins[q][0] > 6
        w = [0] * 5
        for g in range(G):
            if east(pm[g]):
                for le in T["meta"][(X, g)]["order"]:
                    w[le >> 5] |= 1 << (le & 31)
        out.append(w)
    return out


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
    acores = [c for c in end_cores(mesh) if c not in pcores]
    overlap_io, home_desc, extra = [], {}, []
    fan = 2 if (lc.C == 8) else 1
    batch = 8
    assert 1 <= batch <= 32 and 1 <= fan <= 3
    groups = max(g for g in range(1, len(acores) // (Cn + fan) + 1) if -(-lc.TX // g) * (g - 1) < lc.T)
    nh = groups * fan
    # One contiguous slice per adder for each home. Fan home workers
    # consume interleaved rows within the same slice.
    hc = [acores[i * len(acores) // nh] for i in range(nh)]
    acores = [a for a in acores if a not in hc][: groups * Cn]
    width = -(-lc.TX // groups)
    coord = lambda c: noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8
    allc = end_cores(mesh)
    assert width * (groups - 1) < lc.T
    ready = sharded_l1(mesh, hc, [-(-width // (fan * 4)), 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    overlap_io.append(ready)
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
        overlap_io.append(buf)
        base = buf.buffer_address()

    def coords(cs):
        return "{" + ",".join(str(coord(c)) for c in cs) + "}"

    extra = [
        ("JOIN_WIDTH", str(width)),
        ("JOIN_FAN", str(fan)),
        ("JOIN_BATCH", str(batch)),
        ("JOIN_HOME", coords(hc)),
        ("JOIN_READY", str(ready.buffer_address())),
        ("JOIN_BASE", str(base)),
        ("JOIN_KEEP", str(cache)),
        ("JOIN_CORES", coords(allc)),
    ]
    hrng = [
        (a, len(range(a, min(lc.T, (i // fan + 1) * width), fan)))
        for i in range(nh)
        for a in [(i // fan) * width + i % fan]
    ]
    assert sum(n for a, n in hrng) == lc.T
    _, io2, hs = build_home(mesh, lc, P, overlap[0], overlap[1], cnt_t, overlap[2], fused=(hc, hrng, extra, home_desc))
    overlap_io += [t for t in io2 if t is not P and t is not cnt_t]
    NA = len(acores)
    pipe = 3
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

    def port_index(c, group=0):
        """{(home, link): port index} on chip column c: the fabric's first hop toward home (on a ring it splits the tie
        itself), link li."""
        pidx = {}
        for pi, (d, li, _, _, _) in enumerate(ports[(group, c)]):
            for h in range(Cn):
                if h != c and hops[(group, c, group, h)] == d:
                    pidx[(h, li)] = pi
        return pidx

    def feeders(c, group=0):
        """Per port of chip column c: the adders whose token range sends it rows (the port scans only these)."""
        pidx = port_index(c, group)
        out = [[] for _ in ports[(group, c)]]
        for me, (a, nt) in enumerate(rng):
            hit = set()
            for h in range(Cn):  # (the range's tokens of home h, both parities once it has two, both ways if split)
                g0, g1 = max(a, h * lc.TX), min(a + nt, (h + 1) * lc.TX)
                if h == c or g1 <= g0:
                    continue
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

    feeds = {(r, c): feeders(c, r) for r in range(R) for c in range(Cn)}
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
    gx = xy(gate_core(mesh))
    aset = crs(acores)
    rd_ct = [NBUF, tab.buffer_address(), tab_flag, rb, NBUF * 2048] + ta(louts["runs"]) + ta(O)
    rd_ct += ta(R_t)
    rel_rd = [
        ("E4_RELAY", "1"),
        ("E4_R_ADDR", str(R_t.buffer_address())),
        ("E4_RCNT", str(rcnt.buffer_address())),
        ("E4_TX", str(lc.TX)),
        ("E4_OSIDE", "1"),
    ] + e8_defs(lc)
    rel_wr = [("E4C_RELAY", "8")] + e8_defs(lc)
    rel_pt = [("E4C_RELAY", "1"), ("E4C_R_ADDR", str(R_t.buffer_address())), ("E4C_RCNT", str(rcnt.buffer_address()))]
    cp_ct = [tab.buffer_address(), tab_flag]
    mpd = ttnn.MeshProgramDescriptor()
    for r in range(R):
        for c in range(Cn):
            rc = lc.physical(r, c)
            pl = ports[(r, c)]
            NP = len(pl)
            assert [p_[:2] for p_ in pl] == [p_[:2] for p_ in ports[(0, c)]]
            pidx = port_index(c, r)
            feed = feeds[r, c]
            wr_ct = [lc.TX, rb, tab.buffer_address(), tab_flag, NP, 1, SLOTB, ring.buffer_address()]
            wr_ct += [
                pfl.buffer_address(),
                pend.buffer_address(),
                cred.buffer_address(),
                (lc.C + 1),
                scr.buffer_address(),
            ]
            wr_ct += ta(P) + ta(fence)
            rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for me, ((x, y), (a, nt)) in enumerate(zip(acores, rng)):
                rd_rt[x][y] = (
                    [louts["runs"].buffer_address(), O.buffer_address(), a, nt, ast.buffer_address()]
                    + (list(sides[rc[0] * physical_cols + rc[1]]))
                    + [c, me]
                )
                cp_rt[x][y] = [nt, ast.buffer_address()]
                args = [me, a, nt, c, P.buffer_address(), fence.buffer_address(), ast.buffer_address()]
                args += [pidx.get((h, l), 0xFF) for h in range(Cn) for l in range(2)]
                wr_rt[x][y] = args + [xy(p[2]) for p in pl] + [0] * (8 - NP)
                wr_rt[x][y].extend([0xFF] * (2 * Cn))
                wr_rt[x][y].extend([feed[pi].index(me) if pi < NP and me in feed[pi] else 0 for pi in range(8)])
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=kernel("e4_comb_rd.cpp"),
                    core_ranges=aset,
                    compile_time_args=rd_ct,
                    defines=rel_rd,
                    runtime_args=rd_rt,
                    config=dm(0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=kernel("e4_comb_cp.cpp"),
                    core_ranges=aset,
                    compile_time_args=cp_ct,
                    runtime_args=cp_rt,
                    config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=kernel("e4_comb_wr.cpp"),
                    core_ranges=aset,
                    compile_time_args=wr_ct,
                    runtime_args=wr_rt,
                    defines=rel_wr + extra,
                    config=dm(1),
                ),
            ]
            mycores = [p[2] for p in pl]
            pt_ct = [NA, 1, SLOTB, ring.buffer_address(), pfl.buffer_address(), pend.buffer_address(), rb, (lc.C + 1)]
            pt_ct += [cnt_t.buffer_address(), cred.buffer_address()] + ta(P) + ta(R_t)
            pt_rt = ttnn.RuntimeArgs()
            chip_ids = [int(node(mesh, lc.physical(r, h)).chip_id) if h != c else 0xFF for h in range(Cn)]
            for pi, (d, li, (x, y), link, peer) in enumerate(pl):
                args = [P.buffer_address(), pi, c, gx, int(node(mesh, rc).mesh_id)] + chip_ids
                pt_rt[x][y] = args + [pst.buffer_address()] + [xy(ac) for ac in acores]
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=kernel("e4_comb_port.cpp"),
                    core_ranges=crs(mycores),
                    compile_time_args=pt_ct,
                    runtime_args=pt_rt,
                    defines=FAB_DEFS + pt_defs + rel_pt + extra,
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
            hk, hb = home_desc[rc]
            kernels += hk
            cbs += hb
            p = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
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
                    [hm, li, xy((x, y)), len(feed[pi])] + feed[pi] + [0] * (NA - len(feed[pi])) + [0]
                )
            mc = ttnn.MeshCoordinate(*rc)
            mpd[ttnn.MeshCoordinateRange(mc, mc)] = p
    io = [louts["runs"], O, P, cnt_t, fence, tab, cred, scr, rows_l1, ring, pfl, pend, hdrs] + [R_t, rcnt, ast, pst]
    return mpd, io + overlap_io, ast, pst


def build_home(mesh, lc: EPConfig, P, tk, rcounts, cnt_t, y_t, fused):
    """generic_op mesh program of the home pass (kernels e4_home_rd.cpp, we_compute.cpp with (lc.C+1) rows, we_writer.cpp;
    one program a chip): the gate on the ports' counters, then y[t] = the present partials + the shared row."""

    R, Cn = tuple(mesh.shape)
    cores, rng, extra, home_desc = fused
    NC = len(cores)
    ntmax = max(n for _, n in rng)
    rb = lc.H * 2
    U, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
    slots = 4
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
    xy = [noc(mesh, *c)[0] | noc(mesh, *c)[1] << 8 for c in cores]
    cset = crs(cores)
    rd_ct = [slots, lc.C, rb, lc.EPC, lc.K, HOME_NBUF, tks.buffer_address(), cnt_t.buffer_address()]
    rd_ct += [rcs.buffer_address(), rc_bytes] + ta(P) + ta(tk) + ta(rcounts)
    wr_ct = [rb] + ta(y_t)
    mpd = ttnn.MeshProgramDescriptor()
    for r in range(R):
        for c in range(Cn):
            rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for me, ((x, y), (t0, n)) in enumerate(zip(cores, rng)):
                args = [
                    P.buffer_address(),
                    tk.buffer_address(),
                    rcounts.buffer_address(),
                    t0,
                    n,
                    r if (lc.C == 8) else c,
                    me,
                    NC,
                ]
                rd_rt[x][y] = args + [st.buffer_address()] + xy
                cp_rt[x][y] = [n, st.buffer_address()]
                wr_rt[x][y] = [y_t.buffer_address(), t0, n, st.buffer_address()]
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=kernel("e4_home_rd.cpp"),
                    core_ranges=cset,
                    compile_time_args=rd_ct,
                    runtime_args=rd_rt,
                    defines=extra + e8_defs(lc) + [("E4H_RELAY", "1")],
                    config=dm(0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=kernel("we_compute.cpp"),
                    core_ranges=cset,
                    compile_time_args=[slots],
                    runtime_args=cp_rt,
                    config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=kernel("we_writer.cpp"),
                    defines=extra,
                    core_ranges=cset,
                    compile_time_args=wr_ct,
                    runtime_args=wr_rt,
                    config=dm(1),
                ),
            ]
            cbs = [
                ttnn.cb_descriptor_from_sharded_tensor(0, rows_l1),
                cb(1, ttnn.bfloat16, 2 * slots, cset),
                ttnn.cb_descriptor_from_sharded_tensor(16, out_l1),
            ]
            sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=cset, initial_value=0)]
            mc = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(mc, mc)] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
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
            rt[u][v] = [x.buffer_address(), buf.buffer_address(), tmp.buffer_address(), c, lc.TX, lc.SP, i, len(cores)]
        kernel = ttnn.KernelDescriptor(
            kernel_source=common.kernel("local_rows.cpp"),
            core_ranges=common.crs(cores),
            compile_time_args=list(ttnn.TensorAccessorArgs(x).get_compile_time_args()),
            runtime_args=rt,
            config=dm(0),
        )
        coord = ttnn.MeshCoordinate(*divmod(c, 4))
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[])
    return mpd, [x, buf, tmp]
