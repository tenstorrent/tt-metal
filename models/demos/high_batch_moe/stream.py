# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
import dataclasses
import itertools

import torch
from loguru import logger

import ttnn

from .common import (
    FABRIC_DEFINES,
    TILE_BYTES,
    activation_named_args,
    cb,
    crs,
    kernel,
    mclink_defines,
    noc,
    node,
    sharded_l1,
    stamps_tensor,
)
from .config import FK_BK, NCOL, NR, OWN_ROWS, PAYLOAD, GroupConfig, StreamConfig
from .schedule import lane_cycles, lanes, local_weights
from .weights import chunk_base

fabric_mux = ttnn.experimental.fabric_mux
mux2 = ttnn.experimental.fabric_mux_v2
YDEP_T = 8  # CB 17 tiles a core: a down row tile (owners 2 x 4 columns, row 4 1 x 8)


def group_cores(sc: StreamConfig, q):
    """Rectangle q's cores, core j = 5 c + r at (x0 + c, y0 + r)."""
    x0, y0 = sc.origins[q]
    return [(x0 + c, y0 + r) for c in range(NCOL) for r in range(NR)]


# ---------------------------------------------------------------- lane placement
# Blackhole ethernet channel -> NoC x (the ethernet row, y 1), every channel (unharvested order)
BH_ETH_X = (1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10)
NOC_W = 17  # (Blackhole NoC columns: the row wraps)
_ETH_HARVEST = {}


def eth_harvest_mask(mesh, rc):
    """The chip's fused-off ethernet channels (bit i: BH_ETH_X[i]), from the cluster descriptor."""
    if not _ETH_HARVEST:
        import yaml

        d = yaml.safe_load(open(ttnn.cluster.serialize_cluster_descriptor()))
        for chip, h in (d.get("harvesting") or {}).items():
            _ETH_HARVEST[int(chip)] = int(h.get("eth_harvesting_mask", 0))
    return _ETH_HARVEST.get(int(mesh.get_device_id(ttnn.MeshCoordinate(*rc))), 0)


def eth_x(mesh, mcfg, src_rc, dst_rc, link):
    """NoC x of the ethernet core the fabric uses from chip src_rc towards dst_rc on link (the channel the mux's runtime
    args name, after its regions to clear). The fabric's channel ids count the chip's unharvested channels only."""
    a = list(
        mcfg.kernel_runtime_args(
            mesh_device=mesh,
            source_node_id=node(mesh, src_rc),
            destination_node_id=node(mesh, dst_rc),
            link_index=link,
            program_descriptor=ttnn.ProgramDescriptor(),
            mux_logical_core=ttnn.CoreCoord(0, 0),
        )
    )
    chan = a[1 + 2 * a[0]]
    mask = eth_harvest_mask(mesh, src_rc)
    live = [x for i, x in enumerate(BH_ETH_X) if not mask >> i & 1]
    assert chan < len(live), (chan, mask)
    return live[chan]


def row_load(flows):
    """(max, total) over the westward NOC1 ethernet-row links of the flows (mux x, ethernet x) crossing them."""
    use = [0] * NOC_W
    for xm, xe in flows:
        x = xm
        while x != xe:
            use[x] += 1
            x = (x - 1) % NOC_W
    return max(use), sum(use)


def dram_noc1_rows(mesh):
    """The logical rows of the mesh's DRAM banks' NOC1 endpoints: the worker Metal pairs with each bank on NOC1, from
    the endpoint table the device opened with (legacy or relocated firmware). NOC1 runs vertically first, then along
    the endpoint's row to the DRAM column, so every NOC1 DRAM write to a bank crosses that row."""
    R, Cn = tuple(mesh.shape)
    rows = set()
    for r in range(R):
        for c in range(Cn):
            a = mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1, ttnn.MeshCoordinate(r, c))
            rows |= {int(core.y) for core in a.values()}
    return rows


def fit_mux_rows(mesh, sc: StreamConfig):
    """sc with no used fabric mux on a DRAM NOC1 endpoint row (dram_noc1_rows). The group cores push their packets into
    their mux over NOC1 along its row; an endpoint on that row runs every result-row write to its bank through the mux
    (QB 400G, full K: 22.2 ms -> 32-37). sc.mux_rows_fit "move": such a mux moves to the nearest free row of its
    rectangle's band (its column, no other mux, no feeder); "warn": logged only; "off"."""
    R, Cn = tuple(mesh.shape)
    if sc.mux_rows_fit == "off" or R * Cn == 1:  # (one chip: no muxes)
        return sc
    bad = dram_noc1_rows(mesh)
    nmux = sc.mux_count
    rows = [list(r) for r in sc.mux_rows]
    used = [(q, d) for q in range(len(rows)) for d in range(nmux)]
    hits = [(q, d) for q, d in used if rows[q][d] in bad]
    if not hits:
        return sc
    msg = f"DRAM NOC1 endpoint rows {sorted(bad)}: muxes (rectangle, direction) {hits} on them, mux_rows {sc.mux_rows}"
    if sc.mux_rows_fit == "warn":
        logger.warning(f"MoE {msg} (mux_rows_fit warn: kept)")
        return sc
    assert sc.mux_rows_fit == "move", sc.mux_rows_fit
    taken = {(sc.mux_cols[q], rows[q][d]) for q, d in used}
    feeders = {(sc.mux_cols[q], sc.origins[q][1]) for q in range(len(rows))} if sc.fk_feed else set()
    for q, d in hits:
        col, y0, old = sc.mux_cols[q], sc.origins[q][1], rows[q][d]
        free = [y for y in range(y0, y0 + NR) if y not in bad and (col, y) not in taken | feeders]
        assert free, f"rectangle {q}: no mux row in {y0}..{y0 + NR - 1} off the DRAM NOC1 endpoint rows {sorted(bad)}"
        new = min(free, key=lambda y: (abs(y - old), y))
        taken = (taken - {(col, old)}) | {(col, new)}
        rows[q][d] = new
    out = tuple(tuple(r) for r in rows)
    logger.info(f"MoE {msg} -> moved to {out}")
    return dataclasses.replace(sc, mux_rows=out)


def place_lanes(mx, ex):
    """A chip's lane -> rectangle assignment: mx[q][d] the NoC x of rectangle q's direction-d mux, ex[g][d] the NoC x
    of the ethernet core lane g's direction d sends on. Every mux reaches its router on NOC1, north to the ethernet row,
    then west along it (wrapping at x 0): the assignment with the fewest flows on the row's busiest link, then the
    fewest link crossings, then the identity."""
    G = len(ex)
    best = None
    for perm in itertools.permutations(range(G)):
        flows = [(mx[perm[g]][d], ex[g][d]) for g in range(G) for d in range(len(ex[g]))]
        key = (*row_load(flows), perm != tuple(range(G)))
        if best is None or key < best[0]:
            best = (key, perm)
    return best[1]


def lane_neighbours(ln, g, rc):
    """Lane g's next chip from rc in direction 0, direction 1 (ln: schedule.lanes)."""
    cyc = next([tuple(v) for v in c] for c in lane_cycles(ln[g]) if tuple(rc) in [tuple(v) for v in c])
    i = cyc.index(tuple(rc))
    return cyc[(i + 1) % len(cyc)], cyc[(i - 1) % len(cyc)]


def mux_route(sc, neighbours, link, port):
    """Use the same destination and link for port placement and program creation."""
    return (neighbours[0], port) if sc.striped else (neighbours[port], link)


def lane_placement(mesh, cfg: GroupConfig, sc: StreamConfig):
    """Chip rc -> perm: lane g's cores on rc are rectangle perm[g] (group_cores(sc, perm[g])); place_lanes, or the
    identity without sc.place. The head (head.py) places result rows by it too."""
    R, Cn = tuple(mesh.shape)
    G, nmux = cfg.G, sc.mux_count
    ln = lanes((R, Cn), sc)
    chips = [(r, c) for r in range(R) for c in range(Cn)]
    perm = {rc: tuple(range(G)) for rc in chips}
    if sc.place and not local_weights(ln):
        mcfg = fabric_mux.Config(  # (a V1 config only for eth_x's queries)
            mesh_device=mesh,
            num_full_size_channels=cfg.GC,
            num_header_only_channels=0,
            num_buffers_per_full_size_channel=sc.nbuf,
            num_buffers_per_header_only_channel=0,
            full_size_channel_buffer_size_bytes=fabric_mux.channel_buffer_size_bytes(mesh),
            base_l1_address=ttnn.get_allocator_base_address(mesh, ttnn.BufferType.L1),
        )
        mx = [[noc(mesh, sc.mux_cols[q], sc.mux_rows[q][d])[0] for d in range(nmux)] for q in range(G)]
        for rc in chips:
            ex = [
                [
                    eth_x(mesh, mcfg, rc, *mux_route(sc, lane_neighbours(ln, g, rc), ln[g][1], port))
                    for port in range(nmux)
                ]
                for g in range(G)
            ]
            perm[rc] = place_lanes(mx, ex)
    return perm


def east_lanes(sc: StreamConfig, perm):
    """Bit g set: lane g's rectangle (perm[g]) lies on the chip's east half - logical columns past the mux column 6,
    east of Blackhole's east DRAM column (NoC x 9) on every QuietBox chip - so the head gives its experts' result rows
    DRAM banks 4-7 (NoC x 9); banks 0-3 (x 0) for the west half."""
    return sum(1 << g for g, q in enumerate(perm) if sc.origins[q][0] > 6)


# ---------------------------------------------------------------- the stream program
def build_stream_fk(
    mesh, cfg: GroupConfig, sc: StreamConfig, x_t, idx_t, counts_t, ws_t, out_t, tab_t, T, dest_t, fence_row
):
    """build_stream for full-K groups (kernels fk_writer.cpp, fk_reader.cpp, fk_compute.cpp): owner
    (c, r < 4) computes pair 4 c + r over the whole K and applies SwiGLU itself, row 4 runs only downs. Core (c, r)
    Core (c, r) gathers and tilizes K block r (FK_BK tiles) of the rows q with q % 5 == c (the K split's gather) and
    sends it into the hub's x ring. The NoC layout is WS_NOCSWAP's: every DRAM read and every send to the hub (core 24,
    east / south of every core) from the BRISC on NOC0; the hub's NCRISC multicasts each x row to the 20 owners and
    each h row to the group on NOC1, from that NoC's start corner - the group's only multicaster, each tree inside its
    rectangle, one linked chain at a time (BH-85); the cores count their consumed rows at the hub with atomic
    increments. Weights, lanes, muxes and the result rows as build_stream."""
    R, Cn = tuple(mesh.shape)
    G, GC = cfg.G, cfg.GC
    assert GC == NR * NCOL and cfg.PAIRS == OWN_ROWS * NCOL and cfg.KT == 120 and cfg.HT == 120
    BK, XB = FK_BK, cfg.KT // FK_BK
    ln = lanes((R, Cn), sc)
    nofab = local_weights(ln)
    oneway = sc.oneway
    nmux = sc.mux_count
    rects = [group_cores(sc, q) for q in range(G)]
    C = [c for gr in rects for c in gr]
    muxes = [(sc.mux_cols[q], sc.mux_rows[q][d]) for q in range(G) for d in range(nmux)]
    assert not set(muxes) & set(C)
    KTD, NS, NH, NXR = cfg.PAIRS, cfg.NS, OWN_ROWS * NCOL, sc.fk_x_ring
    # (fk_feed: rectangle q's feeder, the mux column's core on the rectangle's top row; the state it shares with the
    # group - h ring and its words, XCNT, scratch, counts, table, lists - is allocated on it too, same address)
    feed = sc.fk_feed
    spares = [(sc.mux_cols[q], sc.origins[q][1]) for q in range(G)] if feed else []
    assert not set(spares) & set(C + muxes), "a feeder on a group or mux core"
    assert not feed or (sc.fk_t4 and 1 <= sc.fk_feed_xa < cfg.KT // FK_BK)
    CS = C + spares
    assert NS >= cfg.dn_lag + 1, "h ring below DN_LAG + 1 rows"
    K, E, TLW = T["K"], T["E"], T["TLW"]
    wtile, htile, xtile = (TILE_BYTES[d] for d in (cfg.w_dt, cfg.h_dt, cfg.x_dt))
    # roles: 1 owners (rows 0-3), 0 row 4's down cores, 2 the x hub (core 24: no weights, no downs)
    ROLES = (1, 0, 2)
    role = lambda j: 1 if j % NR < OWN_ROWS else (2 if j == GC - 1 else 0)
    jof = {own: next(j for j in range(GC) if role(j) == own) for own in ROLES}
    geo = {own: (0, cfg.core_geom(jof[own])[3], cfg.core_geom(jof[own])[5]) for own in ROLES}  # (K0, K tiles, columns)
    wgu = {own: geo[own][1] * 2 for own in ROLES}
    wdn = {own: KTD * geo[own][2] for own in ROLES}
    SLOT_MAX = max(wgu[o] + wdn[o] for o in ROLES)
    assert sc.CHT * wtile <= PAYLOAD, f"a packet ({sc.CHT} x {wtile} B) past the router's payload (config.bfp8_stream)"

    w16 = lambda n: sharded_l1(mesh, C, [n, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)  # 16-B words
    wring = sharded_l1(mesh, C, [K * SLOT_MAX * 32, 32], cfg.w_dt, ttnn.TILE_LAYOUT)
    assert wring.buffer_address() % 64 == 0
    warr, cred, freew = w16(K), w16(2 * K), w16(K)
    w16s = lambda n: sharded_l1(mesh, CS, [n, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    hring = sharded_l1(mesh, CS, [NS * KTD * 32, 32], cfg.h_dt, ttnn.TILE_LAYOUT)
    hflags, hcolf, hcred = w16s(NS * NH), w16(NS * NCOL), w16(2 * NR)
    hcnt = w16s(NS)  # (at the hub: the cores' consumed rows a h ring slot, atomic increments)
    xring = sharded_l1(mesh, C, [NXR * XB * BK * 32, 32], cfg.x_dt, ttnn.TILE_LAYOUT)
    # XFLAGS a word a ring row (the hub's multicast flag); XFUN a word a (row, block) at the hub (the tilizers' flags);
    # XCNT the owners' consumed rows a ring slot (at the hub, atomic increments); XC0 the hub's freed rows (a tilizer)
    xflags, xfun, xcnt, xc0 = w16(NXR), w16(NXR * XB), w16s(NXR), w16(1)
    xflags2 = w16(NXR) if feed else None  # (the feeder's multicast flag a ring row)
    scr = w16s(20)
    YD = 15 * max(2, -(-8 * sc.y_ring // 15))  # CB 17 tiles a core: whole down row tiles of 3 (owners) / 15 (row 4)
    ysh = sharded_l1(mesh, C, [YD * 32, 32], cfg.out_dt, ttnn.TILE_LAYOUT)
    counts_l1 = sharded_l1(mesh, CS, [1, 32 + max(4, cfg.nexp)], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    idx_l1 = sharded_l1(mesh, CS, [8, 32], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    table_l1 = sharded_l1(mesh, CS, [1, TLW + 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    a64 = lambda a: (a + 63) // 64 * 64
    cnt_base, idx_addr, tab_base = (a64(t.buffer_address()) for t in (counts_l1, idx_l1, table_l1))
    st = stamps_tensor(mesh, C)
    mux_buf = 0 if nofab else fabric_mux.channel_buffer_size_bytes(mesh)
    reader_defs = ([("STREAM_NOFAB", "1")] if nofab else FABRIC_DEFINES) + [("STREAM_FENCE_ROW", str(fence_row))]
    reader_defs += [("STREAM_OSIDE", str(sc.oside))] if sc.oside else []
    reader_defs += mclink_defines()
    assert 1 <= sc.fk_x_reads and sc.fk_x_reads + 1 <= 32, sc.fk_x_reads
    mesh_id = 0 if nofab else int(node(mesh, (0, 0)).mesh_id)
    dm = lambda risc: ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0 if risc == 0 else ttnn.DataMovementProcessor.RISCV_1,
        noc=ttnn.NOC.RISCV_0_default if risc == 0 else ttnn.NOC.RISCV_1_default,
    )
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=cfg.math_fidelity, fp32_dest_acc_en=True)
    ch0, PKE = chunk_base(cfg, sc.CHT)
    accessor_ct = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    TB = TLW * 4
    own_sets = {own: [xy for gr in rects for j, xy in enumerate(gr) if role(j) == own] for own in ROLES}
    chips = [(r, c) for r in range(R) for c in range(Cn)]
    perm = lane_placement(mesh, cfg, sc)
    XST = sc.fk_xst
    xw0_defs = []
    # A fixed gather depth keeps the writer runtime arguments within one 64-byte line.
    fixed_reads = sc.fixed_gather_depth()
    if fixed_reads is not None:
        xw0_defs.append(("FK_FIXED_READS", str(fixed_reads)))
    # x gather reads in flight of core j of rectangle q (StreamConfig.fk_x_reads / fk_x_rows_top; core 0 FK_XW0)
    xr_core = lambda q, j: sc.fk_x_reads + (sc.origins[q][1] == 0 and j % NR < sc.fk_x_rows_top)
    if sc.fk_t4:
        t4r = sc.fk_t4_reads if isinstance(sc.fk_t4_reads, (list, tuple)) else [sc.fk_t4_reads] * G
        xr_core = lambda q, j: t4r[q] if j % NR == NR - 1 else 1
    t4_defs = [("FK_T4", "1")] if sc.fk_t4 else []
    if feed:
        t4_defs += [("FK_FEED", "1"), ("FK_XA", str(sc.fk_feed_xa)), ("FK_XFLAGS2", str(xflags2.buffer_address()))]
        FW = (XB - sc.fk_feed_xa) * BK  # (the feeder's tiles a row)
        nf7, nf8 = sc.fk_xrm * FW * TILE_BYTES[ttnn.bfloat16], sc.fk_feed_xst * FW * xtile
        fst = stamps_tensor(mesh, spares)
    hub_x = sc.hub_x
    if hub_x:
        assert sc.fk_t4 and feed and sc.fk_feed_xa in (2, 3)
        t4_defs.append(("FK_HUB_X", "1"))
    # These affect only the data movement kernels. A zero value leaves the baseline intact.
    reader_defs += t4_defs

    mpd = ttnn.MeshProgramDescriptor()
    for me_rc in chips:
        pm = perm[me_rc]
        gl = [rects[pm[g]] for g in range(G)]
        mux_at = lambda g, d: (sc.mux_cols[pm[g]], sc.mux_rows[pm[g]][d])
        kernels, rd_idx, nxt = [], {}, {}
        for g, gr in enumerate(gl):
            nxt[g] = lane_neighbours(ln, g, me_rc)
            nid = [0, 0] if nofab else [int(node(mesh, nxt[g][d]).chip_id) for d in range(2)]
            assert max(nid) < 256

            def remote(d, j, g=g):
                q = noc(mesh, *rects[perm[nxt[g][d]][g]][j])
                return (q[0] | q[1] << 8) << 8

            cx = [noc(mesh, *gr[NR * k])[0] for k in range(NCOL)]
            ry = [noc(mesh, *gr[k])[1] for k in range(NR)]
            (hx0, hy0), (hx1, hy1) = noc(mesh, *gr[0]), noc(mesh, *gr[-1])
            assert (hx1 - hx0, hy1 - hy0) == (NCOL - 1, NR - 1), "a group rectangle NoC contiguous"
            for own in ROLES:
                sub = [(j, xy) for j, xy in enumerate(gr) if role(j) == own]
                dc = geo[own][2]
                wr_rt, rd_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for j, (x, y) in sub:
                    _, _, k0, _, ds, _, _ = cfg.core_geom(j)
                    wr = [j, E] + cx + ry + [x_t.buffer_address(), idx_t.buffer_address()]
                    wr_rt[x][y] = wr + [ws_t.buffer_address(), ch0[j]]
                    if fixed_reads is None:
                        wr_rt[x][y].append(xr_core(pm[g], j))
                    if feed:
                        fxy = noc(mesh, *spares[pm[g]])
                        wr_rt[x][y].append(fxy[0] | fxy[1] << 8)
                    rd = [j, g, E, out_t.buffer_address(), ds, mesh_id, nid[0] | remote(0, j), nid[1] | remote(1, j)]
                    rd_rt[x][y] = (
                        rd + cx + ry + [counts_t.buffer_address(), tab_t.buffer_address(), dest_t.buffer_address()]
                    )
                    if feed:
                        rd_rt[x][y].append(fxy[0] | fxy[1] << 8)
                cs = crs([xy for _, xy in sub])
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=kernel("fk_writer.cpp"),
                        core_ranges=cs,
                        compile_time_args=[NXR, xring.buffer_address(), xfun.buffer_address(), xc0.buffer_address()]
                        + [xtile, scr.buffer_address(), KTD, NS, hring.buffer_address(), hflags.buffer_address()]
                        + [hcred.buffer_address(), hcnt.buffer_address(), xcnt.buffer_address(), htile, cnt_base]
                        + [tab_base, BK, XB, int(own == 1), K, wring.buffer_address(), warr.buffer_address()]
                        + [freew.buffer_address(), sc.CHT, wtile, PKE, sc.own_reads, cfg.RMAX, cfg.H * 2, idx_addr]
                        + [sc.fk_x_reads, wgu[own], wdn[own], hcolf.buffer_address()]
                        + [a for t in (x_t, idx_t, ws_t) for a in accessor_ct(t)],
                        runtime_args=wr_rt,
                        defines=mclink_defines() + xw0_defs + t4_defs + [("WS_RVC", "1")],
                        config=dm(0),
                    )
                )
                rd_idx[(g, own)] = len(kernels)
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=kernel("fk_reader.cpp"),
                        core_ranges=cs,
                        compile_time_args=[dc, int(own == 1), NXR, xring.buffer_address(), xflags.buffer_address()]
                        + [xfun.buffer_address(), xtile, scr.buffer_address(), KTD, NS, hring.buffer_address()]
                        + [hflags.buffer_address(), hcolf.buffer_address(), hcred.buffer_address()]
                        + [hcnt.buffer_address(), htile, K, wring.buffer_address(), warr.buffer_address()]
                        + [cred.buffer_address(), freew.buffer_address(), sc.CHT, wtile, PKE]
                        + [cnt_base, tab_base, TB, cfg.RMAX, idx_addr, cfg.nexp, cfg.HT, sc.nbuf]
                        + [BK, XB, wgu[own], xcnt.buffer_address(), xc0.buffer_address()]
                        + [a for t in (out_t, counts_t, tab_t, dest_t) for a in accessor_ct(t)],
                        runtime_args=rd_rt,
                        defines=reader_defs,
                        config=dm(1),
                    )
                )
        cp_rt = {own: ttnn.RuntimeArgs() for own in ROLES}
        for g, gr in enumerate(gl):
            for j, (x, y) in enumerate(gr):
                cp_rt[role(j)][x][y] = [st.buffer_address(), j, E]
        cbs = []
        sh = ttnn.cb_descriptor_from_sharded_tensor
        for own in ROLES:
            cs = crs(own_sets[own])
            dc = geo[own][2]
            DB = next(d for d in (4, 3, 2, 1) if dc % d == 0)
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=kernel("fk_compute.cpp"),
                    core_ranges=cs,
                    compile_time_args=[
                        int(own == 1),
                        KTD,
                        dc,
                        DB,
                        cnt_base,
                        sc.fk_tl,
                        tab_base + 64,
                        cfg.dn_lag,
                        BK,
                        XB,
                        XST * BK,
                    ],
                    named_compile_time_args=activation_named_args(),
                    runtime_args=cp_rt[own],
                    defines=t4_defs + [("FK_ROWMOP", "1")],
                    config=ccfg,
                )
            )
            if dc:
                assert YD % dc == 0
                cbs += [
                    sh(3, wring, address_offset=K * wgu[own] * wtile, total_size=K * wdn[own] * wtile, core_ranges=cs),
                    sh(17, ysh, total_size=YD * TILE_BYTES[cfg.out_dt], core_ranges=cs),
                ]
            if own == 1:
                cbs.append(sh(1, wring, total_size=K * wgu[own] * wtile, core_ranges=cs))
        cset = crs(C)
        cbs += [sh(2, hring, core_ranges=cset), cb(16, cfg.h_dt, 2, cset)]
        n7, n8 = sc.fk_xrm * BK * TILE_BYTES[ttnn.bfloat16], XST * BK * xtile
        if sc.fk_t4:
            # row 4 tilizes, the owners do not: row 4's gather / tilize CBs live in its x ring (row 4 takes no x rows),
            # the hub's in its weight ring (it holds no weights), so neither is in the static CB region
            def alias(i, t, off, dt, n, cr):
                d = sh(i, t, address_offset=off, total_size=n, core_ranges=cr)
                d.format_descriptors = [
                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=TILE_BYTES[dt])
                ]
                return d

            r4, hub = crs(own_sets[0]), crs(own_sets[2])
            assert n7 + n8 <= NXR * XB * BK * xtile, "row 4's CB 7 / 8 past its x ring"
            assert n7 + n8 <= K * SLOT_MAX * wtile, "the hub's CB 7 / 8 past its weight ring"
            cbs += [sh(0, xring, core_ranges=crs(own_sets[1] + own_sets[2]))]
            cbs += [alias(7, xring, 0, ttnn.bfloat16, n7, r4), alias(8, xring, n7, cfg.x_dt, n8, r4)]
            # Only the hub uses these pages. The feeder has its own CBs at the same addresses.
            hub7, hub8 = n7, n8
            if hub_x:
                hub7 = 2 * sc.fk_feed_xa * BK * TILE_BYTES[ttnn.bfloat16]
                hub8 = 2 * sc.fk_feed_xa * BK * xtile
                assert hub7 + hub8 <= K * SLOT_MAX * wtile
            cbs += [alias(7, wring, 0, ttnn.bfloat16, hub7, hub), alias(8, wring, hub7, cfg.x_dt, hub8, hub)]
            if feed:  # (the feeders' gather / tilize CBs at the weight ring's address: allocated on every core, used
                # only on the group's)
                sp = crs(spares)
                assert nf7 + nf8 <= K * SLOT_MAX * wtile, "the feeder's CB 7 / 8 past the weight ring"
                cbs += [alias(7, wring, 0, ttnn.bfloat16, nf7, sp), alias(8, wring, nf7, cfg.x_dt, nf8, sp)]
                f_rt, fc_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for g, gr in enumerate(gl):
                    x, y = spares[pm[g]]
                    cx = [noc(mesh, *gr[NR * k])[0] for k in range(NCOL)]
                    ry = [noc(mesh, *gr[k])[1] for k in range(NR)]
                    f_rt[x][y] = (
                        [g, E]
                        + cx
                        + ry
                        + [x_t.buffer_address(), idx_t.buffer_address()]
                        + [
                            counts_t.buffer_address(),
                            tab_t.buffer_address(),
                            fst.buffer_address(),
                        ]
                    )
                    fc_rt[x][y] = [E, fst.buffer_address()]
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=kernel("fk_feed.cpp"),
                        core_ranges=sp,
                        compile_time_args=[NXR, sc.fk_feed_xa, XB, BK, xtile, xring.buffer_address()]
                        + [xflags2.buffer_address(), xcnt.buffer_address(), scr.buffer_address(), KTD, NS]
                        + [hring.buffer_address(), hflags.buffer_address(), hcolf.buffer_address()]
                        + [hcred.buffer_address(), hcnt.buffer_address(), htile, cnt_base, tab_base, idx_addr]
                        + [cfg.RMAX, cfg.nexp, cfg.H * 2, sc.fk_feed_reads, TB]
                        + [a for t in (x_t, idx_t, counts_t, tab_t) for a in accessor_ct(t)],
                        runtime_args=f_rt,
                        defines=[("FEED_ROLE", "0")] + mclink_defines(),
                        config=dm(0),
                    )
                )
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=kernel("fk_feed.cpp"),
                        core_ranges=sp,
                        compile_time_args=[FW, cnt_base, tab_base + 64],
                        defines=[("FEED_ROLE", "1")],
                        runtime_args=fc_rt,
                        config=ttnn.ComputeConfigDescriptor(
                            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True
                        ),
                    )
                )
        else:
            cbs += [sh(0, xring), cb(7, ttnn.bfloat16, sc.fk_xrm * BK, cset), cb(8, cfg.x_dt, XST * BK, cset)]
        sems = [ttnn.SemaphoreDescriptor(id=s_, core_ranges=cset, initial_value=0) for s_ in range(4)]
        p = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        if not nofab:
            # The two one-way lanes of a pair run in opposite directions. Worker j
            # sends weights through its own mux and credits through its partner.
            # The hub (j=24) connects and closes like the workers but sends no weights.
            if sc.striped:
                assert oneway and GC == 25 and sc.NL == 1
            widths = ((GC + 1) // 2, GC // 2) if sc.striped else (GC,)
            configs = [
                mux2.Config(
                    mesh_device=mesh,
                    num_channels=count,
                    num_buffers_per_channel=sc.nbuf,
                    channel_buffer_size_bytes=mux_buf,
                    base_l1_address=ttnn.get_allocator_base_address(mesh, ttnn.BufferType.L1),
                    num_header_only_channels=count if oneway else 0,
                )
                for count in widths
            ]
            for g in range(G):
                if oneway:
                    assert ln[g ^ 1][1] == ln[g][1] and nxt[g ^ 1][0] == nxt[g][1]
                for port in range(nmux):
                    dst, link = mux_route(sc, nxt[g], ln[g][1], port)
                    mux2.add_to_program(
                        mesh_device=mesh,
                        program_descriptor=p,
                        config=configs[port if sc.striped else 0],
                        mux_logical_core=ttnn.CoreCoord(*mux_at(g, port)),
                        source_node_id=node(mesh, me_rc),
                        destination_node_id=node(mesh, dst),
                        link_index=link,
                        forwarder_noc=ttnn.NOC.RISCV_0_default,
                    )
            for g in range(G):
                for j, (x, y) in enumerate(gl[g]):
                    channel, port = divmod(j, len(widths))
                    conns = [mux_at(g, port), mux_at(g ^ 1, port) if oneway else mux_at(g, 1)]
                    rt = p.kernels[rd_idx[(g, role(j))]].runtime_args[x][y]
                    for d, m in enumerate(conns):
                        rt.extend(
                            mux2.client_runtime_args(
                                config=configs[port],
                                mux_virtual_core=mesh.worker_core_from_logical_core(ttnn.CoreCoord(*m)),
                                logical_channel_id=channel + (widths[port] if oneway and d else 0),
                                flow_control_semaphore_id=2 * d,
                                teardown_semaphore_id=2 * d + 1,
                            )
                        )
        mc = ttnn.MeshCoordinate(*me_rc)
        mpd[ttnn.MeshCoordinateRange(mc, mc)] = p
    io = [x_t, idx_t, counts_t, ws_t, tab_t, wring, warr, cred, freew, hring, hflags, hcolf, hcred, xring, xflags]
    io += [xfun, xcnt, xc0, scr, counts_l1, idx_l1, table_l1, st, out_t, hcnt, ysh, dest_t]
    io += [xflags2, fst] if feed else []
    return mpd, io, st
