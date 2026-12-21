# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The expert stream: every chip computes every routed expert on its own tokens while the experts' weights travel
around the mesh.

Each chip holds 1 / N of the experts in DRAM (its "own" experts). The chip's routed-expert cores form G groups of 5 x 5
(config.GroupConfig); group g serves lane g: one Hamiltonian cycle of the mesh on one link (bidirectional lanes:
experts travel both ways round it; one-way lanes: two lanes a (cycle, link), one a direction). Core j of a group holds
slice j of whichever expert its group is computing (weights.slice_layout), in one of K weight slots (the same L1
address on every core and chip). A chip's own experts are read from DRAM into a slot; every expert is forwarded on by
the group cores themselves, packet by packet, into the same core and slot of the next chip on the lane, through the
group's fabric mux of that direction. A static schedule (schedule.py) fixes, per chip and slot, the experts it holds in
turn and the compute order; a slot's next occupant is only sent once the slot has freed its previous one (a credit
back one hop), and every wait is on an earlier event of the schedule's model, so the lanes cannot deadlock.

Per expert, a group computes gate/up -> SwiGLU -> down on the expert's tokens (the head's token lists):
- x: core (c, r) gathers the expert's token rows q with q % 5 == c (its K slice, from the row-major x in DRAM),
  tilizes them and sends each to the 5 cores of its row (the row's K slice).
- gate/up: core (c, r) computes the partials of its column's 4 pairs over its K slice (8 tiles a row) and sends them
  to the column's 4 owners; owner (c, r < 4) folds the 5 partials of pair 4 c + r, applies SwiGLU and sends its h
  tile to the group's hub (core 0), which multicasts each h row (20 tiles) to the whole group.
- down: each core computes its down columns of every h row and writes its part of each row straight to the token's
  result row (row-major, posted writes, fenced at the end).

NoC rule: inside a group's rectangle NOC0 carries only transfers that stay in the rectangle (the BRISC's: x rows east,
partials and landing credits south, the hub's multicasts); everything that crosses its border (DRAM, the fabric, the
transfers west / north) goes on NOC1 from the NCRISC. Kernels a group core: stream_writer.cpp (BRISC, NOC0),
stream_reader.cpp (NCRISC, NOC1), stream_compute.cpp; a fabric mux V2 (tt_fabric_mux_v2.cpp: forwarder on NOC0,
manager) on each of the group's mux cores.

Core layout (StreamConfig.origins / mux_cols / mux_rows): group rectangles in logical columns 1-5 and 7-11 (each block
NoC contiguous), rows 0-4 / 5-9; each rectangle's mux cores in the column just west of it. place_lanes() puts each
chip's lanes on the rectangles by the ethernet cores they send on; a lane's core j sends to / credits the lane's core j
on the neighbouring chips wherever those chips put the lane."""

import dataclasses
import itertools
import os

import torch
from loguru import logger

import ttnn
from models.demos.weight_streaming.common import (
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
from models.demos.weight_streaming.config import NCOL, NR, NW, OWN_ROWS, PAYLOAD, GroupConfig, StreamConfig
from models.demos.weight_streaming.schedule import lanes
from models.demos.weight_streaming.weights import chunk_base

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
    nmux = 1 if sc.oneway and not sc.striped else 2
    rows = [list(r) for r in sc.mux_rows]
    used = [(q, d) for q in range(len(rows)) for d in range(nmux)]
    hits = [(q, d) for q, d in used if rows[q][d] in bad]
    if not hits:
        return sc
    msg = f"DRAM NOC1 endpoint rows {sorted(bad)}: muxes (rectangle, direction) {hits} on them, mux_rows {sc.mux_rows}"
    if sc.mux_rows_fit == "warn":
        logger.warning(f"WSY {msg} (mux_rows_fit warn: kept)")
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
    logger.info(f"WSY {msg} -> moved to {out}")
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
    from .schedule import lane_cycles

    cyc = next([tuple(v) for v in c] for c in lane_cycles(ln[g]) if rc in c)
    i = cyc.index(rc)
    return cyc[(i + 1) % len(cyc)], cyc[(i - 1) % len(cyc)]


def mux_route(sc, neighbours, link, port):
    """Use the same destination and link for port placement and program creation."""
    return (neighbours[0], port) if sc.striped else (neighbours[port], link)


def lane_placement(mesh, cfg: GroupConfig, sc: StreamConfig):
    """Chip rc -> perm: lane g's cores on rc are rectangle perm[g] (group_cores(sc, perm[g])); place_lanes, or the
    identity without sc.place. The head (head.py side_rows) places result rows by it too."""
    R, Cn = tuple(mesh.shape)
    G, nmux = cfg.G, 1 if sc.oneway and not sc.striped else 2
    ln = lanes((R, Cn), sc)
    chips = [(r, c) for r in range(R) for c in range(Cn)]
    perm = {rc: tuple(range(G)) for rc in chips}
    if sc.place:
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
                [eth_x(mesh, mcfg, rc, *mux_route(sc, lane_neighbours(ln, g, rc), ln[g][1], d)) for d in range(nmux)]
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
def build_stream(
    mesh, cfg: GroupConfig, sc: StreamConfig, x_t, idx_t, counts_t, ws_t, out_t, tab_t, T, dest_t, fence_row
):
    """The stream's mesh program; returns (mesh program, io tensors, stamps). T: schedule.make_tables(); x_t the tokens
    row-major [TX, H]; idx_t / dest_t the experts' token lists and result-row lists [nexp, RMAX 32] uint32; counts_t the
    experts' row counts; ws_t the chip's own experts (weights.slice_layout); out_t the row-major result buffer
    [rows, H]; fence_row: the first of out_t's spare rows (one a DRAM bank) the posted row writes' fence rewrites."""
    if cfg.fk:
        return build_stream_fk(mesh, cfg, sc, x_t, idx_t, counts_t, ws_t, out_t, tab_t, T, dest_t, fence_row)
    R, Cn = tuple(mesh.shape)
    G, GC = cfg.G, cfg.GC
    assert GC == NR * NCOL and cfg.PAIRS == OWN_ROWS * NCOL and cfg.KT == 120 and cfg.HT == 120
    ln = lanes((R, Cn), sc)
    nofab = (
        R * Cn == 1 or sc.replicas == "chip"
    )  # (config.chip_stream: every expert the chip's own, nothing forwarded, no muxes)
    assert nofab or len(ln[0][0]) >= 3, "lanes need cycles of 3+ chips"
    # (one-way lanes: group g's packets on its own mux (direction 0), its credits on header-only channels of its
    # partner g ^ 1's mux - the partner's direction 0 is g's direction 1; one mux a group)
    oneway = sc.oneway
    nmux = 1 if oneway else 2
    rects = [group_cores(sc, q) for q in range(G)]
    C = [c for gr in rects for c in gr]
    muxes = [(sc.mux_cols[q], sc.mux_rows[q][d]) for q in range(G) for d in range(nmux)]
    assert not set(muxes) & set(C)
    KTD, NS, LT, NH = cfg.PAIRS, cfg.NS, 2 * NR, OWN_ROWS * NCOL
    assert NS >= cfg.dn_lag + 1, "h ring below DN_LAG + 1 rows"
    DB = 4  # down block width
    K, E, TLW = T["K"], T["E"], T["TLW"]
    wtile, htile, xtile, ptile = (TILE_BYTES[d] for d in (cfg.w_dt, cfg.h_dt, cfg.x_dt, ttnn.bfloat16))
    # a weight slot holds the largest slice (row 4's: 20 x 8 gate/up + 20 x 8 down = 320 tiles)
    SLOT_MAX = max(cfg.row_geom(r)[1] * NW + KTD * cfg.row_geom(r)[2] for r in range(NR))
    assert sc.CHT * wtile <= PAYLOAD, f"a packet ({sc.CHT} x {wtile} B) past the router's payload (config.bfp8_stream)"

    # L1 tensors (the same address on every core and chip), in this order: the weight slots first (the reads from DRAM
    # land in them: 64 B aligned)
    w16 = lambda n: sharded_l1(mesh, C, [n, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)  # 16-B words
    wring = sharded_l1(mesh, C, [K * SLOT_MAX * 32, 32], cfg.w_dt, ttnn.TILE_LAYOUT)
    assert wring.buffer_address() % 64 == 0
    warr, cred, freew = w16(K), w16(2 * K), w16(K)  # a slot's arrived packets, credits a direction, freed occupants
    hring = sharded_l1(mesh, C, [NS * KTD * 32, 32], cfg.h_dt, ttnn.TILE_LAYOUT)
    # h: the hub's flag word a (slot, owner); a core's flag word a slot (word 5 s) set by the hub's multicast; HCRED
    # word 0 the hub's freed rows (at the owners); HCONS a word a core: the rows it consumed (at the hub)
    hflags, hcolf, hcred = w16(NS * NH), w16(NS * NCOL), w16(2 * NR)
    hcons = w16(GC)
    xring = sharded_l1(mesh, C, [sc.x_ring * 25 * 32, 32], cfg.x_dt, ttnn.TILE_LAYOUT)
    xflags, xcred = w16(sc.x_ring), w16(NCOL)  # a word a ring row; the row's consumed rows a column
    land = sharded_l1(mesh, C, [sc.land_slots * LT * 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT)
    lflags, lcred = w16(sc.land_slots * NR), w16(NR)  # a word a (slot, contributor); an owner's consumed slots
    pring = sharded_l1(mesh, C, [sc.part_ring * NW * 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT)
    scr = w16(20)  # the BRISC <-> NCRISC words (kernels/stream_writer.cpp)
    YD = YDEP_T * sc.y_ring  # CB 17 tiles a core
    ysh = sharded_l1(mesh, C, [YD * 32, 32], cfg.out_dt, ttnn.TILE_LAYOUT)  # CB 17 (the row writes: 64 B aligned)
    # DRAM -> L1 reads need the L1 address congruent to the DRAM one mod 64: 64-aligned landing spots inside these
    counts_l1 = sharded_l1(mesh, C, [1, 32 + max(4, cfg.nexp)], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    idx_l1 = sharded_l1(mesh, C, [8, 32], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)  # (ids, 2 list slots)
    table_l1 = sharded_l1(mesh, C, [1, TLW + 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    a64 = lambda a: (a + 63) // 64 * 64
    cnt_base, idx_addr, tab_base = (a64(t.buffer_address()) for t in (counts_l1, idx_l1, table_l1))
    st = stamps_tensor(mesh, C)  # (the compute's word 0 start, 63 end: stream_span_us)
    # WS_DBG=<json path> (scratch): each data-movement RISC's queue state rewritten every pass into a 1 KB L1 buffer a
    # core (STREAM_DBG; BRISC words 0 .., NCRISC 128 ..), and a JSON map of the protocol words and the groups' cores for
    # a hang dump read from the host
    dbg_path = os.environ.get("WS_DBG")
    dbg_l1 = sharded_l1(mesh, C, [8, 32], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32) if dbg_path else None
    dbg_defs = [("STREAM_DBG", str(dbg_l1.buffer_address()))] if dbg_path else []
    dbg_map = {"chips": []}

    # the muxes: fabric mux V2 (a forwarder and a manager RISC a core), one config a chip program; with one-way lanes
    # each mux also has GC header-only channels, the partner lane's credits
    mux_buf = 0 if nofab else fabric_mux.channel_buffer_size_bytes(mesh)
    reader_defs = ([("STREAM_NOFAB", "1")] if nofab else FABRIC_DEFINES) + [("STREAM_FENCE_ROW", str(fence_row))]
    # WS_PROF=1: every kernel charges its cycles to what it does / waits on, into stamp words 64 .. (stream_profile)
    prof_defs = [("STREAM_PROF", str(st.buffer_address()))] if os.environ.get("WS_PROF") == "1" else []
    # WS_ABL=<bits> (scratch ablation, timing only - wrong outputs): 1 down rows packed plain (no untilize), 2 no down
    # matmuls, 4 no gate/up matmuls, 8 no fold math, 32 no result-row writes, 64 no x-row reads
    if os.environ.get("WS_ABL"):
        prof_defs = prof_defs + [("STREAM_ABL", os.environ["WS_ABL"])]
    # WS_ROWTS=1 (scratch): per-row time stamps along the chain into stamp words 256 .. (kernels/rowts.hpp,
    # stream_rowts)
    if os.environ.get("WS_ROWTS") in ("1", "start", "mid", "end"):
        at = {"start": 0, "1": 1, "mid": 1, "end": 2}[os.environ["WS_ROWTS"]]
        prof_defs = prof_defs + [("STREAM_ROWTS", str(st.buffer_address())), ("STREAM_ROWTS_AT", str(at))]
    reader_defs += prof_defs
    # WS_SPLITW=1 (prototype): the far-half result rows written by the BRISC on NOC0 (stream_writer.cpp QY)
    split_defs = []
    if os.environ.get("WS_SPLITW") == "1":
        bx, by = noc(mesh, *rects[0][0])  # (the end barrier's counter: rectangle 0's core 0)
        split_defs = [
            ("STREAM_SPLITW", "1"),
            ("STREAM_YDST", str(idx_addr + 256)),
            ("STREAM_FENCE_ROW", str(fence_row)),
        ]
        split_defs += [("STREAM_BAR_X", str(bx)), ("STREAM_BAR_Y", str(by)), ("STREAM_NHUB", str(G))]
    reader_defs += [d for d in split_defs if d[0] != "STREAM_FENCE_ROW"]
    # WS_NOCSWAP=1 (scratch): every DRAM read on the BRISC's NOC0, the h multicast from the hub's NCRISC on NOC1 at core
    # 24 (kernels/stream_reader.cpp, stream_writer.cpp STREAM_SWAP); with the fabric its landings still enter the groups
    # on NOC1, the h multicast's NoC (the multi-chip wedge question)
    swap = os.environ.get("WS_NOCSWAP") == "1"
    assert not (swap and split_defs), "WS_NOCSWAP with WS_SPLITW: not supported"
    swap_defs = [("STREAM_SWAP", "1")] if swap else []
    # the hub's h multicast as one linked chain a row, each started after the previous one's acknowledgements
    # (BH-85: kernels/mclink.hpp; WS_MCLINK=0 the old unlinked multicasts back to back)
    dbg_defs = dbg_defs + mclink_defines()
    reader_defs += swap_defs + dbg_defs
    if sc.x_reads:
        assert 1 <= sc.x_reads <= 32, sc.x_reads
        reader_defs = reader_defs + [("STREAM_XW", str(sc.x_reads))]
    mesh_id = 0 if nofab else int(node(mesh, (0, 0)).mesh_id)
    dm = lambda risc: ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0 if risc == 0 else ttnn.DataMovementProcessor.RISCV_1,
        noc=ttnn.NOC.RISCV_0_default if risc == 0 else ttnn.NOC.RISCV_1_default,
    )
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=cfg.math_fidelity, fp32_dest_acc_en=True)
    ch0, PKE = chunk_base(cfg, sc.CHT)
    accessor_ct = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    TB = TLW * 4  # a table's bytes
    owner = lambda j: cfg.core_geom(j)[6]
    own_sets = {own: [xy for gr in rects for j, xy in enumerate(gr) if owner(j) == own] for own in (1, 0)}

    neighbours = lambda g, rc: lane_neighbours(ln, g, rc)

    # lane g's cores on chip rc: rectangle perm[rc][g]
    chips = [(r, c) for r in range(R) for c in range(Cn)]
    perm = lane_placement(mesh, cfg, sc)

    mpd = ttnn.MeshProgramDescriptor()
    for me_rc in chips:
        pm = perm[me_rc]
        gl = [rects[pm[g]] for g in range(G)]  # lane g's cores on this chip
        mux_at = lambda g, d: (sc.mux_cols[pm[g]], sc.mux_rows[pm[g]][d])
        kernels, rd_idx, nxt = [], {}, {}
        dbg_chip = {"rc": list(me_rc), "chip_id": 0 if nofab else int(node(mesh, me_rc).chip_id), "groups": []}
        if dbg_path:
            dbg_chip["device_id"] = int(mesh.get_device_id(ttnn.MeshCoordinate(*me_rc)))
        dbg_map["chips"].append(dbg_chip)
        for g, gr in enumerate(gl):
            link = ln[g][1]
            nxt[g] = neighbours(g, me_rc)
            nid = [0, 0] if nofab else [int(node(mesh, nxt[g][d]).chip_id) for d in range(2)]
            dbg_chip["groups"].append(
                {"g": g, "rect": int(pm[g]), "next": [list(nxt[g][d]) for d in range(2)], "next_chip_id": nid}
                | {"cores": [[j, *xy, *noc(mesh, *xy)] for j, xy in enumerate(gr)]}
            )
            assert max(nid) < 256

            def remote(d, j, g=g):  # lane g's core j on the direction-d neighbour, x | y << 8, above the chip id
                q = noc(mesh, *rects[perm[nxt[g][d]][g]][j])
                return (q[0] | q[1] << 8) << 8

            cx = [noc(mesh, *gr[NR * k])[0] for k in range(NCOL)]  # the group's NoC columns and rows
            ry = [noc(mesh, *gr[k])[1] for k in range(NR)]
            (hx0, hy0), (hx1, hy1) = noc(mesh, *gr[0]), noc(mesh, *gr[-1])
            assert (hx1 - hx0, hy1 - hy0) == (NCOL - 1, NR - 1), "a group rectangle NoC contiguous"
            for own in (1, 0):  # (owners and row 4 build with their own slice geometry)
                sub = [(j, xy) for j, xy in enumerate(gr) if owner(j) == own]
                _, ksl, dc = cfg.row_geom(0 if own else OWN_ROWS)
                wr_rt, rd_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for j, (x, y) in sub:
                    _, _, k0, _, ds, _, _ = cfg.core_geom(j)
                    wr = [j, E] + cx + ry + [hx0, hy0, hx1, hy1] + ([out_t.buffer_address(), ds] if split_defs else [])
                    if swap:
                        wr += [x_t.buffer_address(), idx_t.buffer_address(), ws_t.buffer_address()]
                        wr += [dest_t.buffer_address(), k0, ch0[j]]
                    wr_rt[x][y] = wr
                    rd = [j, g, E, out_t.buffer_address(), ds, mesh_id, nid[0] | remote(0, j), nid[1] | remote(1, j)]
                    rd += cx + ry + [x_t.buffer_address(), idx_t.buffer_address(), counts_t.buffer_address(), k0]
                    rd_rt[x][y] = rd + [tab_t.buffer_address(), ws_t.buffer_address(), ch0[j], dest_t.buffer_address()]
                    # (then the mux client args, below)
                cs = crs([xy for _, xy in sub])
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=kernel("stream_writer.cpp"),
                        core_ranges=cs,
                        compile_time_args=[ksl, own, sc.x_ring, xring.buffer_address(), xflags.buffer_address()]
                        + [xcred.buffer_address(), xtile, sc.land_slots, land.buffer_address(), lflags.buffer_address()]
                        + [lcred.buffer_address(), ptile, scr.buffer_address(), KTD, NS, hring.buffer_address()]
                        + [hflags.buffer_address(), htile, cnt_base, tab_base, hcons.buffer_address()]
                        + [hcolf.buffer_address()]
                        + ([dc] + accessor_ct(out_t) if split_defs else [])
                        + (
                            [K, wring.buffer_address(), warr.buffer_address(), freew.buffer_address(), sc.CHT, wtile]
                            + [PKE, sc.own_reads, cfg.RMAX, cfg.H * 2, idx_addr, dc, sc.x_reads, hcred.buffer_address()]
                            + [a for t in (x_t, idx_t, ws_t, dest_t) for a in accessor_ct(t)]
                            if swap
                            else []
                        ),
                        runtime_args=wr_rt,
                        defines=prof_defs + split_defs + swap_defs + dbg_defs,
                        config=dm(0),
                    )
                )
                rd_idx[(g, own)] = len(kernels)
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=kernel("stream_reader.cpp"),
                        core_ranges=cs,
                        compile_time_args=[ksl, dc, own, sc.x_ring, xring.buffer_address(), xflags.buffer_address()]
                        + [xcred.buffer_address(), xtile, sc.land_slots, land.buffer_address(), lflags.buffer_address()]
                        + [lcred.buffer_address(), ptile, sc.part_ring, pring.buffer_address(), scr.buffer_address()]
                        + [KTD, NS, hring.buffer_address(), hflags.buffer_address(), hcolf.buffer_address()]
                        + [hcred.buffer_address(), hcons.buffer_address(), htile, K, wring.buffer_address()]
                        + [warr.buffer_address(), cred.buffer_address(), freew.buffer_address(), sc.CHT, wtile, PKE]
                        + [sc.own_reads, cnt_base, tab_base, TB, cfg.RMAX, cfg.H * 2, idx_addr, cfg.nexp, cfg.HT]
                        + [sc.nbuf]
                        + [a for t in (out_t, x_t, idx_t, counts_t, tab_t, ws_t, dest_t) for a in accessor_ct(t)],
                        runtime_args=rd_rt,
                        defines=reader_defs,
                        config=dm(1),
                    )
                )
        cp_rt = {own: ttnn.RuntimeArgs() for own in (1, 0)}
        for g, gr in enumerate(gl):
            for j, (x, y) in enumerate(gr):
                cp_rt[1 if owner(j) else 0][x][y] = [st.buffer_address(), j, E]
        cbs = []
        for own in (1, 0):
            cs = crs(own_sets[own])
            _, ksl, dc = cfg.row_geom(0 if own else OWN_ROWS)
            wgu, wdn = ksl * NW, KTD * dc
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=kernel("stream_compute.cpp"),
                    core_ranges=cs,
                    compile_time_args=[ksl, KTD, dc, DB, cnt_base, NW, sc.fold_lag, sc.tilize_ahead, own]
                    + [tab_base + 64, cfg.dn_lag],
                    named_compile_time_args=activation_named_args(),
                    runtime_args=cp_rt[own],
                    defines=prof_defs,
                    config=ccfg,
                )
            )
            sh = ttnn.cb_descriptor_from_sharded_tensor
            cbs += [
                sh(0, xring, total_size=sc.x_ring * ksl * xtile, core_ranges=cs),
                sh(1, wring, total_size=K * wgu * wtile, core_ranges=cs),
                sh(3, wring, address_offset=K * wgu * wtile, total_size=K * wdn * wtile, core_ranges=cs),
                cb(7, ttnn.bfloat16, cfg.XRM * ksl, cs),
                cb(8, cfg.x_dt, (sc.tilize_ahead // NCOL + 3) * ksl, cs),
                sh(17, ysh, total_size=YD * TILE_BYTES[cfg.out_dt], core_ranges=cs),
            ]
        cset = crs(C)
        cbs += [
            ttnn.cb_descriptor_from_sharded_tensor(2, hring),
            ttnn.cb_descriptor_from_sharded_tensor(4, land),
            cb(16, cfg.h_dt, 2, cset),
            ttnn.cb_descriptor_from_sharded_tensor(18, pring),
        ]
        ms = [mux_at(g, d) for g in range(G) for d in range(nmux)]
        # semaphores 0 / 1: a group core's direction-0 connection (flow control, teardown), 2 / 3 its direction-1 one
        sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cset, initial_value=0) for s in range(4)]
        p = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        if not nofab:  # (the muxes and their clients' RT args)
            mc2 = mux2.Config(
                mesh_device=mesh,
                num_channels=GC,
                num_buffers_per_channel=sc.nbuf,
                channel_buffer_size_bytes=mux_buf,
                # (at the L1 allocator base, as the V1 mux was: the stream's L1 tensors leave too little circular-buffer
                # space for the map in program-local L1, and none of them has shards on the mux cores)
                base_l1_address=ttnn.get_allocator_base_address(mesh, ttnn.BufferType.L1),
                num_header_only_channels=GC if oneway else 0,
            )
            for g in range(G):
                for d in range(nmux):
                    mux2.add_to_program(
                        mesh_device=mesh,
                        program_descriptor=p,
                        config=mc2,
                        mux_logical_core=ttnn.CoreCoord(*mux_at(g, d)),
                        source_node_id=node(mesh, me_rc),
                        destination_node_id=node(mesh, nxt[g][d]),
                        link_index=ln[g][1],
                        forwarder_noc=ttnn.NOC.RISCV_0_default,
                    )
            # the mux clients, 12 RT words a direction: core j of lane g is channel j of the lane's direction-0 mux;
            # direction 1 is channel j of its direction-1 mux, or with one-way lanes header-only channel GC + j of the
            # partner lane's mux
            for g in range(G):
                if oneway:
                    assert ln[g ^ 1][1] == ln[g][1], "partner lanes on one link"
                conns = [(mux_at(g, 0), 0), (mux_at(g ^ 1, 0), GC) if oneway else (mux_at(g, 1), 0)]
                for j, (x, y) in enumerate(gl[g]):
                    rt = p.kernels[rd_idx[(g, 1 if owner(j) else 0)]].runtime_args[x][y]
                    for d, (m, ch0_) in enumerate(conns):
                        rt.extend(
                            mux2.client_runtime_args(
                                config=mc2,
                                mux_virtual_core=mesh.worker_core_from_logical_core(ttnn.CoreCoord(*m)),
                                logical_channel_id=ch0_ + j,
                                flow_control_semaphore_id=2 * d,
                                teardown_semaphore_id=2 * d + 1,
                            )
                        )
        mc = ttnn.MeshCoordinate(*me_rc)
        mpd[ttnn.MeshCoordinateRange(mc, mc)] = p
    io = [x_t, idx_t, counts_t, ws_t, tab_t, wring, warr, cred, freew, hring, hflags, hcolf, hcred, xring, xflags]
    io += [xcred, land, lflags, lcred, pring, scr, counts_l1, idx_l1, table_l1, st, out_t, hcons, ysh, dest_t]
    if dbg_path:
        import json

        io.append(dbg_l1)
        a = lambda t: int(t.buffer_address())
        dbg_map["addr"] = {"warr": a(warr), "cred": a(cred), "freew": a(freew), "scr": a(scr), "hflags": a(hflags)}
        dbg_map["addr"] |= {"hcolf": a(hcolf), "hcred": a(hcred), "hcons": a(hcons), "xflags": a(xflags)}
        dbg_map["addr"] |= {"xcred": a(xcred), "lflags": a(lflags), "lcred": a(lcred), "dbg": a(dbg_l1)}
        dbg_map["addr"] |= {"counts": cnt_base, "table": tab_base, "idx": idx_addr}
        dbg_map["dims"] = {"K": K, "NS": NS, "NH": NH, "NCOL": NCOL, "NR": NR, "GC": GC, "x_ring": sc.x_ring}
        dbg_map["dims"] |= {"land_slots": sc.land_slots, "swap": swap}
        with open(dbg_path, "w") as f:
            json.dump(dbg_map, f)
    return mpd, io, st


FEED_ST = []  # (fk_feed: the feeders' stamps of the last build - WS_FEEDPROF)


def build_stream_fk(
    mesh, cfg: GroupConfig, sc: StreamConfig, x_t, idx_t, counts_t, ws_t, out_t, tab_t, T, dest_t, fence_row
):
    """build_stream for full-K groups (GroupConfig.fk; kernels fk_writer.cpp, fk_reader.cpp, fk_compute.cpp): owner
    (c, r < 4) computes pair 4 c + r over the whole K and applies SwiGLU itself, row 4 runs only downs. Core (c, r)
    Core (c, r) gathers and tilizes K block r (GroupConfig.fk_bk tiles, fk_bkl the last) of the rows q with q % 5 == c (the K split's gather) and
    sends it into the hub's x ring. The NoC layout is WS_NOCSWAP's: every DRAM read and every send to the hub (core 24,
    east / south of every core) from the BRISC on NOC0; the hub's NCRISC multicasts each x row to the 20 owners and
    each h row to the group on NOC1, from that NoC's start corner - the group's only multicaster, each tree inside its
    rectangle, one linked chain at a time (BH-85); the cores count their consumed rows at the hub with atomic
    increments. Weights, lanes, muxes and the result rows as build_stream."""
    R, Cn = tuple(mesh.shape)
    G, GC = cfg.G, cfg.GC
    # any KT, HT and PAIRS <= 20 on the 5 x 5 group (GroupConfig.fk_bk / fk_bkl / fk_owner / fk_downs)
    BK, XB, BKL = cfg.fk_bk, NR, cfg.fk_bkl
    NOWN = cfg.fk_nown  # (owner rows: 5 when PAIRS > 20)
    assert GC == NR * NCOL and 1 <= BKL <= BK, (GC, cfg.PAIRS, BK, BKL)
    ln = lanes((R, Cn), sc)
    nofab = R * Cn == 1 or sc.replicas == "chip"
    assert nofab or len(ln[0][0]) >= 3, "lanes need cycles of 3+ chips"
    oneway = sc.oneway
    nmux = 1 if oneway and not sc.striped else 2
    rects = [group_cores(sc, q) for q in range(G)]
    C = [c for gr in rects for c in gr]
    muxes = [(sc.mux_cols[q], sc.mux_rows[q][d]) for q in range(G) for d in range(nmux)]
    assert not set(muxes) & set(C)
    KTD, NS, NH, NXR = cfg.PAIRS, cfg.NS, NOWN * NCOL, sc.fk_x_ring
    # (fk_feed: rectangle q's feeder, the mux column's core on the rectangle's top row; the state it shares with the
    # group - h ring and its words, XCNT, scratch, counts, table, lists - is allocated on it too, same address)
    feed = sc.fk_feed
    spares = [(sc.mux_cols[q], sc.origins[q][1]) for q in range(G)] if feed else []
    assert not set(spares) & set(C + muxes), "a feeder on a group or mux core"
    assert not feed or (sc.fk_t4 and 1 <= sc.fk_feed_xa < XB and BKL == BK and NOWN < NR)
    CS = C + spares
    assert NS >= cfg.dn_lag + 1, "h ring below DN_LAG + 1 rows"
    K, E, TLW = T["K"], T["E"], T["TLW"]
    wtile, htile, xtile = (TILE_BYTES[d] for d in (cfg.w_dt, cfg.h_dt, cfg.x_dt))
    # a core's role, the key its kernels are built for: (owner, down columns, the tiles of the x block it tilizes, the
    # x hub) - the x hub (core GC - 1) holds no weights and runs no downs. H 3840, I 640: owners (1, 3, 24), row 4
    # (0, 15, 24), the hub (0, 0, 24, True)
    dcs = cfg.fk_downs()

    def til_w(j):  # (fk_t4: core (c, 4) tilizes block c; else core (c, r) block r)
        c, r = j // NR, j % NR
        b = (c if r == NR - 1 else -1) if sc.fk_t4 else r
        return BKL if b == XB - 1 else BK

    role = lambda j: (int(cfg.fk_owner(j)), dcs[j], til_w(j), j == GC - 1)
    ROLES = sorted({role(j) for j in range(GC)})
    assert all(cfg.fk_owner(j) or dcs[j] for j in range(GC - 1)), f"a core with no work: {dcs}"
    jof = {own: next(j for j in range(GC) if role(j) == own) for own in ROLES}
    wgu = {own: cfg.slice_tiles(jof[own], sc.CHT)[1] for own in ROLES}  # (a slot's tiles, padded to whole packets)
    wdn = {own: cfg.slice_tiles(jof[own], sc.CHT)[3] for own in ROLES}
    SLOT_MAX = max(wgu[o] + wdn[o] for o in ROLES)
    ND = sum(1 for d in dcs if d)  # (the h rows' consumers)
    grp_defs = [("FK_NOWNERS", str(cfg.PAIRS)), ("FK_ND", str(ND)), ("FK_NOWN", str(NOWN))]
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
    # CB 17 tiles a core: whole down row tiles of its dc columns, ~YDT tiles (H 3840, I 640: 30, 10 owners' rows / 2
    # of row 4's)
    YDT = 15 * max(2, -(-8 * sc.y_ring // 15))
    ydep = lambda dc: dc * max(2, -(-YDT // dc)) if dc else 0
    ysh = sharded_l1(mesh, C, [max(ydep(d) for d in dcs) * 32, 32], cfg.out_dt, ttnn.TILE_LAYOUT)
    counts_l1 = sharded_l1(mesh, CS, [1, 32 + max(4, cfg.nexp)], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    idx_l1 = sharded_l1(mesh, CS, [8, 32], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    table_l1 = sharded_l1(mesh, CS, [1, TLW + 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    a64 = lambda a: (a + 63) // 64 * 64
    cnt_base, idx_addr, tab_base = (a64(t.buffer_address()) for t in (counts_l1, idx_l1, table_l1))
    st = stamps_tensor(mesh, C)
    dbg_path = os.environ.get("WS_DBG")
    dbg_l1 = sharded_l1(mesh, C, [8, 32], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32) if dbg_path else None
    dbg_defs = [("STREAM_DBG", str(dbg_l1.buffer_address()))] if dbg_path else []

    mux_buf = 0 if nofab else fabric_mux.channel_buffer_size_bytes(mesh)
    reader_defs = ([("STREAM_NOFAB", "1")] if nofab else FABRIC_DEFINES) + [("STREAM_FENCE_ROW", str(fence_row))]
    prof_defs = [("STREAM_PROF", str(st.buffer_address()))] if os.environ.get("WS_PROF") == "1" else []
    if os.environ.get("WS_ROWTS") in ("1", "start", "mid", "end"):
        at = {"start": 0, "1": 1, "mid": 1, "end": 2}[os.environ["WS_ROWTS"]]
        prof_defs = prof_defs + [("STREAM_ROWTS", str(st.buffer_address())), ("STREAM_ROWTS_AT", str(at))]
    dbg_defs = dbg_defs + mclink_defines()
    reader_defs += prof_defs + dbg_defs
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
    # (scratch: WS_FK_XW0 the h hub's (core 0) gather reads in flight; its BRISC loop is the longest)
    xw0_defs = [("FK_XW0", os.environ["WS_FK_XW0"])] if os.environ.get("WS_FK_XW0") else []
    # x gather reads in flight of core j of rectangle q (StreamConfig.fk_x_reads / fk_x_rows_top; core 0 FK_XW0)
    xr_core = lambda q, j: sc.fk_x_reads + (sc.origins[q][1] == 0 and j % NR < sc.fk_x_rows_top)
    if sc.fk_t4:
        t4r = sc.fk_t4_reads if isinstance(sc.fk_t4_reads, (list, tuple)) else [sc.fk_t4_reads] * G
        xr_core = lambda q, j: t4r[q] if j % NR == NR - 1 else 1
    t4_defs = [("FK_T4", "1")] if sc.fk_t4 else []
    t4_defs += [("FK_KO", os.environ["WS_FK_KO"])] if os.environ.get("WS_FK_KO") else []  # (scratch, timing only)
    if feed:
        t4_defs += [("FK_FEED", "1"), ("FK_XA", str(sc.fk_feed_xa)), ("FK_XFLAGS2", str(xflags2.buffer_address()))]
        FW = (XB - sc.fk_feed_xa) * BK  # (the feeder's tiles a row)
        nf7, nf8 = sc.fk_xrm * FW * TILE_BYTES[ttnn.bfloat16], sc.fk_feed_xst * FW * xtile
        fst = stamps_tensor(mesh, spares)
        FEED_ST.append(fst)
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
            # On a fast-dispatch QuietBox the eastern five columns span
            # one west column and four east columns. Both hubs split their sends.
            assert hy1 - hy0 == NR - 1 and (
                hx1 - hx0 == NCOL - 1 or (cx[1] > cx[0] + 1 and cx[-1] - cx[1] == NCOL - 2 and not feed)
            )
            for own in ROLES:
                sub = [(j, xy) for j, xy in enumerate(gr) if role(j) == own]
                dc = own[1]
                wr_rt, rd_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for j, (x, y) in sub:
                    _, _, k0, _, ds, _, _ = cfg.core_geom(j)
                    wr = [j, E] + cx + ry + [x_t.buffer_address(), idx_t.buffer_address()]
                    wr_rt[x][y] = wr + [ws_t.buffer_address(), ch0[j], xr_core(pm[g], j)]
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
                        + [tab_base, BK, XB, own[0], K, wring.buffer_address(), warr.buffer_address()]
                        + [freew.buffer_address(), sc.CHT, wtile, PKE, sc.own_reads, cfg.RMAX, cfg.H * 2, idx_addr]
                        + [sc.fk_x_reads, wgu[own], wdn[own], hcolf.buffer_address()]
                        + [a for t in (x_t, idx_t, ws_t) for a in accessor_ct(t)],
                        runtime_args=wr_rt,
                        defines=prof_defs
                        + dbg_defs
                        + xw0_defs
                        + t4_defs
                        + grp_defs
                        + [("FK_BKT", str(own[2])), ("FK_HHUB_DN", str(int(dcs[0] > 0)))]
                        + [("WS_RVC", os.environ.get("WS_RVC", "0"))]
                        + [
                            (d, "1") for d in os.environ.get("WS_RVC_ONLY", "").split(",") if d
                        ],  # (scratch: read_vc.hpp)
                        config=dm(0),
                    )
                )
                rd_idx[(g, own)] = len(kernels)
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=kernel("fk_reader.cpp"),
                        core_ranges=cs,
                        compile_time_args=[dc, own[0], NXR, xring.buffer_address(), xflags.buffer_address()]
                        + [xfun.buffer_address(), xtile, scr.buffer_address(), KTD, NS, hring.buffer_address()]
                        + [hflags.buffer_address(), hcolf.buffer_address(), hcred.buffer_address()]
                        + [hcnt.buffer_address(), htile, K, wring.buffer_address(), warr.buffer_address()]
                        + [cred.buffer_address(), freew.buffer_address(), sc.CHT, wtile, PKE]
                        + [cnt_base, tab_base, TB, cfg.RMAX, idx_addr, cfg.nexp, cfg.HT, sc.nbuf]
                        + [BK, XB, wgu[own], xcnt.buffer_address(), xc0.buffer_address()]
                        + [a for t in (out_t, counts_t, tab_t, dest_t) for a in accessor_ct(t)],
                        runtime_args=rd_rt,
                        defines=reader_defs + grp_defs + [("FK_WDN", str(wdn[own]))],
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
            dc = own[1]
            DB = next(d for d in (4, 3, 2, 1) if dc % d == 0)
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=kernel("fk_compute.cpp"),
                    core_ranges=cs,
                    compile_time_args=[
                        own[0],
                        KTD,
                        dc,
                        DB,
                        cnt_base,
                        sc.fk_tl,
                        tab_base + 64,
                        cfg.dn_lag,
                        BK,
                        XB,
                        XST * own[2],  # (CB 8 pages: whole blocks of this core's BKT)
                    ],
                    named_compile_time_args=activation_named_args(),
                    runtime_args=cp_rt[own],
                    defines=prof_defs
                    + t4_defs
                    + [("FK_ROWMOP", os.environ.get("WS_FK_ROWMOP", "1"))]
                    + [("FK_BKT", str(own[2])), ("FK_BKL", str(BKL))]
                    + [("FK_WGU", str(wgu[own])), ("FK_WDN", str(wdn[own]))],
                    config=ccfg,
                )
            )
            if dc:
                cbs += [
                    sh(3, wring, address_offset=K * wgu[own] * wtile, total_size=K * wdn[own] * wtile, core_ranges=cs),
                    sh(17, ysh, total_size=ydep(dc) * TILE_BYTES[cfg.out_dt], core_ranges=cs),
                ]
            if own[0]:
                cbs.append(sh(1, wring, total_size=K * wgu[own] * wtile, core_ranges=cs))
        cset = crs(C)
        cbs += [sh(2, hring, core_ranges=cset), cb(16, cfg.h_dt, 2, cset)]
        # CB 7 / 8: whole x blocks of the core's own block width (fk_bkl for the last block's tilizers)
        n78 = lambda w: (sc.fk_xrm * w * TILE_BYTES[ttnn.bfloat16], XST * w * xtile)
        n7, n8 = n78(BK)
        if sc.fk_t4:
            # row 4 tilizes, the owners do not: row 4's gather / tilize CBs live in its x ring (row 4 takes no x rows),
            # the hub's in its weight ring (it holds no weights), so neither is in the static CB region
            def alias(i, t, off, dt, n, cr):
                d = sh(i, t, address_offset=off, total_size=n, core_ranges=cr)
                d.format_descriptors = [
                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=TILE_BYTES[dt])
                ]
                return d

            at = lambda f: [xy for gr in rects for j, xy in enumerate(gr) if f(j)]
            r4, hub = crs(at(lambda j: j % NR == NR - 1 and j != GC - 1)), crs(at(lambda j: j == GC - 1))
            assert n7 + n8 <= K * SLOT_MAX * wtile, "the hub's CB 7 / 8 past its weight ring"
            cbs += [sh(0, xring, core_ranges=crs(at(lambda j: cfg.fk_owner(j) or j == GC - 1)))]
            if NOWN < NR:
                assert n7 + n8 <= NXR * XB * BK * xtile, "row 4's CB 7 / 8 past its x ring"
                cbs += [alias(7, xring, 0, ttnn.bfloat16, n7, r4), alias(8, xring, n7, cfg.x_dt, n8, r4)]
            else:  # (row 4 owns pairs: its x ring takes x rows, so its CB 7 / 8 are static)
                cbs += [cb(7, ttnn.bfloat16, sc.fk_xrm * BK, r4), cb(8, cfg.x_dt, XST * BK, r4)]
            h7, h8 = n78(BKL)  # (the hub tilizes the last block)
            cbs += [alias(7, wring, 0, ttnn.bfloat16, h7, hub), alias(8, wring, h7, cfg.x_dt, h8, hub)]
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
                        defines=[("FEED_ROLE", "0")]
                        + mclink_defines()
                        + ([("FEED_KO", "1")] if os.environ.get("WS_FEED_KO") else []),  # (scratch)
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
            cbs += [sh(0, xring)]
            for w in sorted({o[2] for o in ROLES}):
                cw = crs([xy for o in ROLES if o[2] == w for xy in own_sets[o]])
                cbs += [cb(7, ttnn.bfloat16, sc.fk_xrm * w, cw), cb(8, cfg.x_dt, XST * w, cw)]
        sems = [ttnn.SemaphoreDescriptor(id=s_, core_ranges=cset, initial_value=0) for s_ in range(4)]
        p = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        if not nofab:
            if sc.striped:
                assert oneway and GC == 25 and sc.NL == 1
            # (striped: the group's cores alternate between two muxes, each with half the channels)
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
                    # direction 0 through this lane's mux; direction 1 (one-way: the credits) through the partner lane's
                    conns = [mux_at(g, port), mux_at(g ^ 1, port) if oneway else mux_at(g, 1)]
                    rt = p.kernels[rd_idx[(g, role(j))]].runtime_args[x][y]
                    for d, m in enumerate(conns):
                        rt.extend(
                            mux2.client_runtime_args(
                                config=configs[port],
                                mux_virtual_core=mesh.worker_core_from_logical_core(ttnn.CoreCoord(*m)),
                                # (one-way: the partner's header-only channels follow its full-size ones)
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
    if dbg_path:  # (WS_DBG: the debug words' address and each chip's group cores, for a hang dump)
        import json

        a = lambda t: int(t.buffer_address())
        dm_ = {"dbg": a(dbg_l1), "hcnt": a(hcnt), "xcnt": a(xcnt), "hflags": a(hflags), "scr": a(scr), "NS": NS}
        dm_["cores"] = [
            [int(mesh.get_device_id(ttnn.MeshCoordinate(*rc))), g, j, x, y]
            for rc in chips
            for g, gr in enumerate([rects[perm[rc][g]] for g in range(G)])
            for j, (x, y) in enumerate(gr)
        ]
        dm_["roles"] = {str(j): list(role(j)) for j in range(GC)}
        with open(dbg_path, "w") as f:
            json.dump(dm_, f)
    if dbg_path:
        io.append(dbg_l1)
    return mpd, io, st


# WS_PROF stamp layout (kernels: stream_reader.cpp, stream_writer.cpp, stream_compute.cpp): NCRISC queue i busy
# cycles / calls with work at words 64 + 2i / 65 + 2i, idle cycles at 96 + i, total 120, loop passes 121; BRISC queue i
# at 128 + 2i / 129 + 2i, idle 140 + i, total 150; TRISC wait / section slots at 160 (UNPACK), 176 (MATH), 192 (PACK)
PROF_NC = (
    "qw w->cb",
    "qf fwd",
    "qr free",
    "qb x land",
    "ql land",
    "qp part",
    "qh h",
    "qz hcred",
    "qy rows",
    "qx x out",
)
PROF_NC += ("q1 x gath", "qa h->hub", "qo own rd")
PROF_BR = ("qx x out", "qp part", "qc cred", "qm mcast")
PROF_TR = ("gu_w wait", "x wait", "h wait", "dn_w wait", "land wait", "tilize", "dn_w pop", "gu block", "dn block")
PROF_TR += ("fold", "p space", "y space", "h space")


def stream_profile(st, ci, clk):
    """WS_PROF=1: chip ci's per-queue / per-wait times, mean / max over the group cores in us, as log text."""
    s = ttnn.to_torch(ttnn.get_device_tensors(st)[ci]).to(torch.int64) & 0xFFFFFFFF
    s = s.reshape(-1, 512)
    us = s.double() / clk
    mm = lambda v: f"{float(v.mean()):.0f}/{float(v.max()):.0f}"
    nc = " ".join(
        f"[{n}: busy {mm(us[:, 64 + 2 * i])} n {float(s[:, 65 + 2 * i].double().mean()):.0f} idle "
        f"{mm(us[:, 96 + i])}]"
        for i, n in enumerate(PROF_NC)
    )
    br = " ".join(f"[{n}: busy {mm(us[:, 128 + 2 * i])} idle {mm(us[:, 140 + i])}]" for i, n in enumerate(PROF_BR))
    tr = " | ".join(
        f"{t}: " + " ".join(f"{n} {mm(us[:, b + i])}" for i, n in enumerate(PROF_TR)) + f" total {mm(us[:, b + 15])}"
        for t, b in (("UNPACK", 160), ("MATH", 176), ("PACK", 192))
    )
    # by role (a core's row r in its 5 x 5 group, from the stamps' shard grid: owners r < 4, row 4, the hub at j 0 or 24
    # with WS_NOCSWAP): mean / max of the unpacker's sections and waits, the packer's fold / result-row space, the
    # NCRISC's row writes
    cores = ttnn.corerange_to_cores(st.memory_config().shard_spec.grid, row_wise=True)
    role = []
    for c in cores:
        ox, oy = (1 if c.x < 7 else 7), (0 if c.y < 5 else 5)
        j = (c.x - ox) * NR + (c.y - oy)
        role.append("hub" if j in (0, NR * NCOL - 1) else ("owner" if c.y - oy < OWN_ROWS else "row4"))
    keys = (("total", 175), ("gu blk", 167), ("dn blk", 168), ("h wait", 162), ("land wait", 164), ("x wait", 161))
    keys += (("PK fold", 201), ("PK y space", 203), ("NC rows", 80))
    by = []
    for rl in ("owner", "row4", "hub"):
        idx = torch.tensor([i for i, r in enumerate(role) if r == rl][: us.shape[0]])
        if len(idx):
            v = us[idx]
            by.append(f"{rl} ({len(idx)}): " + " ".join(f"{k} {mm(v[:, w])}" for k, w in keys))
    # by group (rectangle origin): the compute's waits, the data-movement queues' busy time (mean / max us)
    grp = {}
    for i, c in enumerate(cores[: us.shape[0]]):
        grp.setdefault(((1 if c.x < 7 else 7), (0 if c.y < 5 else 5)), []).append(i)
    gk = (("total", 175), ("x wait", 161), ("h wait", 162), ("land wait", 164), ("gu blk", 167), ("dn blk", 168))
    gk += (("PK y space", 203),) + tuple(
        (f"NC {n}", 64 + 2 * i) for i, n in enumerate(PROF_NC) if i in (1, 3, 4, 5, 6, 8, 9, 10, 12)
    )
    gk += tuple((f"BR {n}", 128 + 2 * i) for i, n in enumerate(PROF_BR))
    gl = []
    for key in sorted(grp):
        v = us[torch.tensor(grp[key])]
        gl.append(f"group {key}: " + " ".join(f"{k} {mm(v[:, w])}" for k, w in gk))
    return (
        f"NCRISC total {mm(us[:, 120])} passes {float(s[:, 121].double().mean()):.0f}: {nc}\n"
        f"  BRISC total {mm(us[:, 150])}: {br}\n  TRISC {tr}\n  ROLES "
        + " | ".join(by)
        + "\n  GROUPS "
        + "\n  GROUPS ".join(gl)
    )


def stream_rowts(st, ci, clk):
    """WS_ROWTS=1: chip ci's per-row chain (kernels/rowts.hpp) a group: for the window's 16 row tiles, each hop's time
    (the latest core's event minus the previous hop's latest), median over the rows, in us; and the row period (median
    spacing of the rows' first gate/up start). Log text."""
    s = ttnn.to_torch(ttnn.get_device_tensors(st)[ci]).to(torch.int64) & 0xFFFFFFFF
    s = s.reshape(-1, 512)
    cores = ttnn.corerange_to_cores(st.memory_config().shard_spec.grid, row_wise=True)
    grp = {}
    for i, c in enumerate(cores[: s.shape[0]]):
        grp.setdefault(((1 if c.x < 7 else 7), (0 if c.y < 5 else 5)), []).append(i)
    ev = lambda rows, e: s[rows, 256 + 16 * e : 256 + 16 * e + 16]  # [cores, 16 rows]
    ref = int(s[0, 256])
    rel = lambda v: ((v - ref + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
    hops = [("gu", 0, 1), ("part sent", 1, (6, 14)), ("landed", (6, 14), 7), ("fold", 7, 3), ("h->hub", 3, 11)]
    hops += [("hub wait", 11, 12), ("mcast", 12, 13), ("h in", 13, 9), ("dn wait", 9, 4), ("dn", 4, 5)]
    hops += [("written", 5, 10)]
    out = []
    for key in sorted(grp):
        rows = torch.tensor(grp[key])
        t = {}
        for e in range(15):
            v = ev(rows, e)
            ok = v != 0
            r = rel(v).double()
            t[e] = (torch.where(ok, r, torch.full_like(r, -1e18)).max(0).values, ok.any(0))
        lat = lambda e: t[e][0] if isinstance(e, int) else torch.maximum(t[e[0]][0], t[e[1]][0])
        g0 = rel(ev(rows, 0)).double()
        g0 = torch.where(ev(rows, 0) != 0, g0, torch.full_like(g0, 1e18)).min(0).values
        parts = []
        for name, a, b in hops:
            d = (lat(b) - (g0 if a == 0 and name == "gu" else lat(a))) / clk
            d = d[(d > -1e6) & (d < 1e6)]
            parts.append(f"{name} {float(d.median()):.1f}" if len(d) else f"{name} -")
        per = (g0[1:] - g0[:-1]) / clk
        per = per[(per > 0) & (per < 1e6)]
        tot = (lat(10) - g0) / clk
        tot = tot[(tot > 0) & (tot < 1e6)]
        gaps = " ".join(f"{float(x):.1f}" for x in (g0[1:] - g0[:-1]) / clk)
        bnd = []
        e15 = ev(rows, 15)
        for q in range(1, 16):
            has = e15[:, q] != 0
            if not bool(has.any()):
                continue
            col = lambda e, f: f(rel(ev(rows, e)[has, q]).double()) / clk
            base_t = float(t[1][0][q - 1]) / clk  # (the previous row's latest gate/up end)
            bnd.append(
                f"row {q}: prev gu end 0, entered {float(col(15, torch.min)) - base_t:.1f}..{float(col(15, torch.max)) - base_t:.1f}"
                f", x in {float(t[8][0][q]) / clk - base_t:.1f}, gu start {float(col(0, torch.min)) - base_t:.1f}"
                f"..{float(col(0, torch.max)) - base_t:.1f}, gu end {float(t[1][0][q]) / clk - base_t:.1f}"
            )
        out.append(f"group {key} boundaries: " + (" | ".join(bnd) if bnd else "none in the window"))
        out.append(
            f"group {key}: gaps [{gaps}] period {float(per.median()) if len(per) else 0:.1f} chain "
            f"{float(tot.median()) if len(tot) else 0:.1f} us = " + " + ".join(parts)
        )
    return "\n  ".join(out)


def rowts_spikes(st, ci, clk, top=3, NS=5):
    """WS_ROWTS: per group, the `top` largest row gaps traced back: the first core to start the late row, the down it
    ran in the gap, and that down row's h chain with the latest core at each hop (j = 5 c + r in the group); if the
    hub's multicast started well after its last h tile, the ring credit: the latest down end of the row NS back."""
    s = ttnn.to_torch(ttnn.get_device_tensors(st)[ci]).to(torch.int64) & 0xFFFFFFFF
    s = s.reshape(-1, 512)
    cores = ttnn.corerange_to_cores(st.memory_config().shard_spec.grid, row_wise=True)[: s.shape[0]]
    grp = {}
    for i, c in enumerate(cores):
        o = ((1 if c.x < 7 else 7), (0 if c.y < 5 else 5))
        grp.setdefault(o, []).append((i, (c.x - o[0]) * 5 + (c.y - o[1])))
    ref = int(s[0, 256])
    rel = lambda v: ((v - ref + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
    out = []
    for key in sorted(grp):
        idx = [i for i, _ in grp[key]]
        jof = {k: j for k, (_, j) in enumerate(grp[key])}
        E = {e: s[idx, 256 + 16 * e : 256 + 16 * e + 16] for e in range(16)}
        T = {e: rel(E[e]).double() / clk for e in E}

        def last(e, q):  # (time, j) of the latest core with event e of row q
            ok = E[e][:, q] != 0
            if not bool(ok.any()):
                return None
            v = torch.where(ok, T[e][:, q], torch.full_like(T[e][:, q], -1e18))
            k = int(v.argmax())
            return float(v[k]), jof[k]

        def first(e, q):
            ok = E[e][:, q] != 0
            if not bool(ok.any()):
                return None
            v = torch.where(ok, T[e][:, q], torch.full_like(T[e][:, q], 1e18))
            k = int(v.argmin())
            return float(v[k]), k

        g0 = [first(0, q) for q in range(16)]
        gaps = [(g0[q][0] - g0[q - 1][0], q) for q in range(1, 16) if g0[q] and g0[q - 1]]
        for gap, q in sorted(gaps, reverse=True)[:top]:
            t0, k = g0[q]
            prev_end = float(T[1][k, q - 1]) if E[1][k, q - 1] != 0 else None
            downs = [
                d for d in range(16) if E[4][k, d] != 0 and prev_end is not None and prev_end < float(T[4][k, d]) <= t0
            ]
            line = f"group {key} gap {gap:.1f} before row {q} (first core j{jof[k]})"
            if not downs:
                out.append(line + ": no down in the gap (x row / partial space)")
                x = float(T[8][k, q]) - t0 if E[8][k, q] != 0 else None
                out.append(f"    its x row in at {x:.1f}" if x is not None else "    x row stamp missing")
                continue
            d = max(downs, key=lambda d: float(T[4][k, d]))
            w = float(T[4][k, d]) - t0
            hops = [("gu end", 1), ("part NC", 6), ("part BR", 14), ("landed", 7), ("fold end", 3), ("h sent", 11)]
            hops += [("mcast start", 12), ("mcast sent", 13), ("h in", 9)]
            ch = []
            for n, e in hops:
                r = last(e, d)
                ch.append(f"{n} {r[0] - t0:.1f} j{r[1]}" if r else f"{n} -")
            hs, ms = last(11, d), last(12, d)
            cred = ""
            if hs and ms and ms[0] - hs[0] > 2.0 and d - NS >= 0:
                r = last(5, d - NS)
                cred = f"; ring credit: row {d - NS} down end last {r[0] - t0:.1f} j{r[1]}" if r else ""
            out.append(f"{line}: its down of row {d} started {w:.1f}; row {d}: " + ", ".join(ch) + cred)
    return "\n  ".join(out)


def stream_span_us(st, ci, clk):
    """The stream's device time on chip ci: earliest compute start (stamp word 0) to latest compute end (word 63) over
    the group cores."""
    s = ttnn.to_torch(ttnn.get_device_tensors(st)[ci]).to(torch.int64) & 0xFFFFFFFF
    s = s.reshape(-1, 8 * s.shape[-1])
    rel = lambda v: ((v - int(s[0, 0]) + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
    return (int(rel(s[:, 63]).max()) - int(rel(s[:, 0]).min())) / clk
