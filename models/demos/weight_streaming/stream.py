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

import itertools
import os

import torch

import ttnn
from models.demos.weight_streaming.common import (
    FABRIC_DEFINES,
    TILE_BYTES,
    activation_named_args,
    cb,
    crs,
    kernel,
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
    cyc = [tuple(v) for v in ln[g][0]]
    i = cyc.index(rc)
    return cyc[(i + 1) % len(cyc)], cyc[(i - 1) % len(cyc)]


def lane_placement(mesh, cfg: GroupConfig, sc: StreamConfig):
    """Chip rc -> perm: lane g's cores on rc are rectangle perm[g] (group_cores(sc, perm[g])); place_lanes, or the
    identity without sc.place. The head (head.py side_rows) places result rows by it too."""
    R, Cn = tuple(mesh.shape)
    G, nmux = cfg.G, 1 if sc.oneway else 2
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
                [eth_x(mesh, mcfg, rc, lane_neighbours(ln, g, rc)[d], ln[g][1]) for d in range(nmux)] for g in range(G)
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
    R, Cn = tuple(mesh.shape)
    G, GC = cfg.G, cfg.GC
    assert GC == NR * NCOL and cfg.PAIRS == OWN_ROWS * NCOL and cfg.KT == 120 and cfg.HT == 120
    ln = lanes((R, Cn), sc)
    nofab = R * Cn == 1  # (config.chip_stream: every expert the chip's own, nothing forwarded, no muxes)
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
    # WS_MCLINK=1: the hub's h multicast as one linked chain a row, each started after the previous one's
    # acknowledgements (BH-85: kernels/stream_reader.cpp / stream_writer.cpp STREAM_MCLINK)
    mclink_defs = [("STREAM_MCLINK", "1")] if os.environ.get("WS_MCLINK") == "1" else []
    dbg_defs = dbg_defs + mclink_defs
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


def stream_span_us(st, ci, clk):
    """The stream's device time on chip ci: earliest compute start (stamp word 0) to latest compute end (word 63) over
    the group cores."""
    s = ttnn.to_torch(ttnn.get_device_tensors(st)[ci]).to(torch.int64) & 0xFFFFFFFF
    s = s.reshape(-1, 8 * s.shape[-1])
    rel = lambda v: ((v - int(s[0, 0]) + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
    return (int(rel(s[:, 63]).max()) - int(rel(s[:, 0]).min())) / clk
