# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — plan and program descriptor (one ttnn.generic_op over the mesh).

Per chip (ring position s of G, along cluster_axis):

  Matmul cores: MM_ROWS x MM_COLS logical cores (10 x 11 = 110 on a 12 x 10 grid). Grid row i owns rows
    [i m_band, (i + 1) m_band) of A and of the product; its band of A (m_band x Kt) is loaded once (row multicast,
    rotating sender) and stays resident. The transport list L enumerates the Nt column units in ring order,
    L[2 Ht t + 2 c + d] = (step t, half column c, direction d): step t of direction d is the half of block
    (s - sign_d (1 + t)) mod G (E half = first Ht columns of the block, W half = the last Ht), so a chip computes the
    half it starts a chain with first and its own block last. Unit L[r MM_COLS + j] is round r of grid column j; the
    top core of the column multicasts its W column down the column.
  Port cores: one per (direction, link) in the spare logical column, each at the row with the fewest NoC1 hops to
    its link's Ethernet core. Port (d, l) owns grid rows [l R/L, (l + 1) R/L): per (step, half column) a strip of
    20 x 1 tiles. Step 0: send its own partial (chain start); steps 1 .. G-2: add the landed partial sum (fp32 DEST)
    and send; step G-1: add and store its own block.
  Landing (L1): the strips land straight in the receiver's landed CB, the first CB on every spare-column core (so
    its base is the same on every port and final core of every chip): a final core holds every strip of its call, a
    port a ring of S slots that the upstream sender reuses on credits (forwarded by the port of the opposite
    direction, whose connection runs back upstream). Arrival / ready / credit / forward counters and the progress
    flags live on the spare column.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
READER = str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp")
COMPUTE = str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp")
WRITER = str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp")

# ---- circular buffers (semantic names; indices are distinct per core set) ----
CB_ACT_BAND = 0  # matmul cores: resident band of A
CB_WEIGHT_BLOCK = 1  # matmul cores: W column blocks (multicast)
CB_PARTIAL_OUT = 16  # matmul cores: bf16 partial units of every round (backed by an L1 tensor)
CB_OWN_STRIP = 2  # ports: gathered own partial strip (steps >= 1)
CB_LANDED_STRIP = 3  # ports / finals: the L1 landing (the fabric writes it); first CB on every spare-column core
CB_SUM_STRIP = 17  # ports: fp32-added strip (step 0: copied), packed bf16; finals: added strip
CB_WAVE = 24  # matmul cores: fp32 partials of the round-0 wave's rounds between K blocks (UnpackToDestFp32)

# ---- knobs (single source of truth) ----
MAX_MATMUL_CORES = 110  # di/dt limit for matmul work on Blackhole
COL_UNIT = 1  # output tile columns per round per matmul core (the transport strip is one column wide)
W_DEPTH = 3  # W rounds (one Kt x COL_UNIT column each) buffered per matmul core
# Round-0 wave: rounds 0..WAVE_ROUNDS-1 are computed K-outer while the band lands (their W multicast K-major), clamped
# to W_DEPTH, the core's rounds and what L1 leaves for their fp32 slots (1 = off). Measured (Perf 2 round0_wave, fastest
# / slowest chip): 211.6 / 228.6-229.4 -> 206.0-206.2 / 223.3-223.4 us; R = 2: 209.3 / 224.5 us.
WAVE_ROUNDS = 3
FP32_TILE_BYTES = 4096
STRIP_DEPTH = 2  # strips in flight per CB (final own / sum, port sum)
PORT_OWN_DEPTH = 1  # port own CB: one strip (gather + add stay under a strip's send time); its L1 goes to the ring
# L1 landing (Perf 2, l1_landing): a port's ring of S slots is deadlock-free iff S >= relay strips or S + sum depth >
# strips per step (each landed strip is added one step = sps strips after it lands; a sender blocked on strip g then
# needs its downstream to have sent strip g - S + sps - sum depth < g, so the waits cannot close around the ring); the
# slack S + sum depth - sps is what the credit round trip (~1-2 strips: queued behind the forwarding port's data) needs.
# Measured (harness, fastest / slowest chip): S 11 (slack 1) 218.5 / 242.6, S 12 (slack 2) 198.0 / 209.5, S 13
# (slack 3, no pass CB) 197.6 / 203.4; DRAM landing 211.5 / 227.9 us.
SPARE_L1_RESERVE = 1024  # spare-column L1 besides the CBs and the partial tensor: flags shard, global semaphores
# Final cores (tail): stores go out in chunks of FINAL_STORE_CHUNK tiles as the add packs them.
FINAL_STORE_CHUNK = 8
INC_EVERY = 2  # fused arrival increment on the last packet of every INC_EVERY-th strip (12 packets)
# The cadence is clamped to the strips per step per link (sps): a port's strip (t, cc) waits for the increment that
# covers landed strip (t-1, cc), carried by a strip less than INC_EVERY later in the upstream stream; with sps <
# INC_EVERY that carrier is upstream's own strip (t, cc'>= cc), so the waits close around the ring (deadlock found in
# Perf 2 at N 512: sps 1). min(INC_EVERY, sps) keeps every carrier inside the earlier step or earlier in this one.
# Last-round balance: Nt = full * MM_COLS + extra. The extra units (the last round of grid columns 0 .. extra-1) are
# split by M into `pieces` row ranges, piece p of extra unit e computed by grid column e + p * extra in its round
# `full`, so the busiest column runs full + ceil(m_band / pieces) / m_band rounds instead of full + 1. Measured
# (Perf 2 last_round_balance_v2, harness, fastest chip): -1.0 us on the DRAM-landing op, -4.1 us with the landed reads
# stubbed; compute alone 170.3 -> 165.9 us. Carve-out (measured): no split when it saves fewer than
# SPLIT_MIN_SAVED_ROWS band rows on the busiest core (M 640, m_band 2, 1-row pieces: +1.19 us, the W relay chain
# costs more than a 1-row half round saves). RELAY_SEM: the program semaphore (matmul cores) on which piece 0's W sender
# tells the other pieces' senders that the last round's W column is in its L1.
SPLIT_MIN_SAVED_ROWS = 2
RELAY_SEM = 15
KB_TARGET = 32  # K tiles per in0 / in1 block: the largest divisor of Kt <= this (measured: 24 -> 234.5, 32 -> 230.7, 48 -> 230.8, 96 -> 236.3 us)
L1_BUDGET = 1_461_120  # bytes the allocator hands out per core on Blackhole
TILE_BYTES = 2048  # bf16 tile
FLAG_WORDS = 128  # progress-flag words per port / final core (>= MM_ROWS x MM_COLS)
NOC0, NOC1 = ttnn.NOC.NOC_0, ttnn.NOC.NOC_1
# Port fabric sends and final-core stores: NoC0. On NoC1 (-Y, then -X) every port's writes to its Ethernet router
# and every final core's DRAM stores leave the spare column through its top links; on NoC0 (+X, then +Y) each
# leaves along its own row toward a distinct Ethernet / DRAM column.
WRITER_NOC = NOC0  # measured: NoC1 280.3 us, NoC0 237.8 us (fastest chip)


def _repo_root():
    return os.environ.get("TT_METAL_HOME") or str(Path(__file__).resolve().parents[4])


def _soc(mesh_device):
    import yaml

    arch = {"BLACKHOLE": "blackhole_140_arch.yaml", "WORMHOLE_B0": "wormhole_b0_80_arch.yaml"}[
        str(mesh_device.arch()).split(".")[-1]
    ]
    with open(os.path.join(_repo_root(), "tt_metal", "soc_descriptors", arch)) as f:
        return yaml.safe_load(f)


_MAP_CACHE = {}


def _chip_physical_maps(mesh_device):
    """{asic unique id: (eth physical (x, y) list indexed by Ethernet channel, translated -> physical Tensix x)} from
    the cluster descriptor and the arch SoC descriptor (host files: no device round trip). The fabric's connection
    args name the router's Ethernet channel; Tensix columns are compacted around harvested ones under NoC
    translation (fabric_all_gather._eth_physical_lists)."""
    if id(mesh_device) in _MAP_CACHE:
        return _MAP_CACHE[id(mesh_device)][1]
    import yaml

    with open(ttnn.cluster.serialize_cluster_descriptor()) as f:
        desc = yaml.safe_load(f)
    soc = _soc(mesh_device)
    arch_eth = [tuple(int(v) for v in e.split("-")) for e in soc["eth"]]
    tensix_cols = sorted({int(w.split("-")[0]) for w in soc["functional_workers"]})
    grid = (int(soc["grid"]["x_size"]), int(soc["grid"]["y_size"]))
    maps = {}
    for chip, uid in desc.get("chip_unique_ids", {}).items():
        h = desc.get("harvesting", {}).get(chip, {})
        translated = bool(h.get("noc_translation", False))
        tmask = int(h.get("harvest_mask", 0))
        live = [x for i, x in enumerate(tensix_cols) if not (tmask >> i) & 1]
        t2p = {tensix_cols[k]: px for k, px in enumerate(live)} if translated else {}
        maps[int(uid)] = (arch_eth, t2p)
    _MAP_CACHE[id(mesh_device)] = (mesh_device, (maps, grid))
    return maps, grid


def _uid(mesh_device, node):
    return int(ttnn.cluster.get_chip_unique_id_from_fabric_node_id(mesh_device, int(node.mesh_id), int(node.chip_id)))


def _node(mesh_device, coord):
    return mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _rect(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


_PLAN_CACHE = {}


def plan(mesh_device, *, cluster_axis, num_links, M, K, N):
    """Grid, ring, links and port placement for every chip (cached per mesh and call geometry).

    Raises ValueError for a request the live cluster cannot satisfy and NotImplementedError (via the caller) when the
    geometry has no plan on this grid."""
    fabric = ttnn.get_fabric_config(mesh_device)
    key = (id(mesh_device), cluster_axis, num_links, M, K, N, str(fabric))
    if key in _PLAN_CACHE:
        return _PLAN_CACHE[key][1]
    rows, cols = tuple(mesh_device.shape)
    G = (rows, cols)[cluster_axis]
    if G < 2:
        raise ValueError(f"matmul_reduce_scatter: cluster_axis {cluster_axis} has {G} device(s); a ring needs >= 2")
    groups = (
        [[(r, c) for c in range(cols)] for r in range(rows)]
        if cluster_axis == 1
        else [[(r, c) for r in range(rows)] for c in range(cols)]
    )
    # ---- links (discovered): every hop of the ring, both directions ----
    links = {}
    for grp in groups:
        for p, coord in enumerate(grp):
            for d, step in ((0, 1), (1, -1)):
                peer = grp[(p + step) % G]
                found = list(ttnn.get_forwarding_link_indices(mesh_device, _node(mesh_device, coord), _node(mesh_device, peer)))
                if len(found) < num_links:
                    raise ValueError(
                        f"matmul_reduce_scatter: {coord} -> {peer} has {len(found)} usable link(s), {num_links} requested "
                        f"(fabric {fabric}); a Ring needs the wrap link and a fabric config that wraps cluster_axis"
                    )
                links[(coord, d)] = (peer, found[:num_links])

    # ---- matmul grid ----
    Mt, Kt, Nt = M // 32, K // 32, N // 32
    grid = mesh_device.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    mm_rows = next((r for r in range(gy, 0, -1) if Mt % r == 0), None)
    if mm_rows is None:
        raise NotImplementedError(f"matmul_reduce_scatter: no grid-row split of Mt={Mt} over {gy} rows and {num_links} links")
    mm_cols = min(gx - 1, MAX_MATMUL_CORES // mm_rows)
    m_band = Mt // mm_rows
    Ht = Nt // (2 * G)
    if Nt % (2 * G) or Ht == 0:
        raise NotImplementedError(f"matmul_reduce_scatter: N tiles {Nt} do not split into 2 x {G} halves")
    max_rounds = -(-Nt // mm_cols)
    KB = max(d for d in range(1, min(Kt, KB_TARGET) + 1) if Kt % d == 0)
    while True:
        l1 = m_band * Kt * TILE_BYTES + W_DEPTH * Kt * COL_UNIT * 1088 + max_rounds * m_band * COL_UNIT * TILE_BYTES
        if l1 <= L1_BUDGET - 64 * 1024 or KB == 1:
            break
        KB = max(d for d in range(1, KB) if Kt % d == 0)
    if l1 > L1_BUDGET - 64 * 1024 or Kt % KB:
        raise NotImplementedError(f"matmul_reduce_scatter: band of A ({m_band} x {Kt} tiles) does not fit L1")
    # round-0 wave: as many rounds as fit (their fp32 slots); never shrinks the supported shapes (1 = off)
    wave = 1
    if Kt // KB > 1:
        for R in range(min(WAVE_ROUNDS, W_DEPTH, max_rounds), 1, -1):
            if l1 + R * m_band * COL_UNIT * FP32_TILE_BYTES <= L1_BUDGET - 64 * 1024:
                wave = R
                break
    if Ht % num_links:
        raise NotImplementedError(f"matmul_reduce_scatter: half width {Ht} tiles does not split over {num_links} links")
    if mm_rows * mm_cols > FLAG_WORDS:
        raise NotImplementedError("matmul_reduce_scatter: more matmul cores than progress flags")
    rows_per_link = mm_rows // num_links
    # last-round balance: S row pieces per extra unit (1: no split; never inside the round-0 wave)
    full_rounds, extra = divmod(Nt, mm_cols)
    pieces = min(m_band, mm_cols // extra) if extra else 1
    if pieces > 1 and (m_band - -(-m_band // pieces) < SPLIT_MIN_SAVED_ROWS or full_rounds < wave):
        pieces = 1
    strip_tiles = mm_rows * m_band  # a whole output column of the half (link l takes columns c = l, l + L, ...)
    # ---- L1 landing: final cores hold every strip of their call, ports a ring of `ring_slots` (credits) ----
    sps = Ht // num_links
    relay = (G - 2) * sps
    inc_every = min(INC_EVERY, sps)
    strip_bytes = strip_tiles * TILE_BYTES
    fit = (L1_BUDGET - max_rounds * m_band * COL_UNIT * TILE_BYTES - SPARE_L1_RESERVE) // strip_bytes
    if sps + 2 * STRIP_DEPTH > fit:
        raise NotImplementedError(
            f"matmul_reduce_scatter: a final core's L1 landing of {sps} strips ({strip_bytes} B each) does not fit")
    ring_slots = max(1, min(relay, fit - PORT_OWN_DEPTH - STRIP_DEPTH))
    if relay and not (ring_slots >= relay or ring_slots + STRIP_DEPTH > sps):
        raise NotImplementedError(
            f"matmul_reduce_scatter: a port's L1 landing ring of {ring_slots} strips is not deadlock-free for "
            f"{sps} strips per step (needs >= {relay} or > {sps - STRIP_DEPTH})")
    payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
    packet_tiles = max(1, min(payload // TILE_BYTES, strip_tiles))
    packets_per_strip = -(-strip_tiles // packet_tiles)

    # ---- spare column for the ports: the one with the fewest NoC1 hops to the Ethernet cores ----
    maps, (ngx, ngy) = _chip_physical_maps(mesh_device)

    def eth_phys(coord, d, l):
        peer, lk = links[(coord, d)]
        tmp = ttnn.ProgramDescriptor()
        chan = int(
            ttnn.setup_fabric_connection(
                mesh_device, _node(mesh_device, coord), _node(mesh_device, peer), lk[l], tmp, ttnn.CoreCoord(0, 0)
            )[0]
        )
        arch_eth, _ = maps.get(_uid(mesh_device, _node(mesh_device, coord)), (None, {}))
        return arch_eth[chan] if arch_eth and chan < len(arch_eth) else None

    def phys(coord, x, y):
        v = mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        _, t2p = maps.get(_uid(mesh_device, _node(mesh_device, coord)), (None, {}))
        return t2p.get(v.x, v.x), v.y

    def hops(coord, x, y, e):
        if e is None:
            return 0
        px, py = phys(coord, x, y)
        return (py - e[1]) % ngy + (px - e[0]) % ngx  # NoC1 routes -Y, then -X

    eths = {(coord, d, l): eth_phys(coord, d, l) for grp in groups for coord in grp for d in (0, 1) for l in range(num_links)}

    def place(spare_x):
        ports, total = {}, 0
        for grp in groups:
            for coord in grp:
                free = list(range(gy))
                for d in (0, 1):
                    for l in range(num_links):
                        e = eths[(coord, d, l)]
                        y = min(free, key=lambda yy: (hops(coord, spare_x, yy, e), yy))
                        free.remove(y)
                        total += hops(coord, spare_x, y, e)
                        ports[(coord, d, l)] = ttnn.CoreCoord(spare_x, y)
                # final cores (own block): the free rows nearest the middle of their link's source rows
                for l in range(num_links):
                    mid = (l + 0.5) * mm_rows / num_links
                    for d in (0, 1):
                        y = min(free, key=lambda yy: (abs(yy + 0.5 - mid), yy))
                        free.remove(y)
                        ports[(coord, "fin", d, l)] = ttnn.CoreCoord(spare_x, y)
        return total, ports

    if gy < 4 * num_links:
        raise NotImplementedError(f"matmul_reduce_scatter: the spare column has {gy} cores, needs {4 * num_links}")
    candidates = sorted({0, gx - 1})
    best = min((place(x) + (x,) for x in candidates), key=lambda t: t[0])
    _, ports, spare_x = best
    mm_x0 = 1 if spare_x == 0 else 0
    mm_logical_x = list(range(mm_x0, mm_x0 + mm_cols))

    p = dict(
        G=G, groups=groups, links=links, ports=ports, spare_x=spare_x, mm_rows=mm_rows, mm_cols=mm_cols,
        mm_logical_x=mm_logical_x, m_band=m_band, Mt=Mt, Kt=Kt, Nt=Nt, KB=KB, wave=wave, Ht=Ht, Bt=Nt // G,
        max_rounds=max_rounds, rows_per_link=rows_per_link, strip_tiles=strip_tiles,
        packet_tiles=packet_tiles, packets_per_strip=packets_per_strip, num_links=num_links, gy=gy,
        sps=sps, relay=relay, ring_slots=ring_slots, inc_every=inc_every, full_rounds=full_rounds, extra=extra, pieces=pieces,
    )
    p["mm_crs"] = _rect(mm_logical_x[0], 0, mm_logical_x[-1], mm_rows - 1)
    p["spare_crs"] = _rect(spare_x, 0, spare_x, gy - 1)
    _PLAN_CACHE[key] = (mesh_device, p)
    return p


_SCRATCH_CACHE = {}


def scratch(mesh_device, p):
    """Persistent per-mesh buffers (allocated once, same address on every chip): the L1 tensor backing every matmul
    core's cb_partial_out, the ports' progress flags (zero-initialized; each call leaves them at zero), and the
    arrival / ready / credit / forward global semaphores (blocking initial write at creation, no host sync per
    call)."""
    key = (id(mesh_device), p["mm_rows"], p["mm_cols"], p["max_rounds"], p["m_band"], p["spare_x"], p["num_links"])
    if key in _SCRATCH_CACHE:
        return _SCRATCH_CACHE[key][1]
    import torch

    n_mm = p["mm_rows"] * p["mm_cols"]
    unit_rows = p["max_rounds"] * p["m_band"] * COL_UNIT * 32
    partial_mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(p["mm_crs"], (unit_rows, 32), ttnn.ShardOrientation.ROW_MAJOR),
    )
    partial = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n_mm * unit_rows, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, partial_mem
    )
    n_spare = p["gy"]
    flag_mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(p["spare_crs"], (1, FLAG_WORDS), ttnn.ShardOrientation.ROW_MAJOR),
    )
    flags = ttnn.from_torch(
        torch.zeros((n_spare, FLAG_WORDS), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=flag_mem,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    # arrival, ready, credit (slot credits from downstream), fwd (my sibling's reports, to forward upstream)
    sems = tuple(ttnn.create_global_semaphore(mesh_device, p["spare_crs"], 0) for _ in range(4))
    out = dict(partial=partial, flags=flags, sems=sems)
    _SCRATCH_CACHE[key] = (mesh_device, out)
    return out


def create_mesh_program_descriptor(mesh_device, a, w, output, p, buffers, *, math_fidelity):
    """One ProgramDescriptor per chip; only runtime args differ between chips."""
    G, Ht, Bt, Nt, Kt, KB = p["G"], p["Ht"], p["Bt"], p["Nt"], p["Kt"], p["KB"]
    mm_rows, mm_cols, m_band = p["mm_rows"], p["mm_cols"], p["m_band"]
    rpl, strip = p["rows_per_link"], p["strip_tiles"]
    pkt, pps = p["packet_tiles"], p["packets_per_strip"]
    partial, flags = buffers["partial"], buffers["flags"]
    arrival_addr, ready_addr, credit_addr, fwd_addr = (
        int(ttnn.get_global_semaphore_address(s)) for s in buffers["sems"])
    a_addr, w_addr, out_addr = int(a.buffer_address()), int(w.buffer_address()), int(output.buffer_address())
    partial_addr, flag_addr = (int(t.buffer_address()) for t in (partial, flags))
    sps = p["sps"]
    unit_tiles = m_band * COL_UNIT
    full_rounds, extra, pieces = p["full_rounds"], p["extra"], p["pieces"]
    split_first = full_rounds * mm_cols if pieces > 1 else Nt  # first transport index computed in row pieces
    piece_row0 = lambda pc: (pc * m_band) // pieces
    out_row_tiles = Nt // G
    virt = lambda x, y: mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    mm_crs = p["mm_crs"]
    mm_x = p["mm_logical_x"]
    dram = mesh_device.dram_grid_size()
    num_banks = int(dram.x) * int(dram.y)
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    out_ct = list(ttnn.TensorAccessorArgs(output).get_compile_time_args())
    mm_compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=math_fidelity, fp32_dest_acc_en=True, math_approx_mode=False
    )
    wave = p["wave"]
    if wave > 1:
        # cb_wave reloads into DEST through the exact fp32 unpack-to-DEST path (no tf32 rounding in srcA)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_WAVE] = ttnn.UnpackToDestMode.UnpackToDestFp32
        mm_compute_cfg.unpack_to_dest_mode = modes
    port_compute_cfg = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    # Ports: dynamic NoC mode, both RISCs on NoC1. The 4 ports share one grid column: on NoC0 every gather response
    # (+X, then +Y) would funnel down that column's links; on NoC1 (-Y, then -X) each port's inbound data arrives
    # along its own row.
    dm_dyn = lambda risc, noc: ttnn.DataMovementConfigDescriptor(
        processor=getattr(ttnn.DataMovementProcessor, risc), noc=noc, noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC
    )
    dm = lambda risc, noc: ttnn.DataMovementConfigDescriptor(processor=getattr(ttnn.DataMovementProcessor, risc), noc=noc)
    zones = [("MRS_STAGE_ZONES", "1")] if os.environ.get("MRS_STAGE_ZONES") == "1" else []
    # Ablation switches (measurement only, /perf-measure): MRS_ABLATE="a_dram,a_mcast,w_dram,w_mcast,mm,gather,fabric,
    # store" stubs those payloads and keeps every synchronization. Never set in a correctness run. There is no
    # switch for the port add: CKL_ELTWISE_CHAIN_SKIP_COMPUTE frees the pack thread from the unpack waits, so the port
    # writer finishes and re-arms the arrival counter while the reader still waits on it (hangs, Perf 1).
    ablate = {n.strip() for n in os.environ.get("MRS_ABLATE", "").split(",") if n.strip()}
    if "add" in ablate:
        raise ValueError("matmul_reduce_scatter: MRS_ABLATE=add deadlocks the port re-arm; not supported")
    zones = zones + [(f"MRS_ABL_{n.upper()}", "1") for n in sorted(ablate)]
    mm_compute_define = zones + ([("SKIP_COMPUTE", "1")] if "mm" in ablate else [])
    port_define = [("MRS_PORT", "1")] + zones
    port_compute_define = port_define
    store_chunk = max(c for c in range(1, FINAL_STORE_CHUNK + 1) if p["strip_tiles"] % c == 0)

    mesh_desc = ttnn.MeshProgramDescriptor()
    for grp in p["groups"]:
        for s, coord in enumerate(grp):
            program = ttnn.ProgramDescriptor()
            ports = {(d, l): p["ports"][(coord, d, l)] for d in (0, 1) for l in range(p["num_links"])}
            finals = {(d, l): p["ports"][(coord, "fin", d, l)] for d in (0, 1) for l in range(p["num_links"])}
            port_cores = list(ports.values())
            port_crs = _crs(port_cores)
            final_crs = _crs(list(finals.values()))
            strip_crs = _crs(port_cores + list(finals.values()))
            # ---------------- circular buffers ----------------
            cbs = [
                ttnn.CBDescriptor(
                    total_size=m_band * Kt * TILE_BYTES,
                    core_ranges=mm_crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(CB_ACT_BAND, ttnn.bfloat16, TILE_BYTES)],
                ),
                ttnn.CBDescriptor(
                    total_size=W_DEPTH * Kt * COL_UNIT * 1088,
                    core_ranges=mm_crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(CB_WEIGHT_BLOCK, ttnn.bfloat8_b, 1088)],
                ),
                ttnn.cb_descriptor_from_sharded_tensor(CB_PARTIAL_OUT, partial),
            ]
            if wave > 1:
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=wave * m_band * COL_UNIT * FP32_TILE_BYTES,
                        core_ranges=mm_crs,
                        format_descriptors=[ttnn.CBFormatDescriptor(CB_WAVE, ttnn.float32, FP32_TILE_BYTES)],
                    )
                )
            # The landed CB first on every spare core: the same base on every port and final core of every chip (the
            # sender writes the remote slot at its own landed CB's base). Final cores: every strip of the call; ports:
            # the ring (the rest of their L1). Per core set, so one set's depths do not push the other's addresses.
            for idx, crs, depth in (
                (CB_LANDED_STRIP, port_crs, p["ring_slots"]),
                (CB_LANDED_STRIP, final_crs, sps),
                (CB_OWN_STRIP, port_crs, PORT_OWN_DEPTH),
                (CB_OWN_STRIP, final_crs, STRIP_DEPTH),
                (CB_SUM_STRIP, port_crs, STRIP_DEPTH),
                (CB_SUM_STRIP, final_crs, STRIP_DEPTH),
            ):
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=depth * strip * TILE_BYTES,
                        core_ranges=crs,
                        format_descriptors=[ttnn.CBFormatDescriptor(idx, ttnn.bfloat16, TILE_BYTES)],
                    )
                )
            program.cbs = cbs

            # ---------------- matmul cores ----------------
            mm_rd_rt, mm_wr_rt, mm_cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            targets = []
            for group in (ports, finals):
                for d in (0, 1):
                    for l in range(p["num_links"]):
                        v = virt(group[(d, l)].x, group[(d, l)].y)
                        targets += [v.x, v.y]
            # W senders (Mcast fixed staggered sender, column-major groups): grid column j sends from grid row j % rows
            w_sender = lambda j: virt(mm_x[j], j % mm_rows)
            for i in range(mm_rows):
                for j in range(mm_cols):
                    x = mm_x[j]
                    if pieces > 1 and j < pieces * extra:
                        # last round: rows [row0(p), row0(p + 1)) of extra unit e (transport index split_first + e)
                        e, pc = j % extra, j // extra
                        rounds, last_idx = full_rounds + 1, split_first + e
                        last_r0, last_rows = piece_row0(pc), piece_row0(pc + 1) - piece_row0(pc)
                    else:
                        rounds = len(range(j, Nt, mm_cols))
                        e, pc = None, 0
                        last_idx, last_r0, last_rows = (rounds - 1) * mm_cols + j, 0, m_band
                    slot = i * mm_cols + j
                    lo, hi = virt(mm_x[0], i), virt(mm_x[-1], i)  # grid row i: the band multicast rectangle (NoC0)
                    mm_rd_rt[x][i] = [a_addr, i * m_band, rounds, j, flag_addr, slot, last_idx, last_rows * COL_UNIT] + \
                        targets + [lo.x, lo.y, hi.x, hi.y, mm_cols - 1]
                    # W of the last round: piece 0's column reads it from DRAM and notifies the other pieces' senders;
                    # those copy it from piece 0's sender (L1 -> L1, same CB slot: both are in round full) instead of
                    # reading the same single-bank W column from DRAM again.
                    if e is not None and pc == 0:
                        relay = [1, pieces - 1] + [c for p_ in range(1, pieces) for c in (w_sender(e + p_ * extra).x,
                                                                                            w_sender(e + p_ * extra).y)]
                    elif e is not None:
                        relay = [2, 1, w_sender(e).x, w_sender(e).y]
                    else:
                        relay = [0, 0]
                    mm_wr_rt[x][i] = [w_addr, s, j, rounds, last_idx] + relay
                    mm_cp_rt[x][i] = [rounds, last_r0, last_rows]
            mm_reader = ttnn.KernelDescriptor(
                kernel_source=READER,
                core_ranges=mm_crs,
                compile_time_args=[
                    CB_ACT_BAND, CB_PARTIAL_OUT, m_band, Kt, KB, (G - 1) * 2 * Ht, unit_tiles, mm_cols, Ht, p["num_links"],
                    num_banks, wave,
                ] + a_ct,
                defines=zones,
                runtime_args=mm_rd_rt,
                config=dm("RISCV_1", NOC0),
            )
            mm_writer = ttnn.KernelDescriptor(
                kernel_source=WRITER,
                core_ranges=mm_crs,
                compile_time_args=[CB_WEIGHT_BLOCK, Kt, KB, Nt, Ht, Bt, G, mm_cols, num_banks, wave, RELAY_SEM] + w_ct,
                defines=zones,
                runtime_args=mm_wr_rt,
                config=dm("RISCV_0", NOC1),
            )
            mm_compute = ttnn.KernelDescriptor(
                kernel_source=COMPUTE,
                core_ranges=mm_crs,
                compile_time_args=[CB_ACT_BAND, CB_WEIGHT_BLOCK, CB_PARTIAL_OUT, m_band, COL_UNIT, KB, Kt, CB_WAVE, wave],
                defines=mm_compute_define,
                runtime_args=mm_cp_rt,
                config=mm_compute_cfg,
            )
            # A: one multicast group per grid row; core (i mod row size) of row i streams the band K block by K block
            # (counter signal, no handshake: each block has its own slot). The payload goes out as raw linked
            # multicasts (one chain per band row, rectangle in the reader's runtime args); the channel signals. Staggered senders read DRAM into distinct
            # columns (one sender column funnels every row's NoC0 read responses down one column's links). Rotating senders (every core of the row sending part of the
            # band) were measured 3-4x slower: concurrent multicasts into one row contend for its links.
            act_mc = ttnn.Mcast(
                mesh_device,
                ttnn.McastConfig(noc=NOC0, handshake=False, data_ready=ttnn.McastDataReady.Counter),
                mm_crs,
                mm_cols,
                ttnn.McastFixedSenderConfig(sender_index=0, placement=ttnn.McastSenderPlacement.Staggered),
                ttnn.McastCoreOrder.RowMajor,
            )
            act_mc.attach(program, "act", [mm_reader], 0)
            # W: one multicast group per grid column, core (j mod column size) sends (staggered: distinct rows), with a
            # handshake (slots are reused).
            wgt_mc = ttnn.Mcast(
                mesh_device,
                ttnn.McastConfig(noc=NOC1, handshake=True),
                mm_crs,
                mm_rows,
                ttnn.McastFixedSenderConfig(sender_index=0, placement=ttnn.McastSenderPlacement.Staggered),
                ttnn.McastCoreOrder.ColumnMajor,
            )
            wgt_mc.attach(program, "wgt", [mm_writer], act_mc.next_semaphore_id())
            if wgt_mc.next_semaphore_id() > RELAY_SEM:
                raise NotImplementedError("matmul_reduce_scatter: W relay semaphore id collides with the multicast's")
            program.semaphores = list(program.semaphores) + [
                ttnn.SemaphoreDescriptor(id=RELAY_SEM, core_ranges=mm_crs, initial_value=0)
            ]

            # ---------------- port cores ----------------
            down = grp[(s + 1) % G], grp[(s - 1) % G]
            pr_rt, pc_rt, pw_rt, fw_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            fr_rt, fc_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            me = _node(mesh_device, coord)
            pending_fabric, pw_args = [], {}
            for (d, l), core in ports.items():
                mm_vx = [virt(x, 0).x for x in mm_x]
                mm_vy = [virt(mm_x[0], q).y for q in range(mm_rows)]
                sps = Ht // p["num_links"]  # strips per step per link
                pr_rt[core.x][core.y] = [partial_addr, flag_addr, arrival_addr, d, l, 0, G - 1, 0] + mm_vx + mm_vy
                pc_rt[core.x][core.y] = [(G - 2) * sps, sps]  # relay strips (added), chain-start strips (copied)
                fcore = finals[(d, l)]
                fr_rt[fcore.x][fcore.y] = [
                    partial_addr, flag_addr, arrival_addr, d, l, G - 1, G, (G - 2) * sps,
                ] + mm_vx + mm_vy
                fc_rt[fcore.x][fcore.y] = [sps]
                # East half: block columns 0, 1, .. Ht-1; West half: Bt-1, Bt-2, .. Ht (see the W reader's column_of)
                fw_rt[fcore.x][fcore.y] = [out_addr, arrival_addr, flag_addr, 0, 0 if d == 0 else Bt - 1, d, l]
                peer = down[d]
                down_port = p["ports"][(peer, d, l)]  # its landed ring and arrival counter take my relay strips
                ready_port = p["ports"][(peer, 1 - d, l)]  # writes into this chip: my ready goes to it
                fin_port = p["ports"][(peer, "fin", d, l)]  # adds and stores the peer's own block
                sib = ports[(1 - d, l)]  # forwards my slot credits upstream: its connection runs there
                dv, rv = virt(down_port.x, down_port.y), virt(ready_port.x, ready_port.y)
                fv, sv = virt(fin_port.x, fin_port.y), virt(sib.x, sib.y)
                pn = _node(mesh_device, peer)
                pw_args[(core.x, core.y)] = [
                    arrival_addr, ready_addr, credit_addr, fwd_addr, flag_addr, dv.x, dv.y, rv.x, rv.y, fv.x, fv.y,
                    sv.x, sv.y, int(pn.mesh_id), int(pn.chip_id),
                ]
                pending_fabric.append((core, peer, p["links"][(coord, d)][1][l]))
            reader_ct = [
                CB_OWN_STRIP, CB_LANDED_STRIP, strip, unit_tiles, mm_rows, mm_cols, Ht, G, p["inc_every"], p["num_links"],
                split_first, max(extra, 1), pieces, m_band,
            ]
            port_reader = ttnn.KernelDescriptor(
                kernel_source=READER,
                core_ranges=port_crs,
                compile_time_args=reader_ct,
                defines=port_define,
                runtime_args=pr_rt,
                config=dm_dyn("RISCV_1", NOC1),
            )
            final_reader = ttnn.KernelDescriptor(
                kernel_source=READER,
                core_ranges=final_crs,
                compile_time_args=reader_ct,
                defines=port_define + [("MRS_FINAL", "1")],
                runtime_args=fr_rt,
                config=dm_dyn("RISCV_1", NOC1),
            )
            port_compute = ttnn.KernelDescriptor(
                kernel_source=COMPUTE,
                core_ranges=port_crs,
                compile_time_args=[CB_OWN_STRIP, CB_LANDED_STRIP, CB_SUM_STRIP, strip],
                defines=port_compute_define,
                runtime_args=pc_rt,
                config=port_compute_cfg,
            )
            final_compute = ttnn.KernelDescriptor(
                kernel_source=COMPUTE,
                core_ranges=final_crs,
                compile_time_args=[CB_OWN_STRIP, CB_LANDED_STRIP, CB_SUM_STRIP, strip],
                defines=port_compute_define + [("MRS_FINAL", "1")],
                runtime_args=fc_rt,
                config=port_compute_cfg,
            )
            for core, peer, link in pending_fabric:
                pw_rt[core.x][core.y] = pw_args[(core.x, core.y)] + list(
                    ttnn.setup_fabric_connection(mesh_device, me, _node(mesh_device, peer), link, program, core)
                )
            port_writer = ttnn.KernelDescriptor(
                kernel_source=WRITER,
                core_ranges=port_crs,
                compile_time_args=[
                    CB_SUM_STRIP, CB_LANDED_STRIP, strip, Ht, G, pps, pkt, p["inc_every"], mm_rows * mm_cols, p["num_links"],
                    p["ring_slots"],
                ],
                defines=port_define,
                runtime_args=pw_rt,
                config=dm_dyn("RISCV_0", WRITER_NOC),
            )
            final_writer = ttnn.KernelDescriptor(
                kernel_source=WRITER,
                core_ranges=final_crs,
                compile_time_args=[CB_SUM_STRIP, strip, Ht, p["inc_every"], out_row_tiles, mm_rows * mm_cols, p["num_links"]]
                + out_ct + [store_chunk, int(out_row_tiles % num_banks == 0)],
                defines=port_define + [("MRS_FINAL", "1")],
                runtime_args=fw_rt,
                config=dm_dyn("RISCV_0", WRITER_NOC),
            )
            program.kernels = [
                mm_reader, mm_writer, mm_compute, port_reader, port_compute, port_writer, final_reader, final_compute,
                final_writer,
            ]
            r, c = coord
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc
