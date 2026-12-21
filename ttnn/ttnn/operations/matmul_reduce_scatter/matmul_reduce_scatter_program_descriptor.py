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
    and send.
  Own block (step G-1, the final_tail mm-final layout): the matmul core that computed an own-block unit adds the landed
    partial sum of its 2 tiles (fp32 DEST, the same add) and stores them: inline after its next matmul round when the
    strip had landed by the time the unit was packed, else after its rounds as the strip lands. Final core (d, l) only
    watches its arrival counter and sets the landed flag (word = round) on the 10 cores of the strip's grid column.
  Landing (Perf 2: L1, whole call): every strip a port sends lands in the next chip's L1, in a slot of its own for the
    call (written once per call after the ready fence: no credits). Relay strips (steps 0 .. G-3) land in the
    downstream port's landing CB (strip g at g x strip bytes; the add reads it there and packs the sum in place, the
    writer sends it on); own-block strips (step G-2) land in the downstream final core's landing CB (strip cc at
    cc x strip bytes), and the matmul cores read their tiles from there. One landing CB descriptor on the ports and
    final cores, first in the program's list: the same L1 address on both core sets and on every chip, so a sender's
    own view of it is the peer's address.
    Carve-out (feasibility): when those slots do not fit below the lowest occupied L1 address at call time (large
    strips x strips per step, or other L1 tensors live), the strips land in a DRAM tensor of packet-sized pages
    instead (strip g of port (d, l) in pages land_base(d, l) + 3 g + q) and the consumers read them back.
    Arrival counters, the ready fence and the progress flags live on the spare column.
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
CB_MM_INTERM = 24  # matmul cores: fp32 K-block accumulation (only when KB < Kt)
CB_OWN_STRIP = 2  # ports: gathered own partial strip (steps >= 1)
CB_LANDED_STRIP = 3  # ports: landed partial-sum strip (L1 landing: a view of the landing slots; final cores: theirs)
CB_PASS_STRIP = 4  # ports: chain-start strip straight to the sender (step 0)
CB_SUM_STRIP = 17  # ports: fp32-added strip, packed bf16 (L1 landing: in place over the landed strip, same slots)
CB_OWN_UNIT = 5  # matmul cores (final_tail mm-final): copies of my own-block units (bf16)
CB_LANDED_UNIT = 6  # matmul cores: the landed partial sum of my own-block units
CB_SUM_UNIT = 18  # matmul cores: own + landed, fp32 DEST, packed bf16 -> the output
CB_OWN_CMD = 7  # matmul cores: per own round, the reader's add-now (1) / deferred (0) decision for compute
OWN_MAX = 32  # own-block units per matmul core: the reader tracks them in 32-bit masks
# Per matmul core, the landed-flag shard holds max_rounds landed flags (word = round) then own_max order words
# (order[slot] = the round of the unit in slot): p["lflag_words"] = max_rounds + own_max, padded to 8 words.

# ---- knobs (single source of truth) ----
MAX_MATMUL_CORES = 110  # di/dt limit for matmul work on Blackhole
COL_UNIT = 1  # output tile columns per round per matmul core (the transport strip is one column wide)
W_DEPTH = 3  # W rounds (one Kt x COL_UNIT column each) buffered per matmul core
# Strip slots per port CB: the reader keeps 2 strips in flight (read-ahead) and 3 slots leave one for its consumer
# (measured on kimi_k27_dflash_fc: 2 slots 99.0 us, 3 slots 98.2 us; 3 slots without read-ahead 100.1 us). 3 slots
# only while the 4 port CBs stay within PORT_CB_BUDGET: the spare column also holds the bank-uniform L1 tensors of
# every cached geometry (partial tensor, flags) above its CBs; 80 KB strips at 3 slots (960 KB of CBs) clashed with
# ~600 KB of them (two op instances x 3 geometries in one process), at 2 slots (640 KB) they fit.
STRIP_DEPTH, STRIP_DEPTH_MIN = 3, 2
# Fused arrival increments: each one stalls the receiving router until its write has landed, ~0.31 us of link time
# per increment (perf_experiments/transport_rate stream bench, Galaxy row). A port sends two streams, each with its own
# interval (and an increment on its last strip):
#   relay stream  steps 0 .. G-3, consumed by the downstream port one whole step later: one increment per half step
#                 (inc_relay = ceil(strips per step / 2)) keeps half a step of slack and sends 4 instead of 14 (measured
#                 transport-only: every 2 strips 90.9 us, half a step 87.2, a whole step 91.4: the step boundary stalls)
#   final stream  step G-2, consumed by the downstream final core as it lands: every INC_FINAL strips (the tail after
#                 the last landing is one batch; 4 strips measured 88.6 us vs 87.2 at 2)
INC_FINAL = 2
# Bench overrides (measurement only): MRS_INC_RELAY / MRS_INC_FINAL replace the intervals above.
_INC_RELAY_ENV, _INC_FINAL_ENV = os.environ.get("MRS_INC_RELAY"), os.environ.get("MRS_INC_FINAL")

KB_TARGET = 32  # K tiles per in0 / in1 block: the largest divisor of Kt <= this (measured: 24 -> 234.5, 32 -> 230.7, 48 -> 230.8, 96 -> 236.3 us)
L1_BUDGET = 1_461_120  # bytes the allocator hands out per core on Blackhole
PORT_CB_BUDGET = L1_BUDGET // 2  # the 4 port strip CBs (STRIP_DEPTH above)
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
    # own-block units per matmul core (the last transport step, indices >= (G - 1) 2 Ht, are the core's last rounds)
    final_first = (G - 1) * 2 * Ht
    own_max = max(len([r for r in range(len(range(j, Nt, mm_cols))) if r * mm_cols + j >= final_first]) for j in range(mm_cols))
    if own_max > OWN_MAX:
        raise NotImplementedError(f"matmul_reduce_scatter: {own_max} own-block units per matmul core (max {OWN_MAX})")
    KB = max(d for d in range(1, min(Kt, KB_TARGET) + 1) if Kt % d == 0)
    while True:
        l1 = m_band * Kt * TILE_BYTES + W_DEPTH * Kt * COL_UNIT * 1088 + max_rounds * m_band * COL_UNIT * TILE_BYTES
        l1 += (m_band * COL_UNIT * 4096) if KB < Kt else 0
        l1 += max(1, own_max) * (3 * m_band * COL_UNIT + 1) * TILE_BYTES  # own / landed / sum units + add commands
        if l1 <= L1_BUDGET - 64 * 1024 or KB == 1:
            break
        KB = max(d for d in range(1, KB) if Kt % d == 0)
    if l1 > L1_BUDGET - 64 * 1024 or Kt % KB:
        raise NotImplementedError(f"matmul_reduce_scatter: band of A ({m_band} x {Kt} tiles) does not fit L1")
    if Ht % num_links:
        raise NotImplementedError(f"matmul_reduce_scatter: half width {Ht} tiles does not split over {num_links} links")
    if mm_rows * mm_cols > FLAG_WORDS:
        raise NotImplementedError("matmul_reduce_scatter: more matmul cores than progress flags")
    rows_per_link = mm_rows // num_links
    strip_tiles = mm_rows * m_band  # a whole output column of the half (link l takes columns c = l, l + L, ...)
    payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
    packet_tiles = max(1, min(payload // TILE_BYTES, strip_tiles))
    packets_per_strip = -(-strip_tiles // packet_tiles)
    strip_depth = STRIP_DEPTH if 4 * STRIP_DEPTH * strip_tiles * TILE_BYTES <= PORT_CB_BUDGET else STRIP_DEPTH_MIN
    # L1 landing (Perf 2): one landing CB with a slot per strip a port receives in a call (the relay stream: (G - 2)
    # steps; at G = 2 the final cores' one step), beside cb_own_strip + cb_pass_strip, on the ports and final cores.
    # Whether it fits is decided per call against the lowest occupied L1 address (landing_mode()).
    land_l1_bytes = max(G - 2, 1) * (Ht // num_links) * strip_tiles * TILE_BYTES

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
        mm_logical_x=mm_logical_x, m_band=m_band, Mt=Mt, Kt=Kt, Nt=Nt, KB=KB, Ht=Ht, Bt=Nt // G,
        max_rounds=max_rounds, rows_per_link=rows_per_link, strip_tiles=strip_tiles,
        packet_tiles=packet_tiles, packets_per_strip=packets_per_strip, num_links=num_links, gy=gy,
        strip_depth=strip_depth, land_l1_bytes=land_l1_bytes,
        land_pages_per_port=(G - 1) * (Ht // num_links) * packets_per_strip,
        own_max=own_max, lflag_words=-(-(max_rounds + max(1, own_max)) // 8) * 8,
    )
    p["mm_crs"] = _rect(mm_logical_x[0], 0, mm_logical_x[-1], mm_rows - 1)
    p["spare_crs"] = _rect(spare_x, 0, spare_x, gy - 1)
    _PLAN_CACHE[key] = (mesh_device, p)
    return p


_SCRATCH_CACHE = {}


def scratch(mesh_device, p):
    """Persistent per-mesh buffers (allocated once, same address on every chip): the L1 tensor backing every matmul
    core's cb_partial_out, the ports' progress flags (zero-initialized; each call leaves them at zero), the landed
    flags and the arrival / ready global semaphores (blocking initial write at creation, no host sync per call). The DRAM
    landing pages of the carve-out are allocated on first use (dram_landing())."""
    key = (id(mesh_device), p["mm_rows"], p["mm_cols"], p["max_rounds"], p["m_band"], p["spare_x"], p["num_links"],
           p["land_pages_per_port"], p["packet_tiles"], p["lflag_words"])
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
    sems = tuple(ttnn.create_global_semaphore(mesh_device, p["spare_crs"], 0) for _ in range(2))
    lflag_mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(p["mm_crs"], (1, p["lflag_words"]), ttnn.ShardOrientation.ROW_MAJOR),
    )
    lflags = ttnn.from_torch(
        torch.zeros((n_mm, p["lflag_words"]), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=lflag_mem,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    out = dict(partial=partial, flags=flags, sems=sems, lflags=lflags)
    _SCRATCH_CACHE[key] = (mesh_device, out)
    return out


def dram_landing(mesh_device, p, buffers):
    """The carve-out's DRAM landing (same address on every chip), allocated once per geometry on first use."""
    if "landing" not in buffers:
        n_pages = 2 * p["num_links"] * p["land_pages_per_port"]
        buffers["landing"] = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, n_pages, p["packet_tiles"] * 1024]),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            mesh_device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
    return buffers["landing"]


def landing_mode(mesh_device, p):
    """(l1_landing, port strip depth) for this call. L1 landing needs its slots for the whole call (p["land_l1_bytes"])
    plus cb_own_strip and cb_pass_strip, from the CB base up to the lowest L1 address any live tensor occupies (L1
    tensors are allocated top-down, bank-uniform, on every core; another geometry's cached scratch or the caller's
    tensors lower it). If neither strip depth fits: the DRAM-landing carve-out, its 4 strip CBs at p["strip_depth"].
    The override MRS_LANDING=dram|l1 is for measurement and tests only."""
    force = os.environ.get("MRS_LANDING")
    strip_bytes = p["strip_tiles"] * TILE_BYTES
    if force == "dram":
        return False, p["strip_depth"]
    base = int(ttnn.get_allocator_base_address(mesh_device, ttnn.BufferType.L1))
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1)
    used = [int(b["address"]) for b in view.block_table if b.get("allocated") == "yes"]
    room = min(used) if used else int(view.total_bytes_per_bank)  # block addresses are relative to the base
    for depth in (STRIP_DEPTH, STRIP_DEPTH_MIN):
        if p["land_l1_bytes"] + 2 * depth * strip_bytes <= room:
            return True, depth
    if force == "l1":
        raise NotImplementedError(f"matmul_reduce_scatter: L1 landing ({p['land_l1_bytes']} B) does not fit {room} B")
    return False, p["strip_depth"]


def inc_intervals(strips_per_step):
    """(relay, final) strips per arrival increment for a port's two streams."""
    final = int(_INC_FINAL_ENV) if _INC_FINAL_ENV else INC_FINAL
    relay = int(_INC_RELAY_ENV) if _INC_RELAY_ENV else max(final, -(-strips_per_step // 2))
    return relay, final


def create_mesh_program_descriptor(mesh_device, a, w, output, p, buffers, *, math_fidelity, l1_landing, strip_depth):
    """One ProgramDescriptor per chip; only runtime args differ between chips. l1_landing / strip_depth: landing_mode()."""
    G, Ht, Bt, Nt, Kt, KB = p["G"], p["Ht"], p["Bt"], p["Nt"], p["Kt"], p["KB"]
    mm_rows, mm_cols, m_band = p["mm_rows"], p["mm_cols"], p["m_band"]
    rpl, strip = p["rows_per_link"], p["strip_tiles"]
    INC_RELAY, INC_FINAL = inc_intervals(Ht // p["num_links"])
    pkt, pps = p["packet_tiles"], p["packets_per_strip"]
    partial, flags = buffers["partial"], buffers["flags"]
    landing = None if l1_landing else dram_landing(mesh_device, p, buffers)
    arrival_addr, ready_addr = (int(ttnn.get_global_semaphore_address(s)) for s in buffers["sems"])
    a_addr, w_addr, out_addr = int(a.buffer_address()), int(w.buffer_address()), int(output.buffer_address())
    partial_addr, flag_addr = (int(t.buffer_address()) for t in (partial, flags))
    land_addr = 0 if l1_landing else int(landing.buffer_address())
    lflag_addr = int(buffers["lflags"].buffer_address())
    final_first = (G - 1) * 2 * Ht  # first transport index of the own block
    own_max, order_off = p["own_max"], p["max_rounds"]
    land_page_bytes = pkt * TILE_BYTES
    unit_tiles = m_band * COL_UNIT
    out_row_tiles = Nt // G
    virt = lambda x, y: mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    mm_crs = p["mm_crs"]
    mm_x = p["mm_logical_x"]
    dram = mesh_device.dram_grid_size()
    num_banks = int(dram.x) * int(dram.y)
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    land_ct = [] if l1_landing else list(ttnn.TensorAccessorArgs(landing).get_compile_time_args())
    out_ct = list(ttnn.TensorAccessorArgs(output).get_compile_time_args())
    mm_compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=math_fidelity, fp32_dest_acc_en=True, math_approx_mode=False
    )
    port_compute_cfg = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    # Ports: dynamic NoC mode, both RISCs on NoC1. The 4 ports share one grid column: on NoC0 every gather response
    # (+X, then +Y) would funnel down that column's links; on NoC1 (-Y, then -X) each port's inbound data arrives
    # along its own row.
    dm_dyn = lambda risc, noc: ttnn.DataMovementConfigDescriptor(
        processor=getattr(ttnn.DataMovementProcessor, risc), noc=noc, noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC
    )
    dm = lambda risc, noc: ttnn.DataMovementConfigDescriptor(processor=getattr(ttnn.DataMovementProcessor, risc), noc=noc)
    zones = [("MRS_STAGE_ZONES", "1")] if os.environ.get("MRS_STAGE_ZONES") == "1" else []
    zones += [("MRS_ABL_" + x.strip().upper(), "1") for x in os.environ.get("MRS_ABLATE", "").split(",") if x.strip()]
    zones += [("MRS_L1_LANDING", "1")] if l1_landing else []
    zones += [("MRS_RA_LA", os.environ["MRS_RA_LA"])] if os.environ.get("MRS_RA_LA") else []  # measurement only  # MRS_ABLATE=wread,wmcast,aband,mm,send,gather,store: payload stubs for the perf breakdown (sync kept); measurement only
    port_define = [("MRS_PORT", "1")] + zones

    mesh_desc = ttnn.MeshProgramDescriptor()
    for grp in p["groups"]:
        for s, coord in enumerate(grp):
            program = ttnn.ProgramDescriptor()
            ports = {(d, l): p["ports"][(coord, d, l)] for d in (0, 1) for l in range(p["num_links"])}
            finals = {(d, l): p["ports"][(coord, "fin", d, l)] for d in (0, 1) for l in range(p["num_links"])}
            port_cores = list(ports.values())
            port_crs = _crs(port_cores)
            final_crs = _crs(list(finals.values()))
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
            if KB < Kt:
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=unit_tiles * 4096,
                        core_ranges=mm_crs,
                        format_descriptors=[ttnn.CBFormatDescriptor(CB_MM_INTERM, ttnn.float32, 4096)],
                    )
                )
            port_strip_cbs = (CB_OWN_STRIP, CB_PASS_STRIP) if l1_landing else (CB_OWN_STRIP, CB_LANDED_STRIP, CB_PASS_STRIP, CB_SUM_STRIP)
            for idx in port_strip_cbs:
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=strip_depth * strip * TILE_BYTES,
                        core_ranges=port_crs,
                        format_descriptors=[ttnn.CBFormatDescriptor(idx, ttnn.bfloat16, TILE_BYTES)],
                    )
                )
            for idx in (CB_OWN_UNIT, CB_LANDED_UNIT, CB_SUM_UNIT, CB_OWN_CMD):
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=max(1, own_max) * (1 if idx == CB_OWN_CMD else unit_tiles) * TILE_BYTES,
                        core_ranges=mm_crs,
                        format_descriptors=[ttnn.CBFormatDescriptor(idx, ttnn.bfloat16, TILE_BYTES)],
                    )
                )
            if l1_landing:
                # L1 landing, FIRST in the list: the same address on the ports and final cores of every chip, so a
                # port's own view of it addresses the peer. Every strip a port receives in a call has its own slot
                # (strip g at g x strip bytes), written once per call after the ready fence: no credits. Ports: the
                # relay stream; cb_landed_strip (pushed by the reader when the arrival counter covers the strip) and
                # cb_sum_strip (compute packs the fp32 sum in place, the writer sends it on) are two views of the same
                # slots. Final cores: the final stream (the own block) in the first strips of the same CB.
                cbs = [
                    ttnn.CBDescriptor(
                        total_size=p["land_l1_bytes"],
                        core_ranges=port_crs.merge(final_crs),
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(CB_LANDED_STRIP, ttnn.bfloat16, TILE_BYTES),
                            ttnn.CBFormatDescriptor(CB_SUM_STRIP, ttnn.bfloat16, TILE_BYTES),
                        ],
                    )
                ] + cbs
            program.cbs = cbs

            # ---------------- matmul cores ----------------
            mm_rd_rt, mm_wr_rt, mm_cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            targets = []
            for group in (ports, finals):
                for d in (0, 1):
                    for l in range(p["num_links"]):
                        v = virt(group[(d, l)].x, group[(d, l)].y)
                        targets += [v.x, v.y]
            for i in range(mm_rows):
                for j in range(mm_cols):
                    x = mm_x[j]
                    rounds = len(range(j, Nt, mm_cols))
                    slot = i * mm_cols + j
                    n_own = len([r for r in range(rounds) if r * mm_cols + j >= final_first])
                    mm_rd_rt[x][i] = [a_addr, i * m_band, rounds, j, flag_addr, slot, land_addr, lflag_addr, i, n_own] + targets
                    mm_wr_rt[x][i] = [w_addr, s, j, rounds, out_addr, i * m_band, n_own, lflag_addr]
                    mm_cp_rt[x][i] = [rounds, n_own]
            mm_reader = ttnn.KernelDescriptor(
                kernel_source=READER,
                core_ranges=mm_crs,
                compile_time_args=[
                    CB_ACT_BAND, CB_PARTIAL_OUT, m_band, Kt, KB, (G - 1) * 2 * Ht, unit_tiles, mm_cols, Ht, p["num_links"],
                    num_banks, CB_OWN_UNIT, CB_LANDED_UNIT, G, pps, pkt, land_page_bytes, p["land_pages_per_port"],
                    CB_OWN_CMD, order_off, max(1, own_max),
                ] + a_ct + land_ct,
                defines=zones,
                runtime_args=mm_rd_rt,
                config=dm_dyn("RISCV_1", NOC0),
            )
            mm_writer = ttnn.KernelDescriptor(
                kernel_source=WRITER,
                core_ranges=mm_crs,
                compile_time_args=[
                    CB_WEIGHT_BLOCK, Kt, KB, Nt, Ht, Bt, G, mm_cols, num_banks, W_DEPTH, CB_SUM_UNIT, out_row_tiles, m_band,
                    order_off,
                ] + w_ct + out_ct,
                defines=zones,
                runtime_args=mm_wr_rt,
                # Dynamic NoC mode (both matmul DM kernels: one mode per core): the W reads use both NoCs.
                config=dm_dyn("RISCV_0", NOC1),
            )
            mm_compute = ttnn.KernelDescriptor(
                kernel_source=COMPUTE,
                core_ranges=mm_crs,
                compile_time_args=[CB_ACT_BAND, CB_WEIGHT_BLOCK, CB_PARTIAL_OUT, CB_MM_INTERM, m_band, COL_UNIT, KB, Kt,
                                   CB_OWN_UNIT, CB_LANDED_UNIT, CB_SUM_UNIT, CB_OWN_CMD],
                defines=zones,
                runtime_args=mm_cp_rt,
                config=mm_compute_cfg,
            )
            # A: one multicast group per grid row; core (i mod row size) of row i streams the band one part (one row of
            # one K block) at a time (flag signal carrying the part count, no handshake: each part has its own slot).
            # Flag, not Counter: the payload goes out linked and the sender never waits for its acks (Counter: 3.45 us
            # per 112 KB K block, flag 1.8; band 14.3 -> ~10.5 us, op 121.1 -> 118.7 us on kimi_k27_dflash_fc).
            # Staggered senders read DRAM into distinct columns (one sender column funnels every row's NoC0 read
            # responses down one column's links). Rotating senders (every core of the row sending part of the band)
            # were measured 3-4x slower: concurrent multicasts into one row contend for its links.
            act_mc = ttnn.Mcast(
                mesh_device,
                ttnn.McastConfig(noc=NOC0, handshake=False, data_ready=ttnn.McastDataReady.Flag),
                mm_crs,
                mm_cols,
                ttnn.McastFixedSenderConfig(sender_index=0, placement=ttnn.McastSenderPlacement.Staggered),
                ttnn.McastCoreOrder.RowMajor,
            )
            act_mc.attach(program, "act", [mm_reader], 0)
            # W: one multicast group per grid column, core ((j + rows/2) mod column size) sends (staggered: distinct
            # rows, and never the A-band sender of its row, which is column i of row i), with a handshake (slots are
            # reused). Measured: sender index rows/2 vs 0, 1.5-2.6 us faster (fastest chip).
            wgt_mc = ttnn.Mcast(
                mesh_device,
                ttnn.McastConfig(noc=NOC1, handshake=True),
                mm_crs,
                mm_rows,
                ttnn.McastFixedSenderConfig(sender_index=mm_rows // 2, placement=ttnn.McastSenderPlacement.Staggered),
                ttnn.McastCoreOrder.ColumnMajor,
            )
            wgt_mc.attach(program, "wgt", [mm_writer], act_mc.next_semaphore_id())

            # ---------------- port cores ----------------
            down = grp[(s + 1) % G], grp[(s - 1) % G]
            pr_rt, pc_rt, pw_rt, fw_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            me = _node(mesh_device, coord)
            pending_fabric, pw_args = [], {}
            for (d, l), core in ports.items():
                land_base = (d * p["num_links"] + l) * p["land_pages_per_port"]
                mm_vx = [virt(x, 0).x for x in mm_x]
                mm_vy = [virt(mm_x[0], q).y for q in range(mm_rows)]
                sps = Ht // p["num_links"]  # strips per step per link
                pr_rt[core.x][core.y] = [
                    partial_addr, flag_addr, arrival_addr, land_addr, land_base, d, l, 0, G - 1, 0,
                ] + mm_vx + mm_vy
                pc_rt[core.x][core.y] = [(G - 2) * sps]
                fcore = finals[(d, l)]
                # Final core: landing notifier for the own block (the matmul cores add + store their own units)
                fw_rt[fcore.x][fcore.y] = [arrival_addr, flag_addr, lflag_addr, d, l] + mm_vx + mm_vy
                peer = down[d]
                down_port = p["ports"][(peer, d, l)]  # reads the landing pages I write: its arrival counter
                ready_port = p["ports"][(peer, 1 - d, l)]  # writes into this chip: my ready goes to it
                fin_port = p["ports"][(peer, "fin", d, l)]  # adds and stores the peer's own block
                dv, rv = virt(down_port.x, down_port.y), virt(ready_port.x, ready_port.y)
                fv = virt(fin_port.x, fin_port.y)
                pn = _node(mesh_device, peer)
                pw_args[(core.x, core.y)] = [
                    land_addr, arrival_addr, ready_addr, flag_addr, land_base, dv.x, dv.y, rv.x, rv.y, fv.x, fv.y,
                    int(pn.mesh_id), int(pn.chip_id),
                ]
                pending_fabric.append((core, peer, p["links"][(coord, d)][1][l]))
            port_reader = ttnn.KernelDescriptor(
                kernel_source=READER,
                core_ranges=port_crs,
                compile_time_args=[
                    CB_OWN_STRIP, CB_LANDED_STRIP, CB_PASS_STRIP, strip, unit_tiles, mm_rows, mm_cols, Ht, G, pps, pkt,
                    INC_RELAY, land_page_bytes, p["num_links"], INC_FINAL, strip_depth,
                ] + land_ct,
                defines=port_define,
                runtime_args=pr_rt,
                config=dm_dyn("RISCV_1", NOC1),
            )
            port_compute = ttnn.KernelDescriptor(
                kernel_source=COMPUTE,
                core_ranges=port_crs,
                compile_time_args=[CB_OWN_STRIP, CB_LANDED_STRIP, CB_SUM_STRIP, strip],
                defines=port_define,
                runtime_args=pc_rt,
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
                    CB_PASS_STRIP, CB_SUM_STRIP, strip, Ht, G, pps, pkt, INC_RELAY, land_page_bytes, mm_rows * mm_cols,
                    p["num_links"], INC_FINAL,
                ] + land_ct,
                defines=port_define,
                runtime_args=pw_rt,
                config=dm_dyn("RISCV_0", WRITER_NOC),
            )
            final_writer = ttnn.KernelDescriptor(
                kernel_source=WRITER,
                core_ranges=final_crs,
                compile_time_args=[Ht, INC_FINAL, mm_rows * mm_cols, p["num_links"], mm_rows, mm_cols, G, CB_LANDED_STRIP,
                                   strip * TILE_BYTES],
                defines=port_define + [("MRS_FINAL", "1")],
                runtime_args=fw_rt,
                config=dm_dyn("RISCV_0", WRITER_NOC),
            )
            program.kernels = [mm_reader, mm_writer, mm_compute, port_reader, port_compute, port_writer, final_writer]
            r, c = coord
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc
