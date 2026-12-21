# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — host side: cluster checks, the work plan, and one MeshProgramDescriptor (op_design.md).

Per chip s of a G-chip ring along `cluster_axis`, two direction groups of matmul cores (E: sigma=+1, sends toward
s+1; W: sigma=-1, toward s-1) each own one half of the output columns. On ring step t a group computes its half of
the owner block o = (s - sigma (1 + t)) mod G (farthest destination first); for t > 0 it adds the partial the upstream
chip (s - sigma) computed for the same tiles one step earlier; for t < G-1 it sends the sum to chip s + sigma; at
t = G-1 the block is this chip's own (o = s) and is written to the output.

Core layout (logical): row 0 is the transport strip (one port core per direction and link, placed per chip under its
link's Ethernet core); direction group d occupies x in [d gr, (d+1) gr) (row part i = block tile rows), y in
[1, 1 + gc) (column part j = nb tile columns of the half). A rows are multicast down each column-part line (channel
"a", reader), W strips along each row-part line (channel "w", writer); W stays resident for the call.

Startup in the order the links consume it (first_packet_priority): each step is C = 2 pieces (column chunks of a
core's strip), W is fed chunk by chunk (chunk-major in cb_wgt), so step 0's chunk 0 (the first piece) needs only half
of every strip; the writer hands step-0 pieces to the port between W rounds; A step 1 is read once the A sender's own W
round A1_AFTER_W_ROUND has landed (DRAM to W first).
"""

from __future__ import annotations

import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
_Topology = ttnn._ttnn.operations.ccl.Topology
TILE = 32

# CB indices (semantic names in the kernels)
CB_ACT, CB_WGT, CB_IDENT, CB_ARRIVAL = 0, 1, 2, 3
CB_OUTBOX, CB_FINAL = 16, 17
# Program-local semaphores 0 .. (G-1) C - 1 on the port cores: piece q's READY MASK. Served matmul core number idx (its
# position in the port's served list) adds 1 << idx once it has written piece q into the port's stage: each core adds
# its own bit exactly once per piece, so the word is the set of cores that have staged piece q (no carries, never a
# count). One word per piece: a single running count could reach (q+1) ncores while a slow core has not staged piece q
# yet (faster cores already counting piece q+1).
PORT_SEM_BASE = 0

DEST_TILES_FP32_HALF_SYNC = 4

# Block / depth knobs (op_design.md "Blocking Model"). One source of truth each.
A_DEPTH = 2  # A row blocks in flight (cb_act)
W_ROUNDS = 8  # W multicast rounds per row-part line (reads pipelined with the multicast; step 0 consumes each
#              round as it lands, so more rounds = a shorter matmul tail after the last one: 8 measured best). With
#              C chunks the strip goes chunk by chunk: W_ROUNDS / C rounds per chunk, each of C x the K rows (the same
#              tiles per round), so step 0's chunk 0 (the first piece on the links) waits for half the strip only.
A1_AFTER_W_ROUND = 5  # an A sender reads step 1's rows once its own core has landed W round 5 (of 8): DRAM to W first
#                       (step 1 waits for the whole strip anyway); 5 measured best of 3 / 5 / 6 / 7 / none
# Port handoff (overlap_batch_handoff, hop_chain_latency): each matmul core writes its packed piece into its slot of the
# port's stage (the port core's own row-0 landing shard, which no traffic lands in) and then adds its bit to the
# piece's ready mask; the port sends each packet as soon as the cores it covers have staged. The upstream chip sends in
# served-core order, so the downstream cores pack in that order and the next hop's first packets leave while this hop's
# last are still landing.
SEND_BATCH_MAX = 4  # packets per flush on a port (= packet headers in its ring, <= 12 per RISC)
# Transport (transport_contiguous_landing): a port sends its piece (all served cores' tiles, contiguous in its stage) in
# full packets of PKT_TILES_MAX tiles (capped by the fabric payload) into ONE landing buffer on the downstream chip's
# landing core of that (direction, link); every INC_EVERY-th packet and the last carry a fused increment of the landing
# core's counter. The landing core's forwarder (on NoC1) writes each served core's bytes into the core's landing slot
# once they are complete and signals it (hop_chain_latency). Per-core packets cost ~580 ns each on this fabric whatever
# their size: full 14 KB packets instead of one per core.
PKT_TILES_MAX = 7
INC_EVERY = 4
CHUNKS = 2  # C: chunks per core per step (pieces per step). 2 halves the first piece's W (first packet 17.7 -> 12.3 us
#            on glm53_q_a_proj_rows); clamped to a divisor of nb and to the port's semaphore budget

MAX_PORT_SEMAPHORES = 10  # program-local ids per port core: one per piece, + fabric connection ids (16 per core)
L1_BUDGET_BYTES = 1024 * 1024  # per-core CB + scratch budget (leaves room for the L1 output pages and semaphores)

E, W = 0, 1
SIGMA = {E: 1, W: -1}

_SEM_CACHE = {}
_SCRATCH_CACHE = {}
_ETH_CHANNEL_CACHE = {}
_ARCH_ETH = {}


# ----------------------------------------------------------------------------------------------------------------------
# Cluster checks (ValueError: the live cluster cannot do what the call asks)
# ----------------------------------------------------------------------------------------------------------------------


def _fabric_node(mesh_device, coord):
    return mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))


def _groups(mesh_shape, cluster_axis):
    rows, cols = mesh_shape
    if cluster_axis == 1:
        return [[(r, c) for c in range(cols)] for r in range(rows)]
    return [[(r, c) for r in range(rows)] for c in range(cols)]


def _config_wraps(fabric_config, cluster_axis):
    fc = ttnn.FabricConfig
    if fabric_config in (fc.FABRIC_2D_TORUS_XY, fc.FABRIC_1D_RING):
        return True
    if fabric_config == fc.FABRIC_2D_TORUS_X:
        return cluster_axis == 1
    if fabric_config == fc.FABRIC_2D_TORUS_Y:
        return cluster_axis == 0
    return False


def check_cluster(mesh_device, a, w, *, cluster_axis, scatter_dim, topology, num_links, memory_config):
    """Raise ValueError for a request the live cluster (or the tensors) cannot satisfy; return the ring description."""
    mesh_shape = tuple(mesh_device.shape)
    G = mesh_shape[cluster_axis]
    if G < 2:
        raise ValueError(f"matmul_reduce_scatter: cluster_axis={cluster_axis} has {G} device(s); need >= 2")
    a_shape, w_shape = list(a.shape), list(w.shape)
    if len(a_shape) < 2 or any(d != 1 for d in a_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: A must be (..., M, K) with leading dims 1, got {a_shape}")
    if len(w_shape) != 2:
        raise ValueError(f"matmul_reduce_scatter: W must be (K, N), got {w_shape}")
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    if w_shape[0] != K:
        raise ValueError(f"matmul_reduce_scatter: K mismatch, A {a_shape} vs W {w_shape}")
    for t, what in ((a, "input_tensor"), (w, "weight")):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM interleaved")
    if M % (TILE * G):
        raise ValueError(f"matmul_reduce_scatter: M={M} does not split into {G} tile-aligned row blocks")
    if memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("matmul_reduce_scatter: the output must be DRAM or L1 interleaved (sharded is not allowed)")
    fabric_config = ttnn.get_fabric_config(mesh_device)
    if topology == _Topology.Ring and not _config_wraps(fabric_config, cluster_axis):
        raise ValueError(f"matmul_reduce_scatter: Ring on {fabric_config} does not wrap cluster_axis={cluster_axis}")
    groups = _groups(mesh_shape, cluster_axis)
    links = {}
    usable = None
    for grp in groups:
        for p, coord in enumerate(grp):
            for d in (E, W):
                peer = grp[(p + SIGMA[d]) % G]
                got = list(ttnn.get_forwarding_link_indices(mesh_device, _fabric_node(mesh_device, coord),
                                                            _fabric_node(mesh_device, peer)))
                if not got:
                    raise ValueError(f"matmul_reduce_scatter: no fabric link {coord} -> {peer} (no wrap link for a Ring "
                                     f"along cluster_axis={cluster_axis})")
                links[(coord, d)] = got
                usable = len(got) if usable is None else min(usable, len(got))
    L = usable if num_links is None else num_links
    if L > usable:
        raise ValueError(f"matmul_reduce_scatter: num_links={num_links} but only {usable} usable per hop")
    return {"G": G, "groups": groups, "links": links, "L": L, "M": M, "K": K, "N": N}


# ----------------------------------------------------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------------------------------------------------


def _largest_divisor_at_most(n, cap):
    for d in range(min(n, cap), 0, -1):
        if n % d == 0:
            return d
    return 1


def plan(mesh_device, cluster):
    """Block and core-assignment knobs for the case (op_design.md "Work Distribution")."""
    G, L = cluster["G"], cluster["L"]
    Mt, Kt, Nt = cluster["M"] // TILE, cluster["K"] // TILE, cluster["N"] // TILE
    if Nt % 2:
        raise ValueError(f"matmul_reduce_scatter: N={cluster['N']} must split into two whole-tile halves (one per "
                         "ring direction)")
    grid = mesh_device.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    Mb, Nh = Mt // G, Nt // 2
    gr = _largest_divisor_at_most(Mb, gx // 2)  # row parts per group (x); two groups side by side
    gc = _largest_divisor_at_most(Nh, gy - 1)  # column parts per group (y); row 0 is the transport strip
    mb, nb = Mb // gr, Nh // gc
    C = _largest_divisor_at_most(nb, max(1, min(CHUNKS, MAX_PORT_SEMAPHORES // (G - 1))))
    nc = nb // C
    sbw = _largest_divisor_at_most(nc, DEST_TILES_FP32_HALF_SYNC)
    P = mb * nc
    max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
    if P * 2048 > max_payload:
        raise ValueError(f"matmul_reduce_scatter: a piece of {P} tiles exceeds the fabric payload ({max_payload} B)")
    n_group = gr * gc
    if n_group % L:
        raise ValueError(f"matmul_reduce_scatter: {n_group} cores per direction do not split over {L} links")
    ncores_port = n_group // L
    if ncores_port > 32:
        raise ValueError(f"matmul_reduce_scatter: {ncores_port} cores per port exceed the 32 bits of a port's ready mask")
    send_batch = _largest_divisor_at_most(ncores_port, SEND_BATCH_MAX)
    landing_tiles = (G - 1) * C * P
    piece_tiles_port = ncores_port * P  # one port's piece: all its served cores, contiguous on the landing core
    pkt_tiles = max(1, min(PKT_TILES_MAX, max_payload // 2048, piece_tiles_port))
    w_rows = min(Kt, -(-Kt // min(Kt, W_ROUNDS)) * C)  # K rows per W round (of one chunk's nc columns)
    w_rounds = C * -(-Kt // w_rows)
    if (G - 1) * C > MAX_PORT_SEMAPHORES:
        raise ValueError(f"matmul_reduce_scatter: {(G - 1) * C} pieces need one port semaphore each (max "
                         f"{MAX_PORT_SEMAPHORES})")
    # L1 ledger (op_design.md): matmul core = cb_act + cb_wgt + cb_ident + landing/outbox shard + cb_final; row-0 core =
    # the landing buffer (a landing core's arrivals, a port's stage). bf8b W page 1088 B, bf16 pages 2048 B.
    matmul_l1 = (A_DEPTH * mb * Kt * 2048 + Kt * nb * 1088 + 2048 + 2 * landing_tiles * 2048 + C * P * 2048)
    port_l1 = (G - 1) * C * piece_tiles_port * 2048  # landing buffer = stage (row 0)
    if max(matmul_l1, port_l1) > L1_BUDGET_BYTES:
        raise ValueError(f"matmul_reduce_scatter: {max(matmul_l1, port_l1)} B of L1 per core needed, budget "
                         f"{L1_BUDGET_BYTES} B (shape too large for the resident-W plan)")
    return {
        "G": G, "L": L, "Mt": Mt, "Kt": Kt, "Nt": Nt, "Mb": Mb, "Nh": Nh, "gr": gr, "gc": gc, "mb": mb, "nb": nb,
        "C": C, "nc": nc, "sbw": sbw, "P": P, "ncores_port": ncores_port, "send_batch": send_batch,
        "piece_tiles_port": piece_tiles_port, "pkt_tiles": pkt_tiles,
        "landing_tiles": landing_tiles, "w_rows": w_rows, "w_rounds": w_rounds, "grid": (gx, gy),
    }


def matmul_cores(p):
    """[(d, i, j, k, logical CoreCoord)], k = i gc + j the core's index in its direction group."""
    out = []
    for d in (E, W):
        for i in range(p["gr"]):
            for j in range(p["gc"]):
                out.append((d, i, j, i * p["gc"] + j, ttnn.CoreCoord(d * p["gr"] + i, 1 + j)))
    return out


def _matmul_rect(p):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(2 * p["gr"] - 1, p["gc"]))])


# ----------------------------------------------------------------------------------------------------------------------
# Port placement: one core per (direction, link) in the transport strip, the fewest NoC1 hops from / to the link's
# Ethernet core (harvest-aware)
# ----------------------------------------------------------------------------------------------------------------------


def _arch_soc():
    """Blackhole SoC descriptor facts: the physical (x, y) of Ethernet channel i, the Tensix columns, the NoC grid."""
    if not _ARCH_ETH:
        import yaml

        root = os.environ.get("TT_METAL_HOME", os.getcwd())
        soc = yaml.safe_load(open(os.path.join(root, "tt_metal", "soc_descriptors", "blackhole_140_arch.yaml")))
        _ARCH_ETH["eth"] = [tuple(int(v) for v in e.split("-")) for e in soc["eth"]]
        _ARCH_ETH["cols"] = sorted({int(w.split("-")[0]) for w in soc["functional_workers"]})
        _ARCH_ETH["grid"] = (int(soc["grid"]["x_size"]), int(soc["grid"]["y_size"]))
    return _ARCH_ETH


_T2P_CACHE = {}


def _translated_to_physical_x(mesh_device, coord):
    """{translated Tensix x: physical x} of one chip ({} = identity). With NoC translation on, the live Tensix columns
    take the translated x of the k-th column in order and the harvested ones move to the end, so a live column right of
    a harvested one has translated x != physical x (cluster descriptor harvest_mask)."""
    key = (id(mesh_device), coord)
    if key not in _T2P_CACHE:
        if id(mesh_device) not in _T2P_CACHE:
            import yaml

            desc = yaml.safe_load(open(ttnn.cluster.serialize_cluster_descriptor()))
            cols = _arch_soc()["cols"]
            maps = {}
            for chip, uid in desc.get("chip_unique_ids", {}).items():
                h = desc.get("harvesting", {}).get(chip, {})
                tmask = int(h.get("harvest_mask", 0))
                live = [x for i, x in enumerate(cols) if not (tmask >> i) & 1]
                maps[int(uid)] = {cols[k]: px for k, px in enumerate(live)} if h.get("noc_translation", False) else {}
            _T2P_CACHE[id(mesh_device)] = (mesh_device, maps)
        node = _fabric_node(mesh_device, coord)
        uid = int(ttnn.cluster.get_chip_unique_id_from_fabric_node_id(mesh_device, int(node.mesh_id),
                                                                      int(node.chip_id)))
        _T2P_CACHE[key] = (mesh_device, _T2P_CACHE[id(mesh_device)][1].get(uid, {}))
    return _T2P_CACHE[key][1]


def _noc1_hops(src, dst):
    """NoC1 hops from physical src to dst: NoC1 routes -Y, then -X, both wrapping around the grid."""
    gx, gy = _arch_soc()["grid"]
    return (src[1] - dst[1]) % gy + (src[0] - dst[0]) % gx


def _eth_channel(mesh_device, coord, peer, link):
    key = (id(mesh_device), coord, peer, link)
    if key not in _ETH_CHANNEL_CACHE:
        rt = ttnn.setup_fabric_connection(mesh_device, _fabric_node(mesh_device, coord), _fabric_node(mesh_device, peer),
                                          link, ttnn.ProgramDescriptor(), ttnn.CoreCoord(0, 0))
        _ETH_CHANNEL_CACHE[key] = int(rt[0])
    return _ETH_CHANNEL_CACHE[key]


def place_ports(mesh_device, cluster, p):
    """({coord: {(d, l): port}}, {coord: {(d, l): landing core}}), logical CoreCoords in row 0. On Blackhole, per chip,
    each port at the free row-0 core with the fewest NoC1 hops to its link's Ethernet core (the port sends on NoC1:
    -Y into the Ethernet row, then -X, wrapping; a port left of its Ethernet core would cross the whole row), and the
    landing core of direction d traffic arriving on link l at the free row-0 core with the fewest NoC1 hops from the
    Ethernet core it arrives on (the same chip's link (1 - d, l): the receiving router writes on NoC1). Physical
    columns, mapped through the chip's harvest mask (transport_rate: the op's nearest-translated-column placement put
    the ports of 2 of the 4 links left of their Ethernet core on this Galaxy row, 16-17 NoC1 hops; -1.5 us per call)."""
    gx = p["grid"][0]
    blackhole = "BLACKHOLE" in str(mesh_device.arch())
    G = cluster["G"]
    if 4 * cluster["L"] > gx:
        raise ValueError(f"matmul_reduce_scatter: {2 * cluster['L']} ports + {2 * cluster['L']} landing cores do not fit "
                         f"the {gx}-core transport row")
    ports, lcs = {}, {}
    for grp in cluster["groups"]:
        for pos, coord in enumerate(grp):
            dls = [(d, l) for d in (E, W) for l in range(cluster["L"])]
            if blackhole:
                t2p = _translated_to_physical_x(mesh_device, coord)
                phys = []
                for x in range(gx):
                    v = mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, 0))
                    phys.append((t2p.get(int(v.x), int(v.x)), int(v.y)))
                eth = {}
                for d, l in dls:
                    peer = grp[(pos + SIGMA[d]) % G]
                    link = cluster["links"][(coord, d)][l]
                    eth[(d, l)] = _arch_soc()["eth"][_eth_channel(mesh_device, coord, peer, link)]
                port_key = lambda x, dl: (_noc1_hops(phys[x], eth[dl]), x)  # noqa: E731
                landing_key = lambda x, dl: (_noc1_hops(eth[(1 - dl[0], dl[1])], phys[x]), x)  # noqa: E731
            else:  # no Ethernet map: the first free columns, each landing core nearest its link's port
                xs = [int(mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x) for x in range(gx)]
                port_key = lambda x, dl: x  # noqa: E731
                landing_key = lambda x, dl: (abs(xs[x] - xs[mine[(1 - dl[0], dl[1])].x]), x)  # noqa: E731
            taken, mine, landing = set(), {}, {}
            for dl in dls:
                x = min((x for x in range(gx) if x not in taken), key=lambda x: port_key(x, dl))
                taken.add(x)
                mine[dl] = ttnn.CoreCoord(x, 0)
            for dl in dls:
                x = min((x for x in range(gx) if x not in taken), key=lambda x: landing_key(x, dl))
                taken.add(x)
                landing[dl] = ttnn.CoreCoord(x, 0)
            ports[coord], lcs[coord] = mine, landing
    return ports, lcs


# ----------------------------------------------------------------------------------------------------------------------
# Persistent device state (created once per mesh; never per call): global semaphores and the L1 scratch
# ----------------------------------------------------------------------------------------------------------------------


def _global_semaphores(mesh_device, p):
    """(arrival, fence, landing) global semaphores over the whole worker grid (same address on every core and chip),
    initial value 0. Creation writes the initial value with a blocking write, once; every call leaves them at 0."""
    key = (id(mesh_device), p["grid"])
    if key not in _SEM_CACHE:
        gx, gy = p["grid"]
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        sems = tuple(ttnn.create_global_semaphore(mesh_device, cores, 0) for _ in range(3))
        _SEM_CACHE[key] = (mesh_device, sems)
    return _SEM_CACHE[key][1]


def _scratch(mesh_device, p):
    """Landing + outbox slots of every matmul core: a height-sharded L1 tensor over the matmul rectangle, so each slot
    has the same L1 address on every core of every chip. Cached per mesh and layout (kept alive for traces)."""
    per_core = 2 * p["landing_tiles"]
    ncores = 2 * p["gr"] * p["gc"]
    key = (id(mesh_device), per_core, p["gr"], p["gc"])
    if key not in _SCRATCH_CACHE:
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_matmul_rect(p), (per_core * TILE, TILE), ttnn.ShardOrientation.ROW_MAJOR),
        )
        t = ttnn.allocate_tensor_on_device(
            ttnn.Shape([ncores * per_core * TILE, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, mem
        )
        _SCRATCH_CACHE[key] = (mesh_device, t)
    return _SCRATCH_CACHE[key][1]


_LANDING_CACHE = {}


def _landing(mesh_device, p):
    """Landing buffers of the transport row: a height-sharded L1 tensor over all of row 0 (ports and landing cores are
    placed per chip, so the whole row carries it; same address on every core of every chip), (G-1) C pieces of one
    port's piece_tiles_port tiles per core. Cached per mesh and layout (kept alive for traces)."""
    gx = p["grid"][0]
    per_core = (p["G"] - 1) * p["C"] * p["piece_tiles_port"]
    key = (id(mesh_device), per_core, gx)
    if key not in _LANDING_CACHE:
        row0 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, 0))])
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(row0, (per_core * TILE, TILE), ttnn.ShardOrientation.ROW_MAJOR),
        )
        t = ttnn.allocate_tensor_on_device(
            ttnn.Shape([gx * per_core * TILE, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, mem
        )
        _LANDING_CACHE[key] = (mesh_device, t)
    return _LANDING_CACHE[key][1]


# ----------------------------------------------------------------------------------------------------------------------
# Program descriptors
# ----------------------------------------------------------------------------------------------------------------------


def _cb(index, num_pages, page_bytes, dtype, cores):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_bytes,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)],
    )


def _dm(processor, noc):
    return ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc)


def _zone_defines(role=None):
    """Stage zones (kernels/mrs_zones.hpp) are compiled in only for a per-stage breakdown run (MRS_STAGE_ZONES=1).

    Ablation switches for a perf breakdown (env MRS_ABLATE, comma-separated; perf only, results are wrong): each stubs
    one stage's payload and keeps its synchronization. dram: W / A DRAM reads; mm: the matmul LLK (SKIP_COMPUTE);
    add: the arrival add; gather: the matmul cores' stage writes (the port's handoff); send: fabric payload (header-only
    increments instead);
    out: the output writes."""
    d = [("MRS_STAGE_ZONES", "1")] if os.environ.get("MRS_STAGE_ZONES") == "1" else []
    ab = set(x for x in os.environ.get("MRS_ABLATE", "").split(",") if x)
    flags = {
        "reader": {"dram": "MRS_ABLATE_DRAM"},
        "writer": {"dram": "MRS_ABLATE_DRAM", "out": "MRS_ABLATE_OUT", "gather": "MRS_ABLATE_GATHER"},
        "compute": {"mm": "SKIP_COMPUTE", "add": "MRS_ABLATE_ADD"},
        "port_sender": {"send": "MRS_ABLATE_SEND"},
    }.get(role, {})
    return d + [(v, "1") for k, v in flags.items() if k in ab]


def _chip_program(mesh_device, coord, pos, grp, cluster, p, tensors, placement, sems, math_fidelity):
    a, w, scratch, landing, out = tensors
    ports, lcs = placement
    G, L, gr, gc = p["G"], p["L"], p["gr"], p["gc"]
    Mb, Nh, Kt, Nt = p["Mb"], p["Nh"], p["Kt"], p["Nt"]
    mb, nb, nc, C, P = p["mb"], p["nb"], p["nc"], p["C"], p["P"]
    a_tile, w_tile, o_tile = int(a.buffer_aligned_page_size()), int(w.buffer_aligned_page_size()), 2048
    virt = mesh_device.worker_core_from_logical_core
    n_banks = int(mesh_device.dram_grid_size().x * mesh_device.dram_grid_size().y)  # DRAM interleaving banks
    arrival_sem, fence_sem, lc_sem = (int(ttnn.get_global_semaphore_address(s)) for s in sems)
    lc_landing = int(landing.buffer_address())
    lc_piece_bytes = p["piece_tiles_port"] * 2048  # one port's piece in a landing buffer
    scratch_addr = int(scratch.buffer_address())
    landing_bytes = p["landing_tiles"] * o_tile
    cores = matmul_cores(p)
    rect = _matmul_rect(p)
    my_ports = ports[coord]
    port_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in my_ports.values()])

    program = ttnn.ProgramDescriptor()
    program.cbs = [
        _cb(CB_ACT, A_DEPTH * mb * Kt, a_tile, a.dtype, rect),
        _cb(CB_WGT, Kt * nb, w_tile, w.dtype, rect),
        _cb(CB_IDENT, 1, o_tile, ttnn.bfloat16, rect),
        ttnn.cb_descriptor_from_sharded_tensor(CB_ARRIVAL, scratch, address_offset=0, total_size=landing_bytes),
        ttnn.cb_descriptor_from_sharded_tensor(CB_OUTBOX, scratch, address_offset=landing_bytes,
                                               total_size=landing_bytes),
        _cb(CB_FINAL, C * P, o_tile, ttnn.bfloat16, rect),
    ]

    # --- matmul cores: reader (A feed), writer (W feed, arrivals, outbox, output), compute
    reader_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for d, i, j, k, lc in cores:
        sigma = SIGMA[d]
        rows = [((pos - sigma * (1 + t)) % G) * Mb + i * mb for t in range(G)]
        reader_rt[lc.x][lc.y] = [int(a.buffer_address())] + rows
        port = virt(my_ports[(d, k % L)])
        writer_rt[lc.x][lc.y] = [
            int(w.buffer_address()), d * Nh + j * nb, int(out.buffer_address()), i * mb, d * Nh + j * nb,
            int(port.x), int(port.y), arrival_sem,
            1 << (k // L),  # this core's bit in its port's ready mask (index in the port's served list)
            lc_landing + (k // L) * P * o_tile, lc_piece_bytes,  # this core's piece-0 slot in its port's stage
            # chunk c of this strip is its column block (c + rot) % C, rot = (first column // DRAM banks) % C: W column
            # n lives in bank n % banks (banks | N_t), so the strips' first chunks spread over every bank
            ((d * Nh + j * nb) // n_banks) % C,
        ]
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    # Multicast channels: A down each column-part line (groups of gc, column-major), W along each row-part line
    # (groups of gr, row-major). Diagonal senders spread the DRAM reads over rows / columns.
    a_senders = [ttnn.CoreCoord(x, 1 + ((x % gr) + 3 * (x // gr)) % gc) for x in range(2 * gr)]
    mc_a = ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=ttnn.NOC.RISCV_1_default), rect, gc,
                      ttnn.McastExplicitFixedSenderConfig(a_senders), ttnn.McastCoreOrder.ColumnMajor)
    w_senders = [ttnn.CoreCoord(d * gr + (j % gr), 1 + j) for j in range(gc) for d in (E, W)]
    mc_w = ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=ttnn.NOC.RISCV_0_default), rect, gr,
                      ttnn.McastExplicitFixedSenderConfig(w_senders), ttnn.McastCoreOrder.RowMajor)

    n_pieces = (G - 1) * C
    w_rounds = p["w_rounds"]
    a1_round = min(A1_AFTER_W_ROUND, w_rounds - 1)
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp"),
        core_ranges=rect,
        compile_time_args=[CB_ACT, mb, Kt, G, a_tile, PORT_SEM_BASE + n_pieces] + a_ct,
        runtime_args=reader_rt,
        defines=_zone_defines("reader"),
        config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp"),
        core_ranges=rect,
        compile_time_args=[CB_WGT, CB_IDENT, CB_ARRIVAL, CB_OUTBOX, CB_FINAL, Kt, nb, Nt, p["w_rows"], G, C, mb, nc,
                           w_tile, o_tile, PORT_SEM_BASE, PORT_SEM_BASE + n_pieces, a1_round] + w_ct + o_ct,
        runtime_args=writer_rt,
        defines=_zone_defines("writer"),
        config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp"),
        core_ranges=rect,
        compile_time_args=[CB_ACT, CB_WGT, CB_IDENT, CB_ARRIVAL, CB_OUTBOX, CB_FINAL, mb, nc, nb, p["sbw"], Kt, G, C,
                           p["w_rows"]],
        runtime_args=ttnn.RuntimeArgs(),
        defines=_zone_defines("compute"),
        config=ttnn.ComputeConfigDescriptor(math_fidelity=math_fidelity, fp32_dest_acc_en=True,
                                            math_approx_mode=False, dst_full_sync_en=False),
    )
    # Semaphore ids: the per-piece port counters first (on matmul and port cores: a matmul core computes the port's
    # address from its own get_semaphore(id)), then the A-step-1 flag (matmul cores: the writer sets it once this
    # core's W round a1_round has landed, the A sender waits for it), then the two multicast channels; the fabric
    # connections take the lowest free ids on the port cores afterwards.
    all_cores = ttnn.CoreRangeSet(list(rect.ranges()) + list(port_set.ranges()))
    program.semaphores = [
        ttnn.SemaphoreDescriptor(id=PORT_SEM_BASE + q, core_type=ttnn.CoreType.WORKER, core_ranges=all_cores,
                                 initial_value=0)
        for q in range(n_pieces)
    ] + [ttnn.SemaphoreDescriptor(id=PORT_SEM_BASE + n_pieces, core_type=ttnn.CoreType.WORKER, core_ranges=rect,
                                  initial_value=0)]
    mc_a.attach(program, "a", [reader], PORT_SEM_BASE + n_pieces + 1)
    mc_w.attach(program, "w", [writer], mc_a.next_semaphore_id())

    # --- port cores: the fabric sender of each (direction, link) (its stage is written by its served cores)
    port_sender_rt, fwd_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    me = _fabric_node(mesh_device, coord)
    for (d, l), pc in my_ports.items():
        served = [lc for dd, _, _, k, lc in cores if dd == d and k % L == l]
        xy = []
        for lc in served:
            v = virt(lc)
            xy += [int(v.x), int(v.y)]
        down = grp[(pos + SIGMA[d]) % G]
        peer_port = virt(ports[down][(1 - d, l)])
        lc_down = virt(lcs[down][(d, l)])
        dn = _fabric_node(mesh_device, down)
        port_sender_rt[pc.x][pc.y] = [
            fence_sem, int(peer_port.x), int(peer_port.y), int(dn.mesh_id), int(dn.chip_id),
            int(lc_down.x), int(lc_down.y), lc_landing, lc_sem,
        ] + list(ttnn.setup_fabric_connection(mesh_device, me, dn, cluster["links"][(coord, d)][l], program, pc))
        # this chip's landing core of (d, l): writes the same served cores' slots and signals them (same layout on
        # every chip)
        lcc = lcs[coord][(d, l)]
        fwd_rt[lcc.x][lcc.y] = [lc_landing, lc_sem, arrival_sem, scratch_addr] + xy
    port_sender = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp"),
        core_ranges=port_set,
        compile_time_args=[P, o_tile, p["send_batch"], (G - 1) * C, p["ncores_port"], p["pkt_tiles"], INC_EVERY,
                           PORT_SEM_BASE],
        runtime_args=port_sender_rt,
        defines=[("MRS_PORT", "1")] + _zone_defines("port_sender"),
        config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_1_default),
    )
    lc_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in lcs[coord].values()])
    forwarder = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_forwarder.cpp"),
        core_ranges=lc_set,
        compile_time_args=[(G - 1) * C, p["ncores_port"], P * o_tile, p["pkt_tiles"] * o_tile, INC_EVERY],
        runtime_args=fwd_rt,
        defines=_zone_defines(),
        # NoC1 (north, then west): its writes to the served cores leave up its own column instead of all landing cores'
        # traffic sharing the transport row eastwards on NoC0 (hop_chain_latency)
        config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_1_default),
    )
    program.kernels = [reader, writer, compute, port_sender, forwarder]
    return program


def build_and_launch(mesh_device, a, w, cluster, *, math_fidelity, memory_config):
    p = plan(mesh_device, cluster)
    # precision floor: the arrival add (I @ arrival) is exact from HiFi2 up; a lower request is raised to HiFi2
    if math_fidelity == ttnn.MathFidelity.LoFi:
        math_fidelity = ttnn.MathFidelity.HiFi2
    shape = list(a.shape)
    shape[-2] //= cluster["G"]
    shape[-1] = cluster["N"]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, memory_config)
    scratch = _scratch(mesh_device, p)
    landing = _landing(mesh_device, p)
    sems = _global_semaphores(mesh_device, p)
    placement = place_ports(mesh_device, cluster, p)
    mesh_desc = ttnn.MeshProgramDescriptor()
    for grp in cluster["groups"]:
        for pos, coord in enumerate(grp):
            program = _chip_program(mesh_device, coord, pos, grp, cluster, p, (a, w, scratch, landing, out), placement,
                                    sems,
                                    math_fidelity)
            mc = ttnn.MeshCoordinate(*coord)
            mesh_desc[ttnn.MeshCoordinateRange(mc, mc)] = program
    return ttnn.generic_op([a, w, scratch, landing, out], mesh_desc)
