# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — host side: cluster checks, the work plan, and one MeshProgramDescriptor (op_design.md).

Per chip s of a G-chip ring along `cluster_axis`, two direction groups of matmul cores (E: sigma=+1, sends toward
s+1; W: sigma=-1, toward s-1) each own one half of the output columns. On ring step t a group computes its half of
the owner block o = (s - sigma (1 + t)) mod G (farthest destination first); for t > 0 it adds the partial the upstream
chip (s - sigma) computed for the same tiles one step earlier; for t < G-1 it sends the sum to chip s + sigma; at
t = G-1 the block is this chip's own (o = s) and is written to the output.

Core layout (logical): row 0 is the transport strip (one port core per direction and link, placed per chip at the
fewest NoC1 hops to its link's physical Ethernet core); direction group d occupies x in [d gr, (d+1) gr) (row part
i = block tile rows), y in [1, 1 + gc) (column part j = nb tile columns of the half). A rows are multicast down each
column-part line (channel "a", reader), W strips along each row-part line (channel "w", writer); W stays resident for
the call.

NoCs per direction group: the E group's writer (W feed, pushes, output) runs on NoC0 and its reader (A feed) on NoC1;
the W group's are mirrored (writer NoC1, reader NoC0), with one reader / writer kernel and one "a" / "w" channel pair
per group. The two W lines that share a core row then multicast on different NoCs: a line's sender sits mid-line, so
its multicast wraps the whole row ring, and on one NoC the two lines' multicasts (and the rows' DRAM responses)
serialize; measured, that stalled single W rounds for several us and set the slowest core's step-0 end
(perf_experiments/startup_w_overlap).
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
CB_STAGE = 4  # port cores only: readiness counters + one slot per (piece, served core)
# Port stage layout: tile 0 holds the served cores' readiness counters (FLAG_STRIDE bytes apart) and, at
# STAGE_PUBLISH_OFFSET, the stage address the port publishes; then slot (q, k) of P tiles at
# STAGE_FLAG_BYTES + (q ncores_port + k) P 2048 B (a piece's slots contiguous, adjacent cores' slots adjacent, so cpk
# adjacent cores' pieces are one contiguous packet source). Each matmul core pushes its piece q into slot (q, k) and
# bumps counter k: counter k > q <=> core k's piece q is in the stage (a core pushes its pieces in order).
STAGE_FLAG_BYTES = 2048
FLAG_STRIDE = 16
STAGE_PUBLISH_OFFSET = 1024
# Program-local semaphore on the matmul cores: the port writes its stage address into it at kernel start (0 at every
# launch: no push before it is set). W_DONE_SEM follows; the multicast channels take the ids after both.
PORT_READY_SEM = 0
# Program-local semaphore on the matmul cores: the W rounds resident on the core (the writer counts them, 0 at every
# launch); an A sender's reader holds its step-1 DRAM reads until the whole strip is resident.
W_DONE_SEM = 1

DEST_TILES_FP32_HALF_SYNC = 4

# Block / depth knobs (op_design.md "Blocking Model"). One source of truth each.
A_DEPTH = 2  # A row blocks in flight (cb_act)
W_ROUNDS = 8  # W multicast rounds per row-part line (the sender keeps 3 rounds of DRAM reads in flight, one transaction
# id per round, and multicasts each round as its reads land; step 0's matmul consumes each round as it lands). 8 rounds
# (7 K rows on kimi) beat 4 on the slowest chip, 14 and 28 lost to the per-round handshake the stream had then
# (perf_experiments/startup_w_feed, step0_kblocked); the stream is handshake-free since startup_w_overlap.
PKT_HDRS_MAX = 10  # data packet headers in a port's ring (flush when it wraps); + 1 signal header <= 12 per RISC
CHUNKS = 1  # C: chunks per core per step
L1_BUDGET_BYTES = 1024 * 1024  # per-core CB + scratch budget (leaves room for the L1 output pages and semaphores)

E, W = 0, 1
SIGMA = {E: 1, W: -1}

_SEM_CACHE = {}
_MASK_CACHE = {}
_SCRATCH_CACHE = {}
_ETH_CHANNEL_CACHE = {}
_ARCH_ETH = {}
_HARVEST_CACHE = {}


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
    C = _largest_divisor_at_most(nb, CHUNKS)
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
    if ncores_port * FLAG_STRIDE > STAGE_PUBLISH_OFFSET:
        raise ValueError(f"matmul_reduce_scatter: {ncores_port} readiness counters do not fit the stage flag tile")
    # cpk: served cores' pieces per fabric packet (a scatter write of up to 4 chunks), the packet within the
    # discovered max payload and a whole number of packets per piece; 1 = one plain write per core.
    cpk = max([c for c in range(2, 5) if c * P * 2048 <= max_payload and ncores_port % c == 0] or [1])
    npkts = ncores_port // cpk
    if npkts > 32:
        raise ValueError(f"matmul_reduce_scatter: {npkts} packets per piece per port exceed the 32-bit readiness mask")
    # Arrival signals (kernels/matmul_reduce_scatter_writer.cpp port role): one flushed increment per sig_group packets
    # of a 16-packet mask word, fused into the data packet when it has a free scatter chunk (cpk <= 2): two per word,
    # so the downstream cores of the first half of a piece start before its second half has landed. Without a free
    # chunk (cpk 3, 4) an increment is a packet of its own: one per word (the per-piece signal), measured cheaper
    # (perf_experiments/hop_pipeline_signals: two header-only increments per piece +3.3 us at C = 3, P = 1).
    sig_group = max(1, -(-min(npkts, 16) // 2)) if cpk <= 2 else 16
    n_hdrs = min(ncores_port // cpk, PKT_HDRS_MAX)
    landing_tiles = (G - 1) * C * P
    w_rows = -(-Kt // min(Kt, W_ROUNDS))  # K rows per W round
    # L1 ledger (op_design.md): matmul core = cb_act + cb_wgt + cb_ident + landing/outbox shard + cb_final; port core =
    # cb_stage (every piece of the call: slots are written once, no credits). bf8b W page 1088 B, bf16 pages 2048 B.
    matmul_l1 = (A_DEPTH * mb * Kt * 2048 + Kt * nb * 1088 + 2048 + 2 * landing_tiles * 2048 + C * P * 2048)
    stage_bytes = STAGE_FLAG_BYTES + (G - 1) * C * ncores_port * P * 2048
    port_l1 = stage_bytes
    if max(matmul_l1, port_l1) > L1_BUDGET_BYTES:
        raise ValueError(f"matmul_reduce_scatter: {max(matmul_l1, port_l1)} B of L1 per core needed, budget "
                         f"{L1_BUDGET_BYTES} B (shape too large for the resident-W plan)")
    return {
        "G": G, "L": L, "Mt": Mt, "Kt": Kt, "Nt": Nt, "Mb": Mb, "Nh": Nh, "gr": gr, "gc": gc, "mb": mb, "nb": nb,
        "C": C, "nc": nc, "sbw": sbw, "P": P, "ncores_port": ncores_port, "cpk": cpk, "n_hdrs": n_hdrs,
        "sig_group": sig_group, "wpp": -(-npkts // 16),
        "landing_tiles": landing_tiles, "w_rows": w_rows, "grid": (gx, gy), "stage_bytes": stage_bytes,
    }


def matmul_cores(p):
    """[(d, i, j, k, logical CoreCoord)], k = i gc + j the core's index in its direction group."""
    out = []
    for d in (E, W):
        for i in range(p["gr"]):
            for j in range(p["gc"]):
                out.append((d, i, j, i * p["gc"] + j, ttnn.CoreCoord(d * p["gr"] + i, 1 + j)))
    return out


def signal_cores(p):
    """{(d, l): logical CoreCoord}: one idle core per (direction, link), the same on every chip (outside the matmul
    rectangle and the transport strip row 0, whose port columns differ per chip), nearest its direction group."""
    gx, gy = p["grid"]
    gr, gc, L = p["gr"], p["gc"], p["L"]
    free = [(x, y) for y in range(1, gy) for x in range(gx) if not (x < 2 * gr and 1 <= y <= gc)]
    if len(free) < 2 * L:
        raise ValueError(f"matmul_reduce_scatter: {len(free)} idle cores outside row 0 and the matmul rectangle, "
                         f"{2 * L} signal cores needed")
    out = {}
    for d in (E, W):
        for l in range(L):
            cx, cy = d * gr + (gr - 1) / 2, 1 + (gc - 1) / 2
            best = min(free, key=lambda c: (abs(c[0] - cx) + abs(c[1] - cy), c))
            free.remove(best)
            out[(d, l)] = ttnn.CoreCoord(*best)
    return out


def _matmul_rect(p):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(2 * p["gr"] - 1, p["gc"]))])


# ----------------------------------------------------------------------------------------------------------------------
# Port placement: one core per (direction, link) in the transport strip, at the fewest NoC1 hops to its router
# ----------------------------------------------------------------------------------------------------------------------


def _bh_soc():
    """blackhole_140_arch.yaml: the Ethernet cores (physical (x, y), arch order), the Tensix columns, the NoC grid."""
    if not _ARCH_ETH:
        import yaml

        root = os.environ.get("TT_METAL_HOME", os.getcwd())
        soc = yaml.safe_load(open(os.path.join(root, "tt_metal", "soc_descriptors", "blackhole_140_arch.yaml")))
        _ARCH_ETH["eth"] = [tuple(int(v) for v in e.split("-")) for e in soc["eth"]]
        _ARCH_ETH["cols"] = sorted({int(w.split("-")[0]) for w in soc["functional_workers"]})
        _ARCH_ETH["grid"] = (int(soc["grid"]["x_size"]), int(soc["grid"]["y_size"]))
    return _ARCH_ETH


def _chip_harvest(mesh_device, coord):
    """(physical (x, y) of the chip's NON-harvested Ethernet cores in channel order, {translated Tensix x: physical
    x}) from the cluster descriptor (eth_harvesting_mask, harvest_mask, noc_translation); None when it does not
    describe the chip."""
    key = id(mesh_device)
    if key not in _HARVEST_CACHE:
        import yaml

        soc = _bh_soc()
        desc = yaml.safe_load(open(ttnn.cluster.serialize_cluster_descriptor()))
        maps = {}
        for chip, uid in desc.get("chip_unique_ids", {}).items():
            h = desc.get("harvesting", {}).get(chip, {})
            emask, tmask = int(h.get("eth_harvesting_mask", 0)), int(h.get("harvest_mask", 0))
            live = [x for i, x in enumerate(soc["cols"]) if not (tmask >> i) & 1]
            t2p = {soc["cols"][k]: px for k, px in enumerate(live)} if h.get("noc_translation", False) else {}
            maps[int(uid)] = ([e for i, e in enumerate(soc["eth"]) if not (emask >> i) & 1], t2p)
        _HARVEST_CACHE[key] = (mesh_device, maps)
    node = _fabric_node(mesh_device, coord)
    uid = int(ttnn.cluster.get_chip_unique_id_from_fabric_node_id(mesh_device, int(node.mesh_id), int(node.chip_id)))
    return _HARVEST_CACHE[key][1].get(uid)


def _eth_channel(mesh_device, coord, peer, link):
    key = (id(mesh_device), coord, peer, link)
    if key not in _ETH_CHANNEL_CACHE:
        rt = ttnn.setup_fabric_connection(mesh_device, _fabric_node(mesh_device, coord), _fabric_node(mesh_device, peer),
                                          link, ttnn.ProgramDescriptor(), ttnn.CoreCoord(0, 0))
        _ETH_CHANNEL_CACHE[key] = int(rt[0])
    return _ETH_CHANNEL_CACHE[key]


def _noc1_hops(mesh_device, chip, x, eth_xy):
    """NoC1 hops (the port's NoC: -Y, then -X, wrapping around the NoC grid) from row-0 core x to an Ethernet core."""
    gxn, gyn = _bh_soc()["grid"]
    v = mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, 0))
    px = chip[1].get(int(v.x), int(v.x))
    return (int(v.y) - eth_xy[1]) % gyn + (px - eth_xy[0]) % gxn


def place_ports(mesh_device, cluster, p):
    """{coord: {(d, l): logical CoreCoord}}: per chip, each port in row 0 at the free column with the fewest NoC1 hops
    to its link's PHYSICAL Ethernet core (ties: the lower column). The connection's channel indexes the chip's
    NON-harvested Ethernet cores (the router's translated coordinate is (20 + channel, 25)), and worker x is
    translated (compacted around harvested Tensix columns), so both are mapped to physical through the cluster
    descriptor. Indexing the full arch `eth` list with the channel and comparing translated x put ports 1-17 NoC1 hops
    from their routers on the Galaxy row b08u02-row5 (2 Ethernet cores harvested per chip): a stream there runs at
    18.5 GB/s at 16-17 hops vs 21.9 at 1 (perf_experiments/transport_link_rate)."""
    gx = p["grid"][0]
    G = cluster["G"]
    bh = "BLACKHOLE" in str(mesh_device.arch())
    ports = {}
    for grp in cluster["groups"]:
        for pos, coord in enumerate(grp):
            chip = _chip_harvest(mesh_device, coord) if bh else None
            taken, mine = set(), {}
            for d in (E, W):
                peer = grp[(pos + SIGMA[d]) % G]
                for l in range(cluster["L"]):
                    order = list(range(gx))
                    if chip is not None:
                        ch = _eth_channel(mesh_device, coord, peer, cluster["links"][(coord, d)][l])
                        if ch < len(chip[0]):
                            eth = chip[0][ch]
                            order = sorted(range(gx), key=lambda x: (_noc1_hops(mesh_device, chip, x, eth), x))
                    x = next(x for x in order if x not in taken)
                    taken.add(x)
                    mine[(d, l)] = ttnn.CoreCoord(x, 0)
            ports[coord] = mine
    return ports


# ----------------------------------------------------------------------------------------------------------------------
# Persistent device state (created once per mesh; never per call): global semaphores and the L1 scratch
# ----------------------------------------------------------------------------------------------------------------------


def _global_semaphores(mesh_device, p):
    """(arrival, fence) global semaphores over the whole worker grid (same address on every core and chip), initial
    value 0. Creation writes the initial value with a blocking write, once; every call leaves them at 0."""
    key = (id(mesh_device), p["grid"])
    if key not in _SEM_CACHE:
        gx, gy = p["grid"]
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        sems = tuple(ttnn.create_global_semaphore(mesh_device, cores, 0) for _ in range(2))
        _SEM_CACHE[key] = (mesh_device, sems)
    return _SEM_CACHE[key][1]


def _mask_semaphores(mesh_device, p, n_words):
    """The signal cores' arrival mask words (wpp per piece): global semaphores over the worker grid (same address on
    every core and chip), 0 at creation; every call re-arms them to 0. Grown, never shrunk: a call uses the first
    n_words."""
    key = (id(mesh_device), p["grid"])
    if key not in _MASK_CACHE or len(_MASK_CACHE[key][1]) < n_words:
        gx, gy = p["grid"]
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        old = _MASK_CACHE[key][1] if key in _MASK_CACHE else ()
        sems = old + tuple(ttnn.create_global_semaphore(mesh_device, cores, 0) for _ in range(n_words - len(old)))
        _MASK_CACHE[key] = (mesh_device, sems)
    return [int(ttnn.get_global_semaphore_address(s)) for s in _MASK_CACHE[key][1][:n_words]]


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


_ABLATIONS = ("fabric", "gather", "matmul", "dram", "mcast", "out")


def _zone_defines():
    """Stage zones (kernels/mrs_zones.hpp) are compiled in only for a per-stage breakdown run (MRS_STAGE_ZONES=1).
    MRS_ABLATE (comma list of _ABLATIONS) stubs stage payloads for an ablation run, keeping every handshake: the
    results are wrong by design (perf only). Off unless the environment sets it. fabric = the ports' data packets
    (the per-piece signals stay), gather = the matmul cores' push of their pieces into the port stage (the readiness
    counters stay), matmul = every matmul / arrival add, dram = the A and W DRAM reads, mcast = the A and W multicast
    payloads (one tile kept), out = the final output writes."""
    defines = [("MRS_STAGE_ZONES", "1")] if os.environ.get("MRS_STAGE_ZONES") == "1" else []
    for name in filter(None, os.environ.get("MRS_ABLATE", "").split(",")):
        if name not in _ABLATIONS:
            raise ValueError(f"MRS_ABLATE: unknown stage {name!r} (known: {_ABLATIONS})")
        defines.append((f"MRS_ABL_{name.upper()}", "1"))
        if name == "matmul":
            defines.append(("SKIP_COMPUTE", "1"))
    return defines


def _chip_program(mesh_device, coord, pos, grp, cluster, p, tensors, ports, sems, math_fidelity):
    a, w, scratch, out = tensors
    G, L, gr, gc = p["G"], p["L"], p["gr"], p["gc"]
    Mb, Nh, Kt, Nt = p["Mb"], p["Nh"], p["Kt"], p["Nt"]
    mb, nb, nc, C, P = p["mb"], p["nb"], p["nc"], p["C"], p["P"]
    a_tile, w_tile, o_tile = int(a.buffer_aligned_page_size()), int(w.buffer_aligned_page_size()), 2048
    virt = mesh_device.worker_core_from_logical_core
    arrival_sem, fence_sem = (int(ttnn.get_global_semaphore_address(s)) for s in sems)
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
        _cb(CB_STAGE, p["stage_bytes"] // o_tile, o_tile, ttnn.bfloat16, port_set),
    ]  # assigned whole: program.cbs reads back a copy (appending to it changes nothing)

    # --- matmul cores: reader (A feed), writer (W feed, arrivals, outbox, output), compute. One reader / writer kernel
    #     per direction group: the E group's writer on NoC0 and reader on NoC1, the W group's mirrored (module doc).
    reader_rt = {d: ttnn.RuntimeArgs() for d in (E, W)}
    writer_rt = {d: ttnn.RuntimeArgs() for d in (E, W)}
    piece_bytes = P * o_tile
    served_of = {(d, l): [lc for dd, _, _, k, lc in cores if dd == d and k % L == l] for d in (E, W) for l in range(L)}
    for d, i, j, k, lc in cores:
        sigma = SIGMA[d]
        rows = [((pos - sigma * (1 + t)) % G) * Mb + i * mb for t in range(G)]
        reader_rt[d][lc.x][lc.y] = [int(a.buffer_address())] + rows
        port = virt(my_ports[(d, k % L)])
        idx = served_of[(d, k % L)].index(lc)  # this core's position in its port's served list
        writer_rt[d][lc.x][lc.y] = [
            int(w.buffer_address()), d * Nh + j * nb, int(out.buffer_address()), i * mb, d * Nh + j * nb,
            int(port.x), int(port.y), arrival_sem,
            idx * FLAG_STRIDE,  # my readiness counter: offset in the port's stage
            STAGE_FLAG_BYTES + idx * piece_bytes,  # my slot of piece 0: offset in the port's stage
            p["ncores_port"] * piece_bytes,  # slot stride per piece
        ]
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    w_rounds = -(-Kt // p["w_rows"])

    # Multicast channels per group: A down each column-part line (groups of gc, column-major), W along each row-part
    # line (groups of gr, row-major; handshake-free: cb_wgt is written once per call). Diagonal senders spread the
    # DRAM reads over rows / columns.
    noc_of = {E: (ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default),  # (writer, reader)
              W: (ttnn.NOC.RISCV_1_default, ttnn.NOC.RISCV_0_default)}
    readers, writers, chans = [], [], []
    for d in (E, W):
        g_rect = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(d * gr, 1), ttnn.CoreCoord(d * gr + gr - 1, gc))])
        w_noc, a_noc = noc_of[d]
        a_senders = [ttnn.CoreCoord(x, 1 + ((x % gr) + 3 * (x // gr)) % gc) for x in range(d * gr, (d + 1) * gr)]
        w_senders = [ttnn.CoreCoord(d * gr + (j % gr), 1 + j) for j in range(gc)]
        chans.append((
            ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=a_noc), g_rect, gc,
                       ttnn.McastExplicitFixedSenderConfig(a_senders), ttnn.McastCoreOrder.ColumnMajor),
            ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=w_noc, handshake=False), g_rect, gr,
                       ttnn.McastExplicitFixedSenderConfig(w_senders), ttnn.McastCoreOrder.RowMajor),
        ))
        readers.append(ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp"),
            core_ranges=g_rect,
            compile_time_args=[CB_ACT, mb, Kt, G, a_tile, W_DONE_SEM, w_rounds] + a_ct,
            runtime_args=reader_rt[d],
            defines=_zone_defines(),
            config=_dm(ttnn.DataMovementProcessor.RISCV_1, a_noc),
        ))
        writers.append(ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp"),
            core_ranges=g_rect,
            compile_time_args=[CB_WGT, CB_IDENT, CB_ARRIVAL, CB_OUTBOX, CB_FINAL, Kt, nb, Nt, p["w_rows"], G, C, mb,
                               nc, w_tile, o_tile, PORT_READY_SEM, W_DONE_SEM] + w_ct + o_ct,
            runtime_args=writer_rt[d],
            defines=_zone_defines(),
            config=_dm(ttnn.DataMovementProcessor.RISCV_0, w_noc),
        ))
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp"),
        core_ranges=rect,
        compile_time_args=[CB_ACT, CB_WGT, CB_IDENT, CB_ARRIVAL, CB_OUTBOX, CB_FINAL, mb, nc, nb, p["sbw"], Kt, G, C,
                           p["w_rows"]],
        runtime_args=ttnn.RuntimeArgs(),
        defines=_zone_defines(),
        config=ttnn.ComputeConfigDescriptor(math_fidelity=math_fidelity, fp32_dest_acc_en=True,
                                            math_approx_mode=False, dst_full_sync_en=False),
    )
    # Semaphore ids: the port-ready semaphore (matmul cores: the port's stage address), the W-rounds-resident counter,
    # then each group's two multicast channels (distinct ids per group); the fabric connections take the lowest free
    # ids on the port cores afterwards.
    n_pieces = (G - 1) * C
    program.semaphores = [
        ttnn.SemaphoreDescriptor(id=PORT_READY_SEM, core_type=ttnn.CoreType.WORKER, core_ranges=rect, initial_value=0),
        ttnn.SemaphoreDescriptor(id=W_DONE_SEM, core_type=ttnn.CoreType.WORKER, core_ranges=rect, initial_value=0),
    ]
    next_id = W_DONE_SEM + 1
    for (mc_a, mc_w), reader, writer in zip(chans, readers, writers):
        mc_a.attach(program, "a", [reader], next_id)
        mc_w.attach(program, "w", [writer], mc_a.next_semaphore_id())
        next_id = mc_w.next_semaphore_id()

    # --- port cores: the fabric sender only (RISCV_0, NoC1), one per (direction, link); the matmul cores push their
    #     pieces into its stage. The signal cores: one idle core per (direction, link), same place on every chip.
    sigs = signal_cores(p)
    port_sender_rt = ttnn.RuntimeArgs()
    me = _fabric_node(mesh_device, coord)
    port_ct = [CB_STAGE, P, o_tile, p["n_hdrs"], n_pieces, p["ncores_port"], p["cpk"], STAGE_FLAG_BYTES, FLAG_STRIDE,
               PORT_READY_SEM, STAGE_PUBLISH_OFFSET, p["sig_group"]]
    masks = _mask_semaphores(mesh_device, p, n_pieces * p["wpp"])  # mask word (q, w) at index q wpp + w
    xy_of = {}
    for (d, l), pc in my_ports.items():
        xy = []
        for lc in served_of[(d, l)]:
            v = virt(lc)
            xy += [int(v.x), int(v.y)]
        xy_of[(d, l)] = xy
        down = grp[(pos + SIGMA[d]) % G]
        peer_port = virt(ports[down][(1 - d, l)])
        dn = _fabric_node(mesh_device, down)
        sig = virt(sigs[(d, l)])  # the same logical core on the downstream chip
        port_sender_rt[pc.x][pc.y] = [
            scratch_addr, arrival_sem, fence_sem, int(peer_port.x), int(peer_port.y), int(dn.mesh_id), int(dn.chip_id),
            int(sig.x), int(sig.y),
        ] + masks + xy + list(ttnn.setup_fabric_connection(mesh_device, me, dn, cluster["links"][(coord, d)][l], program, pc))
    port_sender = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp"),
        core_ranges=port_set,
        compile_time_args=port_ct,
        runtime_args=port_sender_rt,
        defines=[("MRS_PORT", "1")] + _zone_defines(),
        config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_1_default),
    )
    # signal core (d, l) receives the arrivals of (d, l)'s matmul cores on this chip (the upstream port of the same
    # direction and link sends them as mask-word increments) and fans each landed packet out to its cores
    sig_rt = ttnn.RuntimeArgs()
    for (d, l), sc in sigs.items():
        sig_rt[sc.x][sc.y] = [arrival_sem] + masks + xy_of[(d, l)]
    signal = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "mrs_signal.cpp"),
        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in sigs.values()]),
        compile_time_args=[n_pieces, p["ncores_port"], p["cpk"]],
        runtime_args=sig_rt,
        defines=_zone_defines(),
        config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default),
    )
    program.kernels = readers + writers + [compute, port_sender, signal]  # assigned whole (a read-back copy otherwise)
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
    sems = _global_semaphores(mesh_device, p)
    ports = place_ports(mesh_device, cluster, p)
    mesh_desc = ttnn.MeshProgramDescriptor()
    for grp in cluster["groups"]:
        for pos, coord in enumerate(grp):
            program = _chip_program(mesh_device, coord, pos, grp, cluster, p, (a, w, scratch, out), ports, sems,
                                    math_fidelity)
            mc = ttnn.MeshCoordinate(*coord)
            mesh_desc[ttnn.MeshCoordinateRange(mc, mc)] = program
    return ttnn.generic_op([a, w, scratch, out], mesh_desc)
