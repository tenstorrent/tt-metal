# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter: plan and mesh program descriptor (one ProgramDescriptor per chip, one generic_op).

Layout per chip (op_design.md "Work Distribution"), from the device's worker grid (12 x 10 on this Galaxy):
  matmul roles (h, r, c): half h (0 = East: output columns 0..N/2-1, 1 = West: the rest), block row r, column group c
  (columns h N/2 + c nw .. + nw - 1 of each piece); role (h, r, c) runs on logical core (c, h gr + r), except that the
  half whose ports take column 0 runs its column-0 roles in the spare column gc, same rows.
  port cores (_port_cells): the ports of one half in column 0, the other half's in column gc, the half nearer (NoC1
  hops) the Ethernet cores its ports send through taking column 0; port (h, l) sits in the row of its last feeder.
  Each chip gets its own layout (its Ethernet cores and harvested columns). Port (h, l) is fed by the matmul roles of
  half h with row-major index q = r gc + c in [q0_l, q0_{l+1}) and handles their tiles of every piece of half h.
Ring (G chips along cluster_axis, chip s): step t of half h computes owner block (s - 1 - t) mod G (East) or
  (s + 1 + t) mod G (West); East pieces go to chip s + 1, West to chip s - 1; the last step is the own block.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
READER = str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp")
COMPUTE = str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp")
WRITER = str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp")

TILE = 32
BF16_TILE_BYTES = 2048
FP32_TILE_BYTES = 4096
MATMUL_CORE_LIMIT = 110  # di/dt: matmul work on at most 110 cores
NOC0 = ttnn.NOC.RISCV_0_default  # routes +X, then +Y
NOC1 = ttnn.NOC.RISCV_1_default  # routes -Y, then -X
# Matmul cores: NCRISC carries the W feed on NoC0 (DRAM reads: 9.9 us estimated vs 19.5 on NoC1), then the partial
# pushes (every chunk but step 0's column 0) on NoC0, which nothing else uses once W is resident; BRISC the A feed and
# step 0's column-0 push on NoC1 (packed while NCRISC still feeds W). On NoC1 the pushes shared the port row's links
# with the A multicasts and the fabric landings and landed up to 4 us after they were issued (stack_push).
MM_W_NOC, MM_A_NOC = NOC0, NOC1

# Circular buffers (semantic names; distinct indices)
CB_ACT, CB_WGT, CB_ACC, CB_PART = 0, 1, 2, 3  # matmul cores
CB_START, CB_LOCAL, CB_LAND, CB_SUM = 4, 5, 6, 7  # port cores
CB_A_STAGE, CB_W_STAGE = 9, 10  # matmul cores: feed senders' DRAM read-ahead (scratch, used by the sender only)
# The own block's final add runs on the matmul cores (Perf 1): cb_landed holds the core's nw tiles of the landed
# (G-1)-chip sum, read from its port's L1; its own partial stays fp32 in the matmul's interm cb_acc; cb_out holds the
# summed bf16 tiles the core writes to lo / hi itself.
CB_LANDED, CB_OUT = 11, 13
# Step 0's column-0 partial (pushed by BRISC) packs into its own CB; cb_part holds every later chunk (pushed by NCRISC):
# one consumer per CB.
CB_PART0 = 12

# Program semaphores (declared before the Mcast channels and the fabric connections take theirs)
SEM_MBX_START, SEM_MBX_LOCAL = 0, 1  # matmul cores: the port's cb_start / cb_local base addresses
SEM_LANDED = 2  # matmul cores: the port writes the L1 address of the core's landed own-block tiles (0 = not yet)
SEM_MCAST_FIRST = 8
# The port's per-feeder landing flags (16 B each) live in one page after cb_start's packets: slot f counts feeder f's
# BRISC push (step 0's column 0), slot NC_FLAG_SLOT + f its NCRISC pushes (one increment per chunk, in order).
FLAG_BYTES = 16
NC_FLAG_SLOT = 64

# Knobs (op_design.md "Parameters"): K tiles per block, tiles per fabric packet, packets per arrival increment,
# send-buffer depth in packets.
KB_MAX = int(os.environ.get("MRS_KB_MAX", 14))
PKT_TILES = int(os.environ.get("MRS_PKT_TILES", 7))
INC_EVERY = int(os.environ.get("MRS_INC_EVERY", 4))
SEND_DEPTH_PACKETS = int(os.environ.get("MRS_SEND_DEPTH", 4))
# col_chunk: tiles per A multicast (the A feed's block; the matmul's K block stays kb), and the first step whose A reads
# wait until this core's W slice is resident (W_GATE_STEP >= steps: never), so the A prefetch does not slow the W fill.
A_BLOCK = 28
W_GATE_STEP = 2
DEST_TILES_FP32 = 4

_OPP = {0: 1, 1: 0}

# Per-stage profiler zones (kernels/mrs_common.hpp): compiled in only for breakdown runs.
ZONE_DEFINES = [("MRS_ZONES", "1")] if os.environ.get("MRS_PROFILE_ZONES") == "1" else []
# Measurement-only ablations (never set in normal use): MRS_ABLATE is a comma list of payload stubs that keep every
# CB handshake, semaphore and loop count: no_math (matmul LLK skipped, helper SKIP_COMPUTE), no_add (port add math
# skipped), no_eth (fabric packets header-only: only the arrival increments cross), no_out (output writes skipped),
# no_push (partial-push NoC writes skipped), no_feed (A / W DRAM reads skipped, stale data multicast), no_mcast
# (A / W multicasts carry 32 B instead of the block).
_ABLATE = set(filter(None, os.environ.get("MRS_ABLATE", "").split(",")))
MM_ABLATE_DEFINES = [("SKIP_COMPUTE", "1")] if "no_math" in _ABLATE else []
ZONE_DEFINES = ZONE_DEFINES + [(f"MRS_ABL_{n.upper()}", "1") for n in sorted(_ABLATE - {"no_math"})]


@dataclass
class Plan:
    mesh_device: object
    G: int
    M: int
    K: int
    N: int
    Mt: int
    Kt: int
    Nt: int
    mtb: int  # tile rows per owner block
    gr: int  # grid rows per half (= mtb: one block row per core)
    gc: int  # grid columns
    nw: int  # output tile columns per matmul core
    kb: int
    nkb: int
    num_links: int
    pkt: int
    inc_every: int
    split_t: int
    q_bounds: list  # per link: [q0, q1) of the half's row-major feeder index
    T: list  # per link: tiles per piece
    T_max: int
    chips: dict = field(default_factory=dict)  # coord -> dict(p, east, west, links)


def _divisor_at_most(n, cap):
    for d in range(min(n, cap), 0, -1):
        if n % d == 0:
            return d
    return 1


def plan_call(mesh_device, input_tensor, weight, *, cluster_axis, scatter_dim, topology, num_links, memory_config,
              split_width, split_memory_config):
    """Check what the live cluster can satisfy (ValueError otherwise) and lay the op out on it."""
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    if any(d != 1 for d in a_shape[:-2]) or len(w_shape) != 2 and any(d != 1 for d in w_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: leading dims must be 1, got A {a_shape}, W {w_shape}")
    if w_shape[-2] != K:
        raise ValueError(f"matmul_reduce_scatter: K mismatch, A {a_shape} vs W {w_shape}")
    for name, t in (("input_tensor", input_tensor), ("weight", weight)):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {name} must be DRAM interleaved")
    for name, mc in (("memory_config", memory_config), ("split_memory_config", split_memory_config)):
        if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {name} must be an interleaved placement, got {mc}")
    mesh_shape = tuple(mesh_device.shape)
    G = mesh_shape[cluster_axis]
    if M % (TILE * G):
        raise ValueError(f"matmul_reduce_scatter: M={M} does not split into {G} tile-aligned blocks")
    if split_width % TILE or not 0 < split_width < N:
        raise ValueError(f"matmul_reduce_scatter: split_width {split_width} is not a whole-tile width inside {N}")

    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    fabric = ttnn.get_fabric_config(mesh_device)
    wraps = {ttnn.FabricConfig.FABRIC_2D_TORUS_XY, ttnn.FabricConfig.FABRIC_1D_RING}
    wraps.add(ttnn.FabricConfig.FABRIC_2D_TORUS_X if cluster_axis == 1 else ttnn.FabricConfig.FABRIC_2D_TORUS_Y)
    if fabric not in wraps:
        raise ValueError(f"matmul_reduce_scatter: a Ring along cluster_axis={cluster_axis} needs a torus fabric, "
                         f"the mesh was opened with {fabric}")
    chips = {}
    for r in range(mesh_shape[0]):
        for c in range(mesh_shape[1]):
            coord = (r, c)
            p = (r, c)[cluster_axis]
            step = lambda d: ((r, (c + d) % G) if cluster_axis == 1 else ((r + d) % G, c))
            east, west = step(1), step(-1)
            links = {}
            for h, nb in ((0, east), (1, west)):
                usable = list(ttnn.get_forwarding_link_indices(mesh_device, node(coord), node(nb)))
                want = num_links if num_links is not None else len(usable)
                if want < 1 or len(usable) < want:
                    raise ValueError(f"matmul_reduce_scatter: {coord} -> {nb} has {len(usable)} usable link(s), "
                                     f"{want} requested (Ring needs the wrap link; fabric {fabric})")
                links[h] = usable[:want]
            chips[coord] = dict(p=p, nbr={0: east, 1: west}, links=links)
    L = len(next(iter(chips.values()))["links"][0])

    grid = mesh_device.compute_with_storage_grid_size()
    Mt, Kt, Nt = M // TILE, K // TILE, N // TILE
    mtb = Mt // G
    if Nt % 2:
        raise ValueError(f"matmul_reduce_scatter: plan needs an even number of output tile columns, got {Nt}")
    half = Nt // 2
    gr = mtb
    if 2 * gr > grid.y:
        raise ValueError(f"matmul_reduce_scatter: plan supports at most {grid.y // 2} tile rows per block, got {mtb}")
    gc_cap = min(grid.x - 1, MATMUL_CORE_LIMIT // (2 * gr))
    nw = next((w for w in range(1, DEST_TILES_FP32 + 1) if half % w == 0 and half // w <= gc_cap), None)
    if nw is None:
        raise ValueError(f"matmul_reduce_scatter: no column split of {half} tiles over <= {gc_cap} cores")
    gc = half // nw
    if 2 * L > grid.y:
        raise ValueError(f"matmul_reduce_scatter: {2 * L} port cores do not fit the grid's last column")
    kb = _divisor_at_most(Kt, KB_MAX)
    n_half = gr * gc
    q_bounds = []
    q = 0
    for l in range(L):
        n = n_half // L + (l < n_half % L)
        q_bounds.append((q, q + n))
        q += n
    T = [(q1 - q0) * nw for q0, q1 in q_bounds]
    max_payload = ttnn.get_tt_fabric_max_payload_size_bytes()
    pkt = max(1, min(PKT_TILES, max_payload // BF16_TILE_BYTES))
    plan = Plan(mesh_device=mesh_device, G=G, M=M, K=K, N=N, Mt=Mt, Kt=Kt, Nt=Nt, mtb=mtb, gr=gr, gc=gc, nw=nw, kb=kb,
                nkb=Kt // kb, num_links=L, pkt=pkt, inc_every=INC_EVERY, split_t=split_width // TILE,
                q_bounds=q_bounds, T=T, T_max=max(T), chips=chips)
    if max(q1 - q0 for q0, q1 in q_bounds) > NC_FLAG_SLOT or 2 * NC_FLAG_SLOT * FLAG_BYTES > BF16_TILE_BYTES:
        raise ValueError(f"matmul_reduce_scatter: more feeders per port than landing flags in one page")
    # cb_start (whole packets + the flags page), cb_local (G-2 slots), cb_land (G-1 slots), cb_sum
    port_l1 = ((-(-plan.T_max // pkt) * pkt + 1 + (2 * G - 3) * plan.T_max) * BF16_TILE_BYTES
               + SEND_DEPTH_PACKETS * pkt * BF16_TILE_BYTES)
    l1_free = ttnn._ttnn.device.GetAllocatorBaseAddress(mesh_device, ttnn.BufferType.L1)
    if port_l1 > 1_572_864 - l1_free - 64 * 1024:
        raise ValueError(f"matmul_reduce_scatter: port buffers ({port_l1} B) do not fit L1")
    return plan


_SEM_CACHE = {}


def _global_semaphores(mesh_device, cores):
    """(arrival counter, ready counter), created once per mesh and port-core set, initial value 0.

    Creation is a blocking write to every chip (GlobalSemaphore::reset_semaphore_value), so every chip holds 0
    before any chip's first increment can arrive; the op itself never synchronizes the host. Every call leaves both
    counters at 0 (the kernels decrement exactly what they consumed), so cached programs and trace replays reuse
    them. The handles live in this cache for the life of the mesh."""
    key = (id(mesh_device), tuple(sorted(cores)))
    if key not in _SEM_CACHE:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in sorted(cores)])
        _SEM_CACHE[key] = (mesh_device, tuple(ttnn.create_global_semaphore(mesh_device, crs, 0) for _ in range(2)))
    return _SEM_CACHE[key][1]


def _acc_pages(nw, nkb):
    # step 0 spills (nw - 1) tiles per K block, nkb - 1 times: ending exactly on the CB end leaves the write pointer at
    # the base, so the own block's 1 + (nw - 1) tiles never straddle it either.
    pages = (nw - 1) * (nkb - 1)
    if pages < nw:
        raise ValueError("matmul_reduce_scatter: cb_acc would not hold the own block's tiles")
    return pages


def _a_block(plan):
    return A_BLOCK if plan.Kt % A_BLOCK == 0 else plan.kb


def _cset(cores):
    """The cells as few rectangles as a row-run merge gives (x runs per row, stacked across consecutive rows with the
    same span). A set of single-core ranges makes the dispatcher write every kernel binary, CB config and semaphore
    core by core: with the port layout's 2-rectangle matmul grid that made the op dispatch-bound (16 us gaps)."""
    cells = sorted({(c.x, c.y) for c in cores}, key=lambda xy: (xy[1], xy[0]))
    runs = []  # (y, x0, x1) per row
    for x, y in cells:
        if runs and runs[-1][0] == y and runs[-1][2] == x - 1:
            runs[-1] = (y, runs[-1][1], x)
        else:
            runs.append((y, x, x))
    rects = []  # [x0, x1, y0, y1]
    for y, x0, x1 in runs:
        prev = next((r for r in rects if r[0] == x0 and r[1] == x1 and r[3] == y - 1), None)
        if prev is not None:
            prev[3] = y
        else:
            rects.append([x0, x1, y, y])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)) for x0, x1, y0, y1 in rects])


def _cb(index, pages, page_bytes, dtype, cores):
    return ttnn.CBDescriptor(
        total_size=pages * page_bytes,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)],
    )


def _dm(risc, noc):
    return ttnn.DataMovementConfigDescriptor(processor=getattr(ttnn.DataMovementProcessor, risc), noc=noc)


# ---- port placement: two port columns (transport_hop) --------------------------------------------------------------
# The 4 port cores split 2 + 2 over the two grid columns outside the 11 matmul columns' default span: column 0 and
# the spare column gc, each port in the one of the two whose worker sits fewer NoC1 hops (-Y, then -X) from the
# Ethernet core it sends through. The ports of one column are fed by one half (E or W), and each port sits in its
# first feeder's row, so every partial push goes -Y (up) or along the row, never around the torus. The half whose
# ports take column 0 moves its column-0 matmul roles (one W group) to the spare column, same rows. Every A group stays
# one row of 11 adjacent cells and every W group one 5-cell column run: one rectangle each, so the multicasts cost
# what they cost on the rectangular grid (an irregular group pays one more send of every block per extra rectangle:
# measured +4 us). Each column's link into the Ethernet row carries 2 send streams instead of 4.
_ETH_TRANSLATED_X0 = 20  # Blackhole: translated x of Ethernet core 0
_LAYOUT_CACHE = {}
_SOC_CACHE = {}


def _soc(mesh_device):
    """(NoC grid x size, {asic unique id: (Ethernet core physical (x, y) list, translated tensix x -> physical x)}).

    From the cluster descriptor (per-chip Ethernet and Tensix harvesting) and the arch SoC descriptor. Blackhole with
    NoC translation: Ethernet core i (the i-th non-harvested one) has translated coordinate (20 + i, 25); Tensix
    columns are compacted, so a live column right of a harvested one has translated x != physical x. Same mapping as
    the fabric_all_gather example's probe helpers, kept here so the op does not depend on an example module."""
    if id(mesh_device) in _SOC_CACHE:
        return _SOC_CACHE[id(mesh_device)][1]
    import yaml

    root = os.environ.get("TT_METAL_HOME", os.getcwd())
    arch_yaml = {"BLACKHOLE": "blackhole_140_arch.yaml", "WORMHOLE_B0": "wormhole_b0_80_arch.yaml"}[
        str(mesh_device.arch()).split(".")[-1]
    ]
    soc = yaml.safe_load(open(os.path.join(root, "tt_metal", "soc_descriptors", arch_yaml)))
    arch_eth = [tuple(int(v) for v in e.split("-")) for e in soc["eth"]]
    tensix_cols = sorted({int(w.split("-")[0]) for w in soc["functional_workers"]})
    desc = yaml.safe_load(open(ttnn.cluster.serialize_cluster_descriptor()))
    chips = {}
    for chip, uid in desc.get("chip_unique_ids", {}).items():
        h = desc.get("harvesting", {}).get(chip, {})
        eth_mask = int(h.get("eth_harvesting_mask", 0))
        translated = bool(h.get("noc_translation", False))
        tmask = int(h.get("harvest_mask", 0))
        live = [x for i, x in enumerate(tensix_cols) if not (tmask >> i) & 1]
        t2p = {tensix_cols[k]: px for k, px in enumerate(live)} if translated else {}
        eth = [e for i, e in enumerate(arch_eth) if not (eth_mask >> i) & 1]
        chips[int(uid)] = (eth if translated else None, t2p)
    out = (int(soc["grid"]["x_size"]), chips)
    _SOC_CACHE[id(mesh_device)] = (mesh_device, out)
    return out


def _chip_soc(mesh_device, coord):
    node = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    uid = int(ttnn.cluster.get_chip_unique_id_from_fabric_node_id(mesh_device, int(node.mesh_id), int(node.chip_id)))
    return _soc(mesh_device)[1].get(uid, (None, {}))


def _eth_phys_x(mesh_device, coord, chan):
    """Physical NoC x of Ethernet channel `chan` (word 0 of ttnn.setup_fabric_connection's args) on chip `coord`."""
    eth, _ = _chip_soc(mesh_device, coord)
    return eth[chan][0] if eth is not None else _ETH_TRANSLATED_X0 + chan


def _port_cells(plan):
    """{coord: {(h, l): logical CoreCoord}} for every chip (cached per mesh)."""
    mesh_device = plan.mesh_device
    key = (id(mesh_device), plan.num_links, ttnn.get_fabric_config(mesh_device))
    if key in _LAYOUT_CACHE:
        return _LAYOUT_CACHE[key][1]
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    gx = _soc(mesh_device)[0]
    gc, gr, L = plan.gc, plan.gr, plan.num_links
    out = {}
    for coord, ch in plan.chips.items():
        t2p = _chip_soc(mesh_device, coord)[1]
        phys_x = lambda lx: (lambda v: t2p.get(v, v))(mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(lx, 0)).x)
        cols = (0, gc)
        dist = {}
        for h in range(2):
            for l in range(L):
                scratch = ttnn.ProgramDescriptor()
                chan = int(ttnn.setup_fabric_connection(mesh_device, node(coord), node(ch["nbr"][h]), ch["links"][h][l],
                                                        scratch, ttnn.CoreCoord(0, 0))[0])
                ex = _eth_phys_x(mesh_device, coord, chan)
                dist[(h, l)] = {c: (phys_x(c) - ex) % gx for c in cols}
        # the half whose ports are nearer column 0 takes column 0 (sum of the NoC1 X hops into the Ethernet row)
        cost = {h: sum(dist[(h, l)][0] - dist[(h, l)][gc] for l in range(L)) for h in range(2)}
        a = min(range(2), key=lambda h: (cost[h], h))
        # each port in its LAST feeder's row: the NoC0 pushes (+X, then +Y) reach it going down at most two rows, not
        # around the Y torus through the Ethernet row
        rows = [(plan.q_bounds[l][1] - 1) // gc for l in range(L)]
        if len(set(rows)) < L:
            raise ValueError(f"matmul_reduce_scatter: the {L} ports of a half need distinct last-feeder rows, got {rows}")
        out[coord] = {(h, l): ttnn.CoreCoord(0 if h == a else gc, h * gr + rows[l]) for h in range(2) for l in range(L)}
        if os.environ.get("MRS_PRINT_LAYOUT") == "1":
            v = {k: mesh_device.worker_core_from_logical_core(c) for k, c in out[coord].items()}
            print(f"MRS layout: chip {coord} NoC1 X hops to the TX Ethernet core {dist} -> ports "
                  f"{ {('EW'[h] + str(l)): (c.x, c.y, v[(h, l)].x, v[(h, l)].y) for (h, l), c in out[coord].items()} }")
    _LAYOUT_CACHE[key] = (mesh_device, out)
    return out


def _roles(plan, ports, grid):
    """{cell (x, y): (h, r, c)}: the default cell of role (h, r, c) is (c, h gr + r); a W group (h, c) with a port in
    its column moves whole to the spare column gc, same rows."""
    gc, gr = plan.gc, plan.gr
    pcells = {(c.x, c.y) for c in ports.values()}
    roles = {(x, y): (y // gr, y % gr, x) for y in range(2 * gr) for x in range(gc)}
    moved = sorted({(y // gr, x) for x, y in pcells if x < gc})
    for h, c in moved:
        for r in range(gr):
            dst = (gc, h * gr + r)
            if dst in pcells or dst in roles:
                raise ValueError(f"matmul_reduce_scatter: no spare column cell for W group ({h}, {c})")
            roles.pop((c, h * gr + r), None)
            roles[dst] = (h, r, c)
    return roles


def _ordered(cells, order):
    return sorted(cells, key=(lambda xy: (xy[1], xy[0])) if order == "row" else (lambda xy: (xy[0], xy[1])))


def _mcast(mesh_device, groups, size, order, noc, senders):
    """One ttnn.Mcast for `groups` [(cells, sender)]: ttnn.Mcast orders its receivers row- or column-major and chunks
    them into groups of `size`. The layout keeps every group one rectangle of cells consecutive in that order, so the
    chunks are exactly the groups (asserted). Fixed senders lead their group in that order."""
    ordered = _ordered([xy for g, _ in groups for xy in g], order)
    chunks = [ordered[i:i + size] for i in range(0, len(ordered), size)]
    sender_of = {frozenset(g): sd for g, sd in groups}
    assert len(chunks) == len(groups) and all(frozenset(c) in sender_of for c in chunks), \
        f"matmul_reduce_scatter: the {order}-major chunks of the receivers are not the multicast groups"
    if senders == "explicit":
        cfg = ttnn.McastExplicitFixedSenderConfig([ttnn.CoreCoord(*sender_of[frozenset(c)]) for c in chunks])
    else:
        assert all(c[0] == sender_of[frozenset(c)] for c in chunks), "fixed senders must lead their group"
        cfg = ttnn.McastFixedSenderConfig()
    core_order = ttnn.McastCoreOrder.RowMajor if order == "row" else ttnn.McastCoreOrder.ColumnMajor
    receivers = _cset([ttnn.CoreCoord(x, y) for x, y in ordered])
    return ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=noc), receivers, size, cfg, core_order)


def build_mesh_program(plan, a, w, lo, hi, config):
    mesh_device = plan.mesh_device
    G, L, gr, gc, nw = plan.G, plan.num_links, plan.gr, plan.gc, plan.nw
    grid = mesh_device.compute_with_storage_grid_size()
    virt = lambda x, y: mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    port_core_of = _port_cells(plan)
    union = sorted({(c.x, c.y) for pc in port_core_of.values() for c in pc.values()})
    arrived_sem, ready_sem = _global_semaphores(mesh_device, union)
    arrived_addr = int(ttnn.get_global_semaphore_address(arrived_sem))
    ready_addr = int(ttnn.get_global_semaphore_address(ready_sem))

    a_page = int(a.buffer_aligned_page_size())
    w_page = int(w.buffer_aligned_page_size())
    a_addr, w_addr = int(a.buffer_address()), int(w.buffer_address())
    lo_addr, hi_addr = int(lo.buffer_address()), int(hi.buffer_address())
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    lo_ct = list(ttnn.TensorAccessorArgs(lo).get_compile_time_args())
    hi_ct = list(ttnn.TensorAccessorArgs(hi).get_compile_time_args())
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=config.math_fidelity, fp32_dest_acc_en=True, math_approx_mode=False
    )

    # role (h, r, c): half h, block row r, column group c; row-major index q in its half, its port link and slot
    def role_info(role):
        h, r, c = role
        q = r * gc + c
        l = next(i for i, (q0, q1) in enumerate(plan.q_bounds) if q0 <= q < q1)
        return h, r, q, l, q - plan.q_bounds[l][0]

    mesh_desc = ttnn.MeshProgramDescriptor()
    for coord, ch in plan.chips.items():
        s = ch["p"]
        owners = {0: [(s - 1 - t) % G for t in range(G)], 1: [(s + 1 + t) % G for t in range(G)]}
        port_core = port_core_of[coord]
        port_cores = list(port_core.values())
        roles = _roles(plan, port_core, grid)
        cell_of = {role: xy for xy, role in roles.items()}
        all_mm = sorted(roles, key=lambda xy: (xy[1], xy[0]))
        mm_set = _cset([ttnn.CoreCoord(x, y) for x, y in all_mm])
        port_set = _cset(port_cores)

        # A groups: one per grid row g = h gr + r (all c): 11 adjacent cells of one row; sender on the diagonal
        # (g mod gc, g), or the group's cell in the spare column where the diagonal cell holds a port
        a_groups = []
        for g in range(2 * gr):
            cells = [cell_of[(g // gr, g % gr, c)] for c in range(gc)]
            diag = (g % gc, g)
            sender = diag if diag in cells else next(xy for xy in cells if xy[0] >= gc)
            a_groups.append((cells, sender))
        a_senders = {sd for _, sd in a_groups}
        # W groups: one per (half, column group): its gr block rows, one column run; sender = its first (top) cell
        w_groups = []
        for h in range(2):
            for c in range(gc):
                cells = [cell_of[(h, r, c)] for r in range(gr)]
                w_groups.append((cells, _ordered(cells, "col")[0]))
        w_senders = {sd for _, sd in w_groups}
        mc_w = _mcast(mesh_device, w_groups, gr, "col", MM_W_NOC, "fixed")
        mc_a = _mcast(mesh_device, a_groups, gc, "row", MM_A_NOC, "explicit")

        program = ttnn.ProgramDescriptor()
        flag_off = -(-plan.T_max // plan.pkt) * plan.pkt * BF16_TILE_BYTES  # the flags page, from cb_start's base
        program.cbs = [
            _cb(CB_ACT, 3 * plan.Kt, a_page, a.dtype, mm_set),
            _cb(CB_WGT, plan.Kt * nw, w_page, w.dtype, mm_set),
            _cb(CB_ACC, _acc_pages(nw, plan.nkb), FP32_TILE_BYTES, ttnn.float32, mm_set),
            _cb(CB_PART, 2 * nw, BF16_TILE_BYTES, ttnn.bfloat16, mm_set),
            _cb(CB_PART0, 1, BF16_TILE_BYTES, ttnn.bfloat16, mm_set),
            _cb(CB_A_STAGE, 2 * _a_block(plan), a_page, a.dtype, mm_set),
            _cb(CB_W_STAGE, 2 * plan.Kt, w_page, w.dtype, mm_set),
            _cb(CB_LANDED, nw, BF16_TILE_BYTES, ttnn.bfloat16, mm_set),
            _cb(CB_OUT, nw, BF16_TILE_BYTES, ttnn.bfloat16, mm_set),
            # one extra page after the packets holds the per-feeder landing flags
            _cb(CB_START, -(-plan.T_max // plan.pkt) * plan.pkt + 1, BF16_TILE_BYTES, ttnn.bfloat16, port_set),
            _cb(CB_LOCAL, (G - 2) * plan.T_max, BF16_TILE_BYTES, ttnn.bfloat16, port_set),
            _cb(CB_LAND, (G - 1) * plan.T_max, BF16_TILE_BYTES, ttnn.bfloat16, port_set),
            _cb(CB_SUM, SEND_DEPTH_PACKETS * plan.pkt, BF16_TILE_BYTES, ttnn.bfloat16, port_set),
        ]
        program.semaphores = [
            ttnn.SemaphoreDescriptor(id=sid, core_type=ttnn.CoreType.WORKER, core_ranges=mm_set, initial_value=0)
            for sid in (SEM_MBX_START, SEM_MBX_LOCAL, SEM_LANDED)
        ]

        # ---- matmul cores: W feed + pushes (reader, NoC0), A feed + step-0 column-0 push (writer, NoC1), matmul
        def reader_desc(members, sends):
            rt = ttnn.RuntimeArgs()
            for x, y in members:
                h, r, q, l, f = role_info(roles[(x, y)])
                c = roles[(x, y)][2]
                pc = virt(port_core[(h, l)].x, port_core[(h, l)].y)
                rt[x][y] = [w_addr, h * (plan.Nt // 2) + c * nw, pc.x, pc.y, f, plan.T[l], flag_off]
            return ttnn.KernelDescriptor(
                kernel_source=READER, source_type=src, core_ranges=_cset([ttnn.CoreCoord(x, y) for x, y in members]),
                compile_time_args=[CB_WGT, plan.kb, plan.nkb, nw, sends, w_page, plan.Nt, CB_W_STAGE, CB_LANDED,
                                   SEM_LANDED, BF16_TILE_BYTES, SEM_MBX_START, SEM_MBX_LOCAL, G, CB_PART,
                                   NC_FLAG_SLOT] + w_ct,
                defines=ZONE_DEFINES, runtime_args=rt, config=_dm("RISCV_1", MM_W_NOC))

        def writer_desc(members, sends):
            rt = ttnn.RuntimeArgs()
            for x, y in members:
                h, r, q, l, f = role_info(roles[(x, y)])
                c = roles[(x, y)][2]
                pc = virt(port_core[(h, l)].x, port_core[(h, l)].y)
                rt[x][y] = [a_addr, r, plan.mtb, pc.x, pc.y, f, lo_addr, hi_addr, h * (plan.Nt // 2) + c * nw,
                            flag_off] + owners[h]
            return ttnn.KernelDescriptor(
                kernel_source=WRITER, source_type=src, core_ranges=_cset([ttnn.CoreCoord(x, y) for x, y in members]),
                compile_time_args=[CB_ACT, _a_block(plan), plan.Kt // _a_block(plan), G, sends, a_page, plan.Kt,
                                   CB_A_STAGE, CB_PART0, nw, BF16_TILE_BYTES, SEM_MBX_START, CB_OUT, plan.split_t,
                                   plan.Nt - plan.split_t] + a_ct + lo_ct + hi_ct
                                  + [CB_WGT, plan.Kt * nw, W_GATE_STEP],
                defines=ZONE_DEFINES, runtime_args=rt, config=_dm("RISCV_0", MM_A_NOC))

        kernels_w = [reader_desc([xy for xy in all_mm if (xy in w_senders) == bool(sends)], sends) for sends in (1, 0)]
        kernels_a = [writer_desc([xy for xy in all_mm if (xy in a_senders) == bool(sends)], sends) for sends in (1, 0)]
        mc_w.attach(program, "w", kernels_w, SEM_MCAST_FIRST)
        mc_a.attach(program, "a", kernels_a, mc_w.next_semaphore_id())
        mm_compute = ttnn.KernelDescriptor(
            kernel_source=COMPUTE, source_type=src, core_ranges=mm_set,
            compile_time_args=[CB_ACT, CB_WGT, CB_ACC, CB_PART, plan.kb, plan.nkb, nw, G, CB_LANDED, CB_OUT, CB_PART0],
            defines=ZONE_DEFINES + MM_ABLATE_DEFINES,
            runtime_args=ttnn.RuntimeArgs(), config=compute_cfg)

        # ---- port cores: bookkeeping reader, add compute, fabric sender
        port_define = [("MRS_PORT", "1")] + ZONE_DEFINES
        p_reader_rt, p_compute_rt, p_writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (h, l), core in port_core.items():
            q0, q1 = plan.q_bounds[l]
            feeders = []
            for q in range(q0, q1):
                r, c = divmod(q, gc)
                x, y = cell_of[(h, r, c)]
                v = virt(x, y)
                feeders += [v.x, v.y]
            Tp = -(-plan.T[l] // plan.pkt) * plan.pkt  # whole packets
            p_reader_rt[core.x][core.y] = [plan.T[l], Tp, q1 - q0, arrived_addr, flag_off] + feeders
            p_compute_rt[core.x][core.y] = [plan.T[l], Tp - plan.T[l]]
            nb = ch["nbr"][h]
            pc_nb = port_core_of[nb][(h, l)]
            peer = virt(pc_nb.x, pc_nb.y)  # the downstream chip's port (h, l)
            opp = port_core_of[nb][(_OPP[h], l)]
            ready_v = virt(opp.x, opp.y)  # the neighbour's opposite port (h', l): it writes into this chip
            nb_node = node(nb)
            args = [plan.T[l], arrived_addr, ready_addr, peer.x, peer.y, ready_v.x, ready_v.y, int(nb_node.mesh_id),
                    int(nb_node.chip_id)]
            args += list(ttnn.setup_fabric_connection(mesh_device, node(coord), nb_node, ch["links"][h][l], program,
                                                      core))
            p_writer_rt[core.x][core.y] = args
        p_reader = ttnn.KernelDescriptor(
            kernel_source=READER, source_type=src, core_ranges=port_set,
            compile_time_args=[CB_START, CB_LOCAL, CB_LAND, G, plan.pkt, plan.inc_every, SEM_MBX_START,
                               SEM_MBX_LOCAL, SEM_LANDED, nw, BF16_TILE_BYTES, NC_FLAG_SLOT],
            defines=port_define, runtime_args=p_reader_rt, config=_dm("RISCV_1", NOC0))
        p_compute = ttnn.KernelDescriptor(
            kernel_source=COMPUTE, source_type=src, core_ranges=port_set,
            compile_time_args=[CB_LAND, CB_LOCAL, CB_SUM, G], defines=port_define,
            runtime_args=p_compute_rt, config=compute_cfg)
        p_writer = ttnn.KernelDescriptor(
            kernel_source=WRITER, source_type=src, core_ranges=port_set,
            compile_time_args=[CB_START, CB_LAND, CB_SUM, G, plan.pkt, plan.inc_every, BF16_TILE_BYTES],
            defines=port_define, runtime_args=p_writer_rt, config=_dm("RISCV_0", NOC1))

        program.kernels = kernels_w + kernels_a + [mm_compute, p_reader, p_compute, p_writer]
        r, c = coord
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc
