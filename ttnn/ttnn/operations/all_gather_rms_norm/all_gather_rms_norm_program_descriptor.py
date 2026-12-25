# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""all_gather_rms_norm — MeshProgramDescriptor: one program per chip, launched by one ttnn.generic_op.

Per chip (op_design.md):
  workers  (grid minus every chip's port cores minus the hub): reader / compute / writer. Each owns a block
           (rows x columns) of the chip's slice: partial sum of squares -> hub; after the stats exchange, normalizes
           its block (x * 1/RMS * gamma) and writes it into the chip's own slice of the gathered output.
  hub      one fixed core: counts the workers' partials, releases the stats ports, counts the forwarded remote
           stats, multicasts the stats scratch + a ready flag to the grid, counts the workers' done, releases the
           port readers.
  ports    one per (direction, link), next to its Ethernet core: the fabric_all_gather example's relay transport
           (adapted: W-gather chunk walk, own slice read from the output), plus the stats relay on link 0.

Transport and placement helpers are adapted from ttnn/ttnn/operations/examples/fabric_all_gather (copied, not
imported): the port placement reads each connection's Ethernet channel from its host-side connection args (no
probe program, so a call dispatches exactly one program).
"""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

NOC0 = ttnn.NOC.RISCV_0_default  # routes +X, then +Y
NOC1 = ttnn.NOC.RISCV_1_default  # routes -Y, then -X

# ---- worker CB slots (semantic names; any distinct index works) ----
CB_X_TILES = 0
CB_SCALER = 1
CB_EPS = 2
CB_GAMMA = 3
CB_X_SQUARED = 4
CB_PARTIAL = 5
CB_STATS = 6
CB_MEAN_SQ = 7
CB_RINV = 8
CB_RINV_BCAST = 9
CB_NORMED = 10
CB_OUT_TILES = 11
CB_GAMMA_STAGE = 12  # W_local % 32 != 0: two gamma pages a slice tile's gamma window straddles
CB_RETILE = 13  # W_local % 32 != 0: writer scratch (one staging tile, one dense output tile)
# ---- port CB ----
CB_CHUNKS = 0

# ---- program-local semaphores (declared on the whole grid, so the fabric setup's ids never collide) ----
SEM_LOCAL_STATS = 0  # hub: workers whose partials are in S[p]
SEM_REMOTE_STATS = 1  # hub: remote stats blocks forwarded by the ports
SEM_DONE = 2  # hub: workers that wrote their normalized tiles
SEM_STATS_READY = 3  # every core: the hub multicast the full stats scratch
SEM_OWN_STATS = 4  # ports: S[p] complete on the hub
SEM_OWN_READY = 5  # ports: own slice written to the output
SEM_GATHERED = 6  # hub: ports whose arrivals have all landed (re-tile pass)
SEM_GATHER_READY = 7  # every core: the re-tile pass may start
NUM_SEMS = 8

# ---- knobs (single source of truth) ----
COMPUTE_BLOCK = 4  # tiles per compute block: the fp32-DEST half-sync limit
READ_BLOCK = 8  # x tiles per read barrier (estimate.py sweep rank 1: batch 8)
PORT_CB_BYTES = 112 * 1024  # port chunk CB budget (fabric_all_gather: 4 chunks per batch best)
INC_EVERY = 8  # arrival increment every N chunks (fabric_all_gather best)
MAX_PARTIALS = 32  # columns of the stats tile: G * col_groups <= 32
STATS_SLOT_BYTES = 128  # 32 fp32 per (chip, tile-row, column group)
L1_WORKER_BUDGET = 1024 * 1024  # bytes of worker CBs the host plan accepts


# ======================================================================================================================
# Groups, schedule, placement (adapted from the fabric_all_gather example)
# ======================================================================================================================


def build_groups(mesh_shape, cluster_axis):
    rows, cols = mesh_shape
    if cluster_axis == 0:
        return [[(r, c) for r in range(rows)] for c in range(cols)]
    return [[(r, c) for c in range(cols)] for r in range(rows)]


def _schedule(p, G, ring):
    """(slices sent toward p+1, slices sent toward p-1), own first, in the order they arrive downstream."""
    if ring:
        kf = G // 2
        kb = G - 1 - kf
        return [(p - i) % G for i in range(kf)], ([(p + i) % G for i in range(kb)] if kb > 0 else [])
    fwd = [p - i for i in range(p + 1)] if p < G - 1 else []
    bwd = [p + i for i in range(G - p)] if p > 0 else []
    return fwd, bwd


_OPP = {"fwd": "bwd", "bwd": "fwd"}


def _needs_ready(chips, coord, d):
    """Port d of `coord` sends a ready to its peer when the peer's opposite port sends into `coord`."""
    ch = chips[coord]
    peer = ch["next"] if d == "fwd" else ch["prev"]
    return peer is not None and bool(chips[peer][_OPP[d]])


_ETH_MAP_CACHE = {}
_BH_ETH_TRANSLATED_X0 = 20  # Blackhole: Ethernet channel i has translated coordinate (20 + i, 25)


def _soc_yaml(mesh_device):
    import yaml

    root = os.environ.get("TT_METAL_HOME", os.getcwd())
    arch_yaml = {"BLACKHOLE": "blackhole_140_arch.yaml", "WORMHOLE_B0": "wormhole_b0_80_arch.yaml"}[
        str(mesh_device.arch()).split(".")[-1]
    ]
    return yaml.safe_load(open(os.path.join(root, "tt_metal", "soc_descriptors", arch_yaml)))


def _eth_physical_lists(mesh_device):
    """{asic unique id: ([physical (x, y) of Ethernet channel i], translated?, translated->physical column map)}."""
    if id(mesh_device) in _ETH_MAP_CACHE:
        return _ETH_MAP_CACHE[id(mesh_device)][1]
    import yaml

    desc = yaml.safe_load(open(ttnn.cluster.serialize_cluster_descriptor()))
    soc = _soc_yaml(mesh_device)
    arch_eth = [tuple(int(v) for v in e.split("-")) for e in soc["eth"]]
    tensix_cols = sorted({int(w.split("-")[0]) for w in soc["functional_workers"]})
    lists = {}
    for chip, uid in desc.get("chip_unique_ids", {}).items():
        h = desc.get("harvesting", {}).get(chip, {})
        mask = int(h.get("eth_harvesting_mask", 0))
        translated = bool(h.get("noc_translation", False))
        tmask = int(h.get("harvest_mask", 0))
        live = [x for i, x in enumerate(tensix_cols) if not (tmask >> i) & 1]
        t2p = {tensix_cols[k]: px for k, px in enumerate(live)} if translated else {}
        lists[int(uid)] = ([e for i, e in enumerate(arch_eth) if not (mask >> i) & 1], translated, t2p)
    _ETH_MAP_CACHE[id(mesh_device)] = (mesh_device, lists)
    return lists


def _chip_maps(mesh_device, coord):
    node = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    uid = int(ttnn.cluster.get_chip_unique_id_from_fabric_node_id(mesh_device, int(node.mesh_id), int(node.chip_id)))
    return _eth_physical_lists(mesh_device).get(uid, (None, False, {}))


def _eth_physical_xy(mesh_device, coord, channel):
    eth_list, _, _ = _chip_maps(mesh_device, coord)
    if eth_list is not None and channel < len(eth_list):
        return eth_list[channel]
    return None


_NOC_GRID_CACHE = {}


def _noc_grid(mesh_device):
    if id(mesh_device) not in _NOC_GRID_CACHE:
        grid = _soc_yaml(mesh_device)["grid"]
        _NOC_GRID_CACHE[id(mesh_device)] = (mesh_device, (int(grid["x_size"]), int(grid["y_size"])))
    return _NOC_GRID_CACHE[id(mesh_device)][1]


def _worker_nearest_noc1(mesh_device, coord, eth_xy, taken, allowed):
    """Free worker with the fewest NoC1 hops (-Y then -X, wrapping) to the Ethernet core at physical eth_xy."""
    t2p = _chip_maps(mesh_device, coord)[2]
    gx, gy = _noc_grid(mesh_device)
    ex, ey = eth_xy
    best = None
    for x, y in sorted(allowed):
        if (x, y) in taken:
            continue
        v = mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        px = t2p.get(v.x, v.x)
        score = ((v.y - ey) % gy + (px - ex) % gx, v.y, px)
        if best is None or score < best[0]:
            best = (score, (x, y))
    return best[1] if best is not None else None


def _fabric_wraps(fabric_config, cluster_axis):
    name = str(fabric_config).split(".")[-1]
    if name in ("FABRIC_2D_TORUS_XY", "FABRIC_1D_RING"):
        return True
    if name == "FABRIC_2D_TORUS_X":
        return cluster_axis == 1
    if name == "FABRIC_2D_TORUS_Y":
        return cluster_axis == 0
    return False


_PLAN_CACHE = {}


def plan(mesh_device, *, cluster_axis, topology, num_links):
    """Groups, per-port schedules and core placement for every chip (cached per mesh / fabric / call shape).

    Raises ValueError for a request the live cluster cannot satisfy (axis of size 1, too many links, a Ring with no
    wrap link or on a fabric config that does not wrap cluster_axis)."""
    fabric_config = ttnn.get_fabric_config()
    key = (id(mesh_device), str(fabric_config), cluster_axis, str(topology), num_links)
    if key in _PLAN_CACHE:
        return _PLAN_CACHE[key][1]
    mesh_shape = tuple(mesh_device.shape)
    groups = build_groups(mesh_shape, cluster_axis)
    G = len(groups[0])
    if G < 2:
        raise ValueError(f"all_gather_rms_norm: cluster_axis={cluster_axis} has size {G}; a group needs >= 2 devices")
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    want_ring = topology == ttnn.Topology.Ring
    if want_ring and G > 2:  # a 2-device ring is the line over the same link pair
        if not _fabric_wraps(fabric_config, cluster_axis):
            raise ValueError(
                f"all_gather_rms_norm: Ring along cluster_axis={cluster_axis} needs a fabric config that wraps it "
                f"(active: {fabric_config})"
            )
        for grp in groups:
            # Under a 2D fabric get_forwarding_link_indices also answers for a destination reached the long way round,
            # so a wrap link is recognised by its direction: the hop last -> first must leave in the group's forward
            # direction (the direction of first -> second), not back along the line.
            fwd_dir = ttnn.get_eth_forwarding_direction(mesh_device, node(grp[0]), node(grp[1]))
            wrap_dir = ttnn.get_eth_forwarding_direction(mesh_device, node(grp[-1]), node(grp[0]))
            links = ttnn.get_forwarding_link_indices(mesh_device, node(grp[-1]), node(grp[0]))
            if not links or wrap_dir != fwd_dir:
                raise ValueError(
                    f"all_gather_rms_norm: Ring along cluster_axis={cluster_axis}: no wrap link {grp[-1]} -> {grp[0]}"
                )
    ring = want_ring and G > 2  # a 2-chip ring is a line

    chips = {}
    for grp in groups:
        for p, coord in enumerate(grp):
            nxt = grp[(p + 1) % G] if (ring or p < G - 1) else None
            prv = grp[(p - 1) % G] if (ring or p > 0) else None
            fwd, bwd = _schedule(p, G, ring)
            chips[coord] = dict(p=p, G=G, next=nxt, prev=prv, fwd=fwd, bwd=bwd)

    # links per hop: every hop the op uses must have the requested links
    hop_links = {}
    for coord, ch in chips.items():
        for d in ("fwd", "bwd"):
            peer = ch["next"] if d == "fwd" else ch["prev"]
            if peer is None or not (ch[d] or _needs_ready(chips, coord, d)):
                continue
            hop_links[(coord, d)] = list(ttnn.get_forwarding_link_indices(mesh_device, node(coord), node(peer)))
    usable = min(len(v) for v in hop_links.values())
    if num_links is None:
        num_links = usable
    if num_links <= 0 or num_links > usable:
        raise ValueError(
            f"all_gather_rms_norm: num_links={num_links} requested, {usable} usable on every hop "
            f"(topology={topology}, fabric={fabric_config})"
        )
    for (coord, d), links in hop_links.items():
        chips[coord][f"{d}_links"] = links[:num_links]

    grid = mesh_device.compute_with_storage_grid_size()
    allowed = {(x, y) for x in range(grid.x) for y in range(grid.y)}
    # Port cores: one per (direction, link) on every chip, next to the connection's Ethernet core.
    for coord, ch in chips.items():
        taken = set()
        ports = {}
        for d in ("fwd", "bwd"):
            peer = ch["next"] if d == "fwd" else ch["prev"]
            for l in range(num_links):
                core = None
                links = ch.get(f"{d}_links")
                if links:
                    args = list(
                        ttnn.setup_fabric_connection(
                            mesh_device,
                            node(coord),
                            node(peer),
                            links[l],
                            ttnn.ProgramDescriptor(),
                            ttnn.CoreCoord(0, 0),
                        )
                    )
                    exy = _eth_physical_xy(mesh_device, coord, int(args[0]))
                    if exy is not None:
                        core = _worker_nearest_noc1(mesh_device, coord, exy, taken, allowed)
                ports[(d, l)] = core
                if core is not None:
                    taken.add(core)
        for k, core in ports.items():  # receive-only ports (line ends) or no placement info: the first free core
            if core is None:
                core = next(c for c in sorted(allowed, key=lambda c: (c[1], c[0])) if c not in taken)
                ports[k] = core
                taken.add(core)
        ch["ports"] = ports
    port_union = {c for ch in chips.values() for c in ch["ports"].values()}
    # Hub: the free core (on every chip) closest to the grid centre.
    cx, cy = (grid.x - 1) / 2.0, (grid.y - 1) / 2.0
    free = sorted(allowed - port_union, key=lambda c: (abs(c[0] - cx) + abs(c[1] - cy), c[1], c[0]))
    hub = free[0]
    workers = sorted(allowed - port_union - {hub}, key=lambda c: (c[1], c[0]))
    result = dict(
        chips=chips,
        G=G,
        ring=ring,
        num_links=num_links,
        hub=hub,
        workers=workers,
        grid=(grid.x, grid.y),
        port_union=port_union,
    )
    _PLAN_CACHE[key] = (mesh_device, result)
    return result


# ======================================================================================================================
# Work split
# ======================================================================================================================


def plan_workers(Mt, Wt, G, n_avail):
    """Rows over the workers first (independent axis), then the dependent column axis split into col_groups so the
    grid fills; the stats tile caps G * col_groups at 32."""
    n_row_groups = min(Mt, n_avail)
    rows_per = -(-Mt // n_row_groups)
    n_row_groups = -(-Mt // rows_per)
    col_groups = max(1, min(n_avail // n_row_groups, Wt, MAX_PARTIALS // G))
    blocks = []
    base, extra = divmod(Wt, col_groups)
    for i in range(n_row_groups):
        row0 = i * rows_per
        nrows = min(rows_per, Mt - row0)
        c = 0
        for g in range(col_groups):
            ncols = base + (1 if g < extra else 0)
            blocks.append(dict(row0=row0, nrows=nrows, col0=c, ncols=ncols, g=g))
            c += ncols
    return blocks, col_groups, rows_per


def _chunks_per_slice(rows, Wt, num_banks, run_pages, link, num_links):
    """Chunks one port's walk visits for one slice (replica of for_each_chunk)."""
    nj = min(Wt, num_banks)
    cls = 0
    total = 0
    for _ in range(rows):
        for j in range(nj):
            mine = cls == link
            cls = (cls + 1) % num_links
            if mine:
                per = (Wt - j + num_banks - 1) // num_banks
                total += -(-per // run_pages)
    return total


def _incs(entry_chunks, inc_every):
    """Increments a sender issues for entries of these chunk counts: every inc_every-th chunk and each entry's last."""
    sent, n = 0, 0
    for c in entry_chunks:
        for i in range(1, c + 1):
            sent += 1
            n += sent % inc_every == 0 or i == c
    return n


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _merged(cores):
    """Merge single cores into row rectangles (contiguous x runs per y), then a CoreRangeSet."""
    by_y = {}
    for x, y in cores:
        by_y.setdefault(y, []).append(x)
    ranges = []
    for y in sorted(by_y):
        xs = sorted(by_y[y])
        start = prev = xs[0]
        for x in xs[1:] + [None]:
            if x is not None and x == prev + 1:
                prev = x
                continue
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(start, y), ttnn.CoreCoord(prev, y)))
            if x is not None:
                start = prev = x
    # merge vertically identical x-runs
    merged = []
    for r in ranges:
        for i, m in enumerate(merged):
            if m.start.x == r.start.x and m.end.x == r.end.x and m.end.y + 1 == r.start.y:
                merged[i] = ttnn.CoreRange(m.start, ttnn.CoreCoord(m.end.x, r.end.y))
                break
        else:
            merged.append(r)
    return ttnn.CoreRangeSet(merged)


# ======================================================================================================================
# Program
# ======================================================================================================================


def create_mesh_program_descriptor(
    mesh_device,
    input_tensor,
    gamma,
    output_tensor,
    staging_tensor,
    scratch_addr,
    sem_addrs,
    pl,
    *,
    epsilon,
    compute_kernel_config,
):
    chips, G, num_links = pl["chips"], pl["G"], pl["num_links"]
    arrival_addr, ready_addr, stats_arrival_addr = sem_addrs
    shape = list(input_tensor.padded_shape)
    Wt = shape[-1] // 32
    Mt = math.prod(shape[:-2]) * shape[-2] // 32
    GWt = G * Wt
    W_local = int(input_tensor.shape[-1])
    W = G * W_local
    partial_w = W_local % 32
    retile = partial_w != 0  # slices land mid-tile of the dense output: gather tile-aligned, then re-tile
    Wt_out = -(-W // 32)
    own = staging_tensor if retile else output_tensor  # where the slices are gathered (tile-aligned per slice)

    blocks, NG, rows_per = plan_workers(Mt, Wt, G, len(pl["workers"]))
    used_workers = pl["workers"][: len(blocks)]
    stats_block = Mt * NG * STATS_SLOT_BYTES

    x_tile = int(input_tensor.buffer_aligned_page_size())
    out_page = int(output_tensor.buffer_aligned_page_size())
    out_dtype = output_tensor.dtype
    has_gamma = gamma is not None
    gamma_is_rm = has_gamma and gamma.layout == ttnn.ROW_MAJOR_LAYOUT
    gamma_dtype = gamma.dtype if has_gamma else ttnn.bfloat16
    g_tile = ttnn.tile_size(gamma_dtype)
    g_elem = 4 if gamma_dtype == ttnn.float32 else 2
    f32_tile = ttnn.tile_size(ttnn.float32)
    bf16_tile = ttnn.tile_size(ttnn.bfloat16)
    max_cols = max(b["ncols"] for b in blocks)

    footprint = (
        rows_per * max_cols * x_tile
        + 2 * bf16_tile
        + (max_cols * g_tile if has_gamma else 0)
        + max_cols * f32_tile
        + 2 * f32_tile * 2
        + 3 * f32_tile
        + 2 * COMPUTE_BLOCK * (f32_tile + out_page)
    )
    if footprint > L1_WORKER_BUDGET:
        raise RuntimeError(
            f"all_gather_rms_norm: worker block {rows_per}x{max_cols} tiles needs {footprint} B of L1 CBs "
            f"(> {L1_WORKER_BUDGET}); this shape needs a streaming regime"
        )

    num_banks = mesh_device.dram_grid_size().x * mesh_device.dram_grid_size().y
    payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
    run_pages = max(1, payload // out_page)
    chunk_bytes = run_pages * out_page
    group = max(1, min(8, PORT_CB_BYTES // (2 * chunk_bytes)))

    in_ct = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    out_ct = list(ttnn.TensorAccessorArgs(own).get_compile_time_args())
    final_ct = list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    g_ct = list(
        ttnn.TensorAccessorArgs(gamma).get_compile_time_args()
        if has_gamma
        else ttnn.TensorAccessorArgs().get_compile_time_args()
    )
    x_addr = int(input_tensor.buffer_address())
    out_addr = int(own.buffer_address())
    final_addr = int(output_tensor.buffer_address())
    g_addr = int(gamma.buffer_address()) if has_gamma else 0

    virt = lambda c: mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(*c))
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    dm = lambda risc, noc: ttnn.DataMovementConfigDescriptor(
        processor=getattr(ttnn.DataMovementProcessor, risc), noc=noc
    )
    gx, gy = pl["grid"]
    grid_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    v0, v1 = virt((0, 0)), virt((gx - 1, gy - 1))
    hub = pl["hub"]
    hv = virt(hub)
    worker_set = _merged(used_workers)

    cfg = compute_kernel_config
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_STATS] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg = ttnn.ComputeConfigDescriptor()
    compute_cfg.math_fidelity = cfg.math_fidelity
    compute_cfg.fp32_dest_acc_en = cfg.fp32_dest_acc_en
    compute_cfg.math_approx_mode = cfg.math_approx_mode
    compute_cfg.dst_full_sync_en = getattr(cfg, "dst_full_sync_en", False)
    compute_cfg.unpack_to_dest_mode = modes

    def cb(idx, dtype, page, pages, cores):
        return ttnn.CBDescriptor(
            total_size=page * pages,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)],
        )

    worker_cbs = [
        cb(CB_X_TILES, input_tensor.dtype, x_tile, rows_per * max_cols, worker_set),
        cb(CB_SCALER, ttnn.bfloat16, bf16_tile, 2 if partial_w else 1, worker_set),
        cb(CB_EPS, ttnn.bfloat16, bf16_tile, 1, worker_set),
        cb(CB_X_SQUARED, ttnn.float32, f32_tile, max_cols, worker_set),
        cb(CB_PARTIAL, ttnn.float32, f32_tile, 2, worker_set),
        cb(CB_STATS, ttnn.float32, f32_tile, 2, worker_set),
        cb(CB_MEAN_SQ, ttnn.float32, f32_tile, 1, worker_set),
        cb(CB_RINV, ttnn.float32, f32_tile, 1, worker_set),
        cb(CB_RINV_BCAST, ttnn.float32, f32_tile, 1, worker_set),
        cb(CB_OUT_TILES, out_dtype, out_page, 2 * COMPUTE_BLOCK, worker_set),
    ]
    if has_gamma:
        worker_cbs += [
            cb(CB_GAMMA, gamma_dtype, g_tile, max_cols, worker_set),
            cb(CB_NORMED, ttnn.float32, f32_tile, 2 * COMPUTE_BLOCK, worker_set),
        ]
        if retile:
            worker_cbs.append(cb(CB_GAMMA_STAGE, gamma_dtype, g_tile, 2, worker_set))
    if retile:
        worker_cbs.append(cb(CB_RETILE, out_dtype, out_page, 2, worker_set))
    if has_gamma:
        gp = list(gamma.padded_shape)
        gamma_pages = gp[-2] if gamma_is_rm else gp[-1] // 32
    else:
        gamma_pages = 1

    reader_ct = (
        [
            CB_X_TILES,
            CB_SCALER,
            CB_EPS,
            CB_GAMMA,
            CB_STATS,
            G,
            Wt,
            int(has_gamma),
            int(gamma_is_rm),
            g_elem,
            _f32_bits(epsilon),
            READ_BLOCK,
            SEM_STATS_READY,
            partial_w,
            W_local,
            gamma_pages,
            CB_GAMMA_STAGE,
        ]
        + in_ct
        + g_ct
    )
    compute_ct = [
        CB_X_TILES,
        CB_SCALER,
        CB_EPS,
        CB_GAMMA,
        CB_X_SQUARED,
        CB_PARTIAL,
        CB_STATS,
        CB_MEAN_SQ,
        CB_RINV,
        CB_RINV_BCAST,
        CB_NORMED,
        CB_OUT_TILES,
        int(has_gamma),
        COMPUTE_BLOCK,
        _f32_bits(1.0 / W),
        partial_w,
    ]
    elem_bytes = 4 if out_dtype == ttnn.float32 else 2
    writer_ct = (
        [
            CB_PARTIAL,
            CB_OUT_TILES,
            G,
            Wt,
            COMPUTE_BLOCK,
            SEM_LOCAL_STATS,
            SEM_DONE,
            int(retile),
            elem_bytes,
            W_local,
            Wt_out,
            SEM_GATHER_READY,
            CB_RETILE,
        ]
        + out_ct
        + final_ct
    )
    # re-tile pass: the dense output's tiles, split evenly over the workers
    n_out_tiles = Mt * Wt_out if retile else 0
    rt_base, rt_extra = divmod(n_out_tiles, len(blocks))
    port_reader_ct = [CB_CHUNKS, out_page, run_pages, num_banks, group, INC_EVERY, SEM_OWN_READY] + out_ct
    sems = [
        ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=grid_set, initial_value=0)
        for i in range(NUM_SEMS)
    ]
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    # Stage zones (MaybeDeviceZoneScope) stay in the kernels; they are compiled in only for a per-stage breakdown run
    # (AGRMS_ZONES=1). With the device profiler on, the whole-op timing protocol (eval/ccl_perf.py: 600 programs per
    # profiler read) loses programs once every RISC also writes its stage markers, so whole-op runs build without them.
    zone_defs = [] if os.environ.get("AGRMS_ZONES") == "1" else [("KERNEL_LIB_NO_PERF_ZONES", "1")]

    mesh_desc = ttnn.MeshProgramDescriptor()
    for coord, ch in chips.items():
        p = ch["p"]
        program = ttnn.ProgramDescriptor()
        program.semaphores = sems
        port_cores = list(ch["ports"].values())
        port_set = _merged(port_cores)
        program.cbs = worker_cbs + [cb(CB_CHUNKS, out_dtype, out_page, 2 * group * run_pages, port_set)]

        reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        rt_next = 0
        for wi, ((x, y), b) in enumerate(zip(used_workers, blocks)):
            rt_n = rt_base + (1 if wi < rt_extra else 0)
            reader_rt[x][y] = [x_addr, g_addr, b["row0"], b["nrows"], b["col0"], b["ncols"], p, Mt, NG, scratch_addr]
            compute_rt[x][y] = [b["nrows"], b["ncols"], int(b["col0"] + b["ncols"] == Wt)]
            writer_rt[x][y] = [
                out_addr,
                b["row0"],
                b["nrows"],
                b["col0"],
                b["ncols"],
                p,
                Mt,
                NG,
                b["g"],
                scratch_addr,
                hv.x,
                hv.y,
                final_addr,
                rt_next,
                rt_n,
            ]
            rt_next += rt_n

        # ---- ports ----
        port_reader_rt, sender_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        arg_counts = []
        stats_ports, send_ports = [], []
        for (d, l), core in ch["ports"].items():
            peer = ch["next"] if d == "fwd" else ch["prev"]
            sends = ch[d] if peer is not None else []
            up = ch["prev"] if d == "fwd" else ch["next"]
            up_sends = chips[up][d] if up is not None else []
            full = _chunks_per_slice(Mt, Wt, num_banks, run_pages, l, num_links)
            mine = full * len(sends)
            cx, cy = core
            port_reader_rt[cx][cy] = [out_addr, Mt, GWt, Wt, l, num_links, arrival_addr, full, mine, len(sends)] + list(
                sends
            )
            arg_counts.append(10 + len(sends))
            has_stats = l == 0
            args = [
                out_addr,
                Mt,
                GWt,
                Wt,
                l,
                num_links,
                arrival_addr,
                _incs([full] * len(up_sends), INC_EVERY),
                mine,
                full,
                ready_addr,
            ]
            send_ready = _needs_ready(chips, coord, d)
            rc = virt(chips[peer]["ports"][(_OPP[d], l)]) if send_ready else None
            args += [1, rc.x, rc.y] if send_ready else [0, 0, 0]
            links = ch.get(f"{d}_links")
            if links:
                pc = virt(chips[peer]["ports"][(d, l)])
                pn = node(peer)
                args += [pc.x, pc.y, int(pn.mesh_id), int(pn.chip_id)]
            else:
                args += [0, 0, 0, 0]
            up_stats = list(up_sends) if has_stats else []
            args += [scratch_addr, stats_arrival_addr, hv.x, hv.y, p, len(up_stats)] + up_stats
            args += [len(sends)] + list(sends)
            arg_counts.append(len(args))
            if links and (sends or send_ready):
                args += list(
                    ttnn.setup_fabric_connection(
                        mesh_device, node(coord), node(peer), links[l], program, ttnn.CoreCoord(cx, cy)
                    )
                )
            sender_rt[cx][cy] = args
            vc = virt(core)
            if has_stats and sends:
                stats_ports.append((vc.x << 16) | vc.y)
            if sends:
                send_ports.append((vc.x << 16) | vc.y)

        hub_rt = ttnn.RuntimeArgs()
        hub_rt[hub[0]][hub[1]] = (
            [len(blocks), G - 1, scratch_addr, G * stats_block, v0.x, v0.y, v1.x, v1.y, gx * gy]
            + [len(stats_ports)]
            + stats_ports
            + [len(send_ports)]
            + send_ports
            + [len(ch["ports"]) if retile else 0]
        )

        # The program cache does not key on each core's runtime-arg count, and a cached program refuses a different
        # one; the schedule sets the ports' counts, so they key the port kernels (as the example does).
        port_key = [("AGRMS_PORT_ARG_COUNTS", "_".join(map(str, arg_counts)))]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "all_gather_rms_norm_reader.cpp"),
                source_type=src,
                core_ranges=worker_set,
                compile_time_args=reader_ct,
                runtime_args=reader_rt,
                defines=zone_defs,
                config=dm("RISCV_1", NOC0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "all_gather_rms_norm_writer.cpp"),
                source_type=src,
                core_ranges=worker_set,
                compile_time_args=writer_ct,
                runtime_args=writer_rt,
                defines=zone_defs,
                config=dm("RISCV_0", NOC1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "all_gather_rms_norm_compute.cpp"),
                source_type=src,
                core_ranges=worker_set,
                compile_time_args=compute_ct,
                runtime_args=compute_rt,
                defines=zone_defs,
                config=compute_cfg,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "all_gather_rms_norm_hub.cpp"),
                source_type=src,
                core_ranges=_merged([hub]),
                compile_time_args=[
                    SEM_LOCAL_STATS,
                    SEM_REMOTE_STATS,
                    SEM_DONE,
                    SEM_STATS_READY,
                    SEM_OWN_STATS,
                    SEM_OWN_READY,
                    SEM_GATHERED,
                    SEM_GATHER_READY,
                ],
                runtime_args=hub_rt,
                defines=zone_defs,
                config=dm("RISCV_0", NOC0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "all_gather_rms_norm_port_reader.cpp"),
                source_type=src,
                core_ranges=port_set,
                compile_time_args=port_reader_ct,
                runtime_args=port_reader_rt,
                defines=port_key + zone_defs,
                config=dm("RISCV_1", NOC0),
            ),
        ]
        # link-0 ports carry the stats (has_stats is a compile-time arg): one sender kernel per link class
        for l in range(num_links):
            cores_l = [c for (d, ll), c in ch["ports"].items() if ll == l]
            rt_l = ttnn.RuntimeArgs()
            for cx, cy in cores_l:
                rt_l[cx][cy] = sender_rt[cx][cy]
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "all_gather_rms_norm_port_sender.cpp"),
                    source_type=src,
                    core_ranges=_merged(cores_l),
                    compile_time_args=[
                        CB_CHUNKS,
                        out_page,
                        run_pages,
                        num_banks,
                        group,
                        INC_EVERY,
                        int(l == 0),
                        stats_block,
                        payload,
                        SEM_OWN_STATS,
                        SEM_REMOTE_STATS,
                        SEM_GATHERED,
                        int(retile),
                    ]
                    + out_ct,
                    runtime_args=rt_l,
                    defines=port_key + zone_defs,
                    config=dm("RISCV_0", NOC1),
                )
            )
        program.kernels = kernels
        r, c = coord
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc
