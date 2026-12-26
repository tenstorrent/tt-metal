# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""all_gather_rms_norm — MeshProgramDescriptor: one program per chip, launched by one ttnn.generic_op.

Per chip (op_design.md, gather-first):
  ports    one per (direction with a neighbour, link), next to its Ethernet core: the port reader stages the chip's
           own input slice, the port sender multicasts it into the same output pages of every chip in that direction
           (a fused write + increment of the row's landing counter on the row's stats core at the link's last chunk of
           each row). Link-0 ports announce the chip's start to the chips in range (ready fence).
  hub      one fixed core: waits for the readies of every chip a direction sends to, releases that direction's ports.
  workers  (grid minus every chip's port cores minus the hub; the same cores on every chip): reader / compute /
           writer. Stats cores run ttnn.rms_norm's statistics over the full gathered row in column order (a copy of
           stock's code: bit-exact) and ship the row's 1/RMS tile to the row's normalize workers; every worker
           normalizes a contiguous range of output tiles in place.

Placement helpers are adapted from ttnn/ttnn/operations/examples/fabric_all_gather (copied, not imported): the port
placement reads each connection's Ethernet channel from its host-side connection args (no probe program, so a call
dispatches exactly one program).
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

NOC0 = ttnn.NOC.RISCV_0_default
NOC1 = ttnn.NOC.RISCV_1_default

# ---- worker CB slots ----
CB_IN = 0
CB_SCALER = 1
CB_EPS = 2
CB_XMM2 = 3
CB_ACCUMULATE = 4
CB_EX2 = 5
CB_EX2PE = 6
CB_RINV = 7
CB_XN = 8
CB_GAMMA = 9
CB_FUSION = 10
CB_OUT = 11
CB_EX2PE_B = 12
# ---- port CB ----
CB_CHUNKS = 0

# ---- program-local semaphores (declared on the whole grid) ----
SEM_RINV = 0  # workers: 1/RMS tiles landed in cb_rinv
SEM_GO = 1  # ports: every chip of my direction has started this call
NUM_SEMS = 2

# ---- knobs (single source of truth) ----
STATS_BLOCK_FP32 = 4  # stock's block_size at fp32 DEST (layernorm_op_multi_core.cpp:486): fixed by bit-exactness
NORM_BLOCK = 4  # normalize tiles per compute block (fp32 DEST half-sync)
STATS_CB_BLOCKS = 2  # cb_in depth in blocks
NORM_CB_BLOCKS = 2  # cb_xn / cb_gamma / cb_fusion / cb_out depth in blocks
EX2PE_PAGES = 8  # stock's im4_t
PORT_CB_BYTES = 112 * 1024  # port chunk CB budget (fabric_all_gather: 4 chunks per batch best)
COUNTER_WORDS = 256  # landing-counter words per core in the persistent scratch: rows_per_stats * G must fit


def build_groups(mesh_shape, cluster_axis):
    rows, cols = mesh_shape
    if cluster_axis == 0:
        return [[(r, c) for r in range(rows)] for c in range(cols)]
    return [[(r, c) for c in range(cols)] for r in range(rows)]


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
    """Groups, per-chip ports (placement, multicast ranges) and the worker set (cached per mesh / fabric / call).

    Raises ValueError for a request the live cluster cannot satisfy (axis of size 1, too many links, a Ring with no
    wrap link or on a fabric config that does not wrap cluster_axis). Phase 0 runs a Ring with the line multicast
    schedule along the group order (correct on any ring; the wrap link is not used yet)."""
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
    if topology == ttnn.Topology.Ring and G > 2:  # a 2-device ring is the line over the same link pair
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

    chips = {}
    for grp in groups:
        for p, coord in enumerate(grp):
            dirs = {}
            if p < G - 1:
                dirs["fwd"] = dict(peer=grp[p + 1], hops=G - 1 - p)
            if p > 0:
                dirs["bwd"] = dict(peer=grp[p - 1], hops=p)
            chips[coord] = dict(p=p, G=G, dirs=dirs)

    # links per hop: every hop of the line carries every link's multicast
    usable = None
    for coord, ch in chips.items():
        for d, info in ch["dirs"].items():
            links = list(ttnn.get_forwarding_link_indices(mesh_device, node(coord), node(info["peer"])))
            info["links"] = links
            usable = len(links) if usable is None else min(usable, len(links))
            fdir = ttnn.get_eth_forwarding_direction(mesh_device, node(coord), node(info["peer"]))
            if fdir is None or int(fdir) > 3:
                raise ValueError(f"all_gather_rms_norm: no cardinal fabric direction {coord} -> {info['peer']}")
            info["fdir"] = int(fdir)
    usable = usable or 0
    if num_links is None:
        num_links = usable
    if num_links <= 0 or num_links > usable:
        raise ValueError(
            f"all_gather_rms_norm: num_links={num_links} requested, {usable} usable on every hop "
            f"(topology={topology}, fabric={fabric_config})"
        )

    grid = mesh_device.compute_with_storage_grid_size()
    allowed = {(x, y) for x in range(grid.x) for y in range(grid.y)}
    for coord, ch in chips.items():
        taken = set()
        ports = {}
        for d, info in ch["dirs"].items():
            for l in range(num_links):
                args = list(
                    ttnn.setup_fabric_connection(
                        mesh_device,
                        node(coord),
                        node(info["peer"]),
                        info["links"][l],
                        ttnn.ProgramDescriptor(),
                        ttnn.CoreCoord(0, 0),
                    )
                )
                exy = _eth_physical_xy(mesh_device, coord, int(args[0]))
                core = _worker_nearest_noc1(mesh_device, coord, exy, taken, allowed) if exy is not None else None
                if core is None:
                    core = next(c for c in sorted(allowed, key=lambda c: (c[1], c[0])) if c not in taken)
                ports[(d, l)] = core
                taken.add(core)
        ch["ports"] = ports
    port_union = {c for ch in chips.values() for c in ch["ports"].values()}
    cx, cy = (grid.x - 1) / 2.0, (grid.y - 1) / 2.0
    free = sorted(allowed - port_union, key=lambda c: (abs(c[0] - cx) + abs(c[1] - cy), c[1], c[0]))
    hub = free[0]
    workers = sorted(allowed - port_union - {hub}, key=lambda c: (c[1], c[0]))
    result = dict(
        chips=chips,
        G=G,
        num_links=num_links,
        hub=hub,
        workers=workers,
        grid=(grid.x, grid.y),
        cluster_axis=cluster_axis,
    )
    _PLAN_CACHE[key] = (mesh_device, result)
    return result


# ======================================================================================================================
# Work split
# ======================================================================================================================


def plan_work(Mt, GWt, n_workers):
    """Stats rows over the workers (independent tile-rows, contiguous), then the output tiles (Mt * GWt, flattened
    row-major == output page order) in contiguous ranges over all workers. Returns per-worker dicts."""
    n_stats = min(Mt, n_workers)
    rps = -(-Mt // n_stats)
    n_stats = -(-Mt // rps)
    total = Mt * GWt
    n_norm = min(n_workers, total)
    per = -(-total // n_norm)
    n_norm = -(-total // per)
    work = []
    for w in range(n_workers):
        row0 = w * rps
        nst = max(0, min(rps, Mt - row0)) if w < n_stats else 0
        start = w * per
        cnt = max(0, min(per, total - start)) if w < n_norm else 0
        nrows = ((start + cnt - 1) // GWt - start // GWt + 1) if cnt > 0 else 0
        work.append(
            dict(
                stats_row0=row0, n_stats=nst, norm_start=start, norm_count=cnt, norm_row0=start // GWt, norm_rows=nrows
            )
        )
    return work, n_stats, rps


def _port_chunks(Mt, Wt, num_banks, run_pages, link, num_links):
    """Chunks one port sends (replica of for_each_own_chunk)."""
    nj = min(Wt, num_banks)
    cls, total = 0, 0
    for _ in range(Mt):
        for j in range(nj):
            mine = cls == link
            cls = (cls + 1) % num_links
            if mine:
                per = (Wt - j + num_banks - 1) // num_banks
                total += -(-per // run_pages)
    return total


def _one_rt(core, args):
    rt = ttnn.RuntimeArgs()
    rt[core[0]][core[1]] = args
    return rt


def _port_rows(Mt, Wt, num_banks, link, num_links):
    """Rows in which one port has at least one chunk (replica of for_each_own_chunk's class dealing)."""
    nj = min(Wt, num_banks)
    cls, rows = 0, 0
    for _ in range(Mt):
        mine = False
        for _ in range(nj):
            mine = mine or cls == link
            cls = (cls + 1) % num_links
        rows += int(mine)
    return rows


# Landing order (pacing): a port sending a higher-column slice lags its upstream same-direction port by LAG rows.
# 0 disables the gates (the Phase 0 schedule).
def _landing_lag_rows():
    return int(os.environ.get("AGRLO_LAG", "4"))


def _hub_head_args(chips, coord, p, G, num_links, Mt, Wt, num_banks, virt, page_bytes):
    """Hub relay of the forward-chain leader's head increments: [n, (word, rows, port xy or 0) per link]."""
    if not (_landing_lag_rows() > 0 and _landing_tail_rows() > 0 and G >= 4 and p >= 1):
        return [0]
    out = [num_links]
    for l in range(num_links):
        xy = 0
        if 2 <= p <= G - 2:
            v = virt(chips[coord]["ports"][("fwd", l)])
            xy = (v.x << 16) | v.y
        stride = _landing_stride(Wt, page_bytes, num_links)
        out += [COUNTER_WORDS - 1 - l, -(-_port_rows(Mt, Wt, num_banks, l, num_links) // stride), xy]
    return out


def _landing_wmin():
    """Lowest group index whose backward port is gated behind W_{p-1} (2: every one that has an upstream)."""
    return int(os.environ.get("AGRLO_WMIN", "3"))


def _landing_emin():
    """Lowest group index whose forward port is gated behind E_{p-1} (1: every one that has an upstream)."""
    return int(os.environ.get("AGRLO_EMIN", "2"))


def _landing_stride(Wt, page_bytes, num_links):
    """Rows per pacing signal: about AGRLO_SIG_BYTES of one link's data between signals (header-only packets are a
    fabric slot each: at narrow rows a signal per row costs packet rate)."""
    target = int(os.environ.get("AGRLO_SIG_BYTES", "1"))
    per_row = max(1, Wt * page_bytes // max(1, num_links))
    return max(1, -(-target // per_row))


def _landing_cap_rows():
    """Lead cap of a forward port over the next chip's forward port (0: no cap). Clamped to >= lag (deadlock-free)."""
    return int(os.environ.get("AGRLO_CAP", "0"))


def _landing_tail_rows():
    """Only a port's last TAIL rows are gated (0: every row)."""
    return int(os.environ.get("AGRLO_TAIL", "0"))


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
    mesh_device, input_tensor, gamma, output_tensor, counters_addr, ready_addrs, pl, *, epsilon, compute_kernel_config
):
    chips, G, num_links = pl["chips"], pl["G"], pl["num_links"]
    ready_fwd_addr, ready_bwd_addr = ready_addrs
    shape = list(input_tensor.padded_shape)
    Wt = shape[-1] // 32
    Mt = math.prod(shape[:-2]) * shape[-2] // 32
    GWt = G * Wt
    W = G * int(input_tensor.shape[-1])
    workers = pl["workers"]
    work, n_stats, rps = plan_work(Mt, GWt, len(workers))
    if rps * G > COUNTER_WORDS:
        raise RuntimeError(f"all_gather_rms_norm: {rps} stats rows per core x G={G} exceed the counter scratch")
    max_norm_rows = max(1, max(w["norm_rows"] for w in work))

    cfg = compute_kernel_config
    block_size = STATS_BLOCK_FP32 if cfg.fp32_dest_acc_en else 8  # stock: fp32_dest_acc_en ? 4 : 8
    x_tile = int(input_tensor.buffer_aligned_page_size())
    out_page = int(output_tensor.buffer_aligned_page_size())
    x_dtype, out_dtype = input_tensor.dtype, output_tensor.dtype
    has_gamma = gamma is not None
    gamma_is_rm = has_gamma and gamma.layout == ttnn.ROW_MAJOR_LAYOUT
    gamma_dtype = gamma.dtype if has_gamma else ttnn.bfloat16
    g_tile = ttnn.tile_size(gamma_dtype)
    g_elem = 4 if gamma_dtype == ttnn.float32 else 2
    f32_tile = ttnn.tile_size(ttnn.float32)
    bf16_tile = ttnn.tile_size(ttnn.bfloat16)

    num_banks = mesh_device.dram_grid_size().x * mesh_device.dram_grid_size().y
    payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
    run_pages = max(1, payload // out_page)
    chunk_bytes = run_pages * out_page
    group = max(1, min(8, PORT_CB_BYTES // (2 * chunk_bytes)))
    need_per_row = min(min(Wt, num_banks), num_links)  # links with a chunk in each row (classes dealt round-robin)

    in_ct = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    out_ct = list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    g_ct = list(
        ttnn.TensorAccessorArgs(gamma).get_compile_time_args()
        if has_gamma
        else ttnn.TensorAccessorArgs().get_compile_time_args()
    )
    x_addr = int(input_tensor.buffer_address())
    out_addr = int(output_tensor.buffer_address())
    g_addr = int(gamma.buffer_address()) if has_gamma else 0

    virt = lambda c: mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(*c))
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    dm = lambda risc, noc: ttnn.DataMovementConfigDescriptor(
        processor=getattr(ttnn.DataMovementProcessor, risc), noc=noc
    )
    gx, gy = pl["grid"]
    grid_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    hub = pl["hub"]
    hv = virt(hub)
    worker_set = _merged(workers)
    wv = [virt(c) for c in workers]
    stats_coords = [(wv[s].x << 16) | wv[s].y for s in range(n_stats)]

    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_ACCUMULATE] = ttnn.UnpackToDestMode.UnpackToDestFp32  # stock: ACCUMULATE is UnpackToDest
    compute_cfg = ttnn.ComputeConfigDescriptor()
    compute_cfg.math_fidelity = cfg.math_fidelity
    compute_cfg.fp32_dest_acc_en = cfg.fp32_dest_acc_en
    compute_cfg.math_approx_mode = cfg.math_approx_mode
    compute_cfg.dst_full_sync_en = getattr(cfg, "dst_full_sync_en", False)
    compute_cfg.unpack_to_dest_mode = modes
    interm = ttnn.float32 if cfg.fp32_dest_acc_en else ttnn.bfloat16  # stock's intermediate format
    i_tile = ttnn.tile_size(interm)

    def cb(idx, dtype, page, pages, cores):
        return ttnn.CBDescriptor(
            total_size=page * pages,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)],
        )

    # every worker declares the same CB set: cb_rinv must sit at one address on all of them
    worker_cbs = [
        cb(CB_IN, x_dtype, x_tile, STATS_CB_BLOCKS * block_size, worker_set),
        cb(CB_SCALER, ttnn.bfloat16, bf16_tile, 1, worker_set),
        cb(CB_EPS, ttnn.bfloat16, bf16_tile, 1, worker_set),
        cb(CB_XMM2, interm, i_tile, 2 * block_size, worker_set),
        cb(CB_ACCUMULATE, ttnn.float32, f32_tile, 1, worker_set),
        cb(CB_EX2, interm, i_tile, 2, worker_set),
        cb(CB_EX2PE, interm, i_tile, EX2PE_PAGES, worker_set),
        cb(CB_EX2PE_B, interm, i_tile, 2, worker_set),
        cb(CB_RINV, interm, i_tile, max_norm_rows, worker_set),
        cb(CB_XN, x_dtype, x_tile, NORM_CB_BLOCKS * NORM_BLOCK, worker_set),
        cb(CB_GAMMA, gamma_dtype, g_tile, NORM_CB_BLOCKS * NORM_BLOCK, worker_set),
        cb(CB_FUSION, interm, i_tile, NORM_CB_BLOCKS * NORM_BLOCK, worker_set),
        cb(CB_OUT, out_dtype, out_page, NORM_CB_BLOCKS * NORM_BLOCK, worker_set),
    ]

    reader_ct = (
        [
            CB_IN,
            CB_SCALER,
            CB_EPS,
            CB_RINV,
            CB_XN,
            CB_GAMMA,
            G,
            Wt,
            int(has_gamma),
            int(gamma_is_rm),
            g_elem,
            block_size,
            NORM_BLOCK,
            SEM_RINV,
        ]
        + in_ct
        + out_ct
        + g_ct
    )
    compute_ct = [
        CB_IN,
        CB_SCALER,
        CB_EPS,
        CB_XMM2,
        CB_ACCUMULATE,
        CB_EX2,
        CB_EX2PE,
        CB_RINV,
        CB_XN,
        CB_GAMMA,
        CB_FUSION,
        CB_OUT,
        int(has_gamma),
        block_size,
        NORM_BLOCK,
        GWt,
        _f32_bits(1.0 / W),
        CB_EX2PE_B,
    ]
    writer_ct = [CB_EX2PE_B, CB_RINV, CB_OUT, GWt, NORM_BLOCK, SEM_RINV] + out_ct
    port_reader_ct = [CB_CHUNKS, out_page, run_pages, num_banks, group] + in_ct
    sender_ct = [CB_CHUNKS, out_page, run_pages, num_banks, group, G, SEM_GO] + out_ct
    sems = [
        ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=grid_set, initial_value=0)
        for i in range(NUM_SEMS)
    ]
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    # Stage zones (MaybeDeviceZoneScope) stay in the kernels; they compile in for a per-stage breakdown run
    # (AGRMS_ZONES=1). The whole-op timing protocol (eval/ccl_perf.py) builds without them: with every RISC writing
    # stage markers the profiler buffer loses programs.
    zone_defs = [] if os.environ.get("AGRMS_ZONES") == "1" else [("KERNEL_LIB_NO_PERF_ZONES", "1")]
    # Ablation (perf breakdown only; never set in production): AGRMS_ABLATE=xport,stats_rd,stats_c,norm_dm,norm_c
    # stubs that stage's payload and keeps its synchronization (CB handshakes, landing / rinv semaphores).
    if os.environ.get("AGRLO_DIAG") == "1":
        zone_defs = zone_defs + [("AGRLO_DIAG", "1")]
    zone_defs = zone_defs + [
        ("AGRLO_LAG_ROWS", str(_landing_lag_rows())),
        ("AGRLO_TAIL_ROWS", str(_landing_tail_rows())),
        ("AGRLO_CAP_ROWS", str(_landing_cap_rows())),
        ("AGRLO_WMIN", str(_landing_wmin())),
        ("AGRLO_EMIN", str(_landing_emin())),
        ("AGRLO_NOWAIT", os.environ.get("AGRLO_NOWAIT", "0")),
        ("AGRLO_SIG_BYTES", os.environ.get("AGRLO_SIG_BYTES", "1")),
    ]  # distinct program per lag (sweeps)
    zone_defs = zone_defs + [
        (f"AGR_ABL_{a.strip().upper()}", "1") for a in os.environ.get("AGRMS_ABLATE", "").split(",") if a.strip()
    ]

    # worker runtime args (identical on every chip except the chip position p)
    targets = {t: [] for t in range(Mt)}
    for wi, w in enumerate(work):
        for k in range(w["norm_rows"]):
            targets[w["norm_row0"] + k].append((wv[wi].x << 16) | (wv[wi].y << 8) | k)

    grp_of = {}
    for grp in build_groups(tuple(mesh_device.shape), pl.get("cluster_axis", 1)):
        for c in grp:
            grp_of[c] = grp
    mesh_desc = ttnn.MeshProgramDescriptor()
    for coord, ch in chips.items():
        p = ch["p"]
        program = ttnn.ProgramDescriptor()
        program.semaphores = sems
        port_cores = list(ch["ports"].values())
        cbs = list(worker_cbs)
        if port_cores:
            cbs.append(cb(CB_CHUNKS, out_dtype, out_page, 2 * group * run_pages, _merged(port_cores)))
        program.cbs = cbs

        reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        rt_counts = {}
        for (x, y), w in zip(workers, work):
            r_args = [
                x_addr,
                out_addr,
                g_addr,
                p,
                _f32_bits(epsilon),
                counters_addr,
                w["stats_row0"],
                w["n_stats"],
                w["norm_start"],
                w["norm_count"],
                w["norm_rows"],
            ] + [need_per_row] * w["n_stats"]
            w_args = [out_addr, w["n_stats"], w["norm_start"], w["norm_count"]]
            for s in range(w["n_stats"]):
                tl = targets[w["stats_row0"] + s]
                w_args += [len(tl)] + tl
            reader_rt[x][y] = r_args
            compute_rt[x][y] = [w["n_stats"], w["norm_start"], w["norm_count"], w["norm_rows"]]
            writer_rt[x][y] = w_args
            rt_counts[("w", x, y)] = (len(r_args), len(w_args))

        port_reader_rt, sender_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        hub_ports = {"fwd": [], "bwd": []}
        for (d, l), core in ch["ports"].items():
            info = ch["dirs"][d]
            total = _port_chunks(Mt, Wt, num_banks, run_pages, l, num_links)
            cx, cy = core
            port_reader_rt[cx][cy] = [x_addr, Mt, GWt, Wt, p, l, num_links, total]
            pn = node(info["peer"])
            hops = [0, 0, 0, 0]
            hops[info["fdir"]] = info["hops"]
            # link 0 announces my start to the chips in this direction; they send toward me in the other direction
            ready_target = ready_bwd_addr if d == "fwd" else ready_fwd_addr
            args = [out_addr, Mt, GWt, Wt, p, l, num_links, total, int(pn.chip_id), int(pn.mesh_id)] + hops
            args += [int(l == 0), ready_target, hv.x, hv.y, counters_addr, rps, n_stats] + stats_coords
            # landing order: fwd chain E_0 -> E_1 -> ... (E_p waits for E_{p-1}); bwd chain W_1 -> W_2 -> ...
            # (W_p waits for W_{p-1}, whose progress is relayed east by E_{p-1}). Group-local index p, line schedule.
            lag = _landing_lag_rows()
            nxt = grp_of[coord][p + 1] if p + 1 < G else None
            port_xy = lambda c, dd: (lambda v: (v.x << 16) | v.y)(virt(chips[c]["ports"][(dd, l)]))
            cap = _landing_cap_rows()
            wmin = _landing_wmin()
            emin = _landing_emin()
            gate_en = int(lag > 0 and ((d == "fwd" and p >= emin) or (d == "bwd" and p >= wmin)))
            # lead cap: E_p (p <= G-3) may lead E_{p+1} by `cap` rows; E_{p+1}'s progress -> W_{p+1} relay -> E_p
            cap_en = int(lag > 0 and cap > 0 and d == "fwd" and p <= G - 3)
            sig_en = relay_en = up_en = 0
            sig_xy = relay_xy = up_xy = relay_dst = 0
            if lag > 0 and d == "fwd" and nxt is not None and p + 1 <= G - 2 and p + 1 >= emin:
                sig_en, sig_xy = 1, port_xy(nxt, "fwd")
            if lag > 0 and d == "fwd" and p >= 1 and nxt is not None and p + 1 >= wmin:
                relay_en, relay_xy, relay_dst = 1, port_xy(nxt, "bwd"), 0
            if lag > 0 and d == "bwd" and 1 <= p <= G - 2 and p + 1 >= wmin:
                up_en, up_xy = 1, port_xy(coord, "fwd")
            if lag > 0 and cap > 0 and 1 <= p <= G - 2:
                prv = grp_of[coord][p - 1]
                if d == "bwd":  # W_p forwards E_p's progress to E_{p-1}'s cap word
                    relay_en, relay_xy, relay_dst = 1, port_xy(prv, "fwd"), 2
                else:  # E_p reports its progress to its sibling W_p
                    up_en, up_xy = 1, port_xy(coord, "bwd")
            R = _port_rows(Mt, Wt, num_banks, l, num_links)
            # head / tail split (forward chain, G >= 4): E_p (p >= 2) follows the chain leader E_0 (lag rows behind,
            # via the hub) for its first R - tail rows and E_{p-1} for its last `tail` rows
            tail = _landing_tail_rows()
            head_on = lag > 0 and tail > 0 and G >= 4
            head_en = int(head_on and d == "fwd" and p >= 2)
            gate_from = max(0, R - tail) if head_en else 0
            if os.environ.get("AGRLO_NOWAIT") == "1":  # experiment only: signals flow, no row waits
                gate_from = R
            head_sig_en = int(head_on and d == "fwd" and p == 0)
            stride = _landing_stride(Wt, out_page, num_links)
            args += [
                lag,
                R,
                stride,
                gate_en,
                gate_from,
                cap_en,
                max(cap, lag + stride),
                sig_en,
                sig_xy,
                relay_en,
                relay_xy,
                relay_dst,
            ]
            args += [up_en, up_xy, head_en, lag, head_sig_en, COUNTER_WORDS - 1 - l]
            rt_counts[("s", cx, cy)] = len(args)
            args += list(
                ttnn.setup_fabric_connection(
                    mesh_device, node(coord), pn, info["links"][l], program, ttnn.CoreCoord(cx, cy)
                )
            )
            sender_rt[cx][cy] = args
            vc = virt(core)
            hub_ports[d].append((vc.x << 16) | vc.y)

        hub_rt = ttnn.RuntimeArgs()
        hub_rt[hub[0]][hub[1]] = (
            [ready_fwd_addr, (G - 1 - p) if hub_ports["fwd"] else 0, len(hub_ports["fwd"])]
            + hub_ports["fwd"]
            + [ready_bwd_addr, p if hub_ports["bwd"] else 0, len(hub_ports["bwd"])]
            + hub_ports["bwd"]
            + [counters_addr]
            + _hub_head_args(chips, coord, p, G, num_links, Mt, Wt, num_banks, virt, out_page)
        )
        rt_counts[("h",)] = len(hub_rt[hub[0]][hub[1]])
        key = [("AGRMS_ARG_COUNTS", hashlib.sha1(repr(sorted(rt_counts.items())).encode()).hexdigest()[:16])]

        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "all_gather_rms_norm_reader.cpp"),
                source_type=src,
                core_ranges=worker_set,
                compile_time_args=reader_ct,
                runtime_args=reader_rt,
                defines=key + zone_defs,
                config=dm("RISCV_1", NOC0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "all_gather_rms_norm_writer.cpp"),
                source_type=src,
                core_ranges=worker_set,
                compile_time_args=writer_ct,
                runtime_args=writer_rt,
                defines=key + zone_defs,
                config=dm("RISCV_0", NOC1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "all_gather_rms_norm_compute.cpp"),
                source_type=src,
                core_ranges=worker_set,
                compile_time_args=compute_ct,
                runtime_args=compute_rt,
                defines=key + zone_defs,
                config=compute_cfg,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "all_gather_rms_norm_hub.cpp"),
                source_type=src,
                core_ranges=_merged([hub]),
                compile_time_args=[SEM_GO],
                runtime_args=hub_rt,
                defines=key + zone_defs,
                config=dm("RISCV_0", NOC0),
            ),
        ]
        if os.environ.get("AGRLO_DIAG") == "1":
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "all_gather_rms_norm_observer.cpp"),
                    source_type=src,
                    core_ranges=_merged([hub]),
                    compile_time_args=[],
                    runtime_args=_one_rt(hub, [counters_addr, G, p, Mt, rps, n_stats, need_per_row] + stats_coords),
                    defines=key,
                    config=dm("RISCV_1", NOC1),
                )
            )
        if port_cores:
            pset = _merged(port_cores)
            kernels += [
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "all_gather_rms_norm_port_reader.cpp"),
                    source_type=src,
                    core_ranges=pset,
                    compile_time_args=port_reader_ct,
                    runtime_args=port_reader_rt,
                    defines=key + zone_defs,
                    config=dm("RISCV_1", NOC0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "all_gather_rms_norm_port_sender.cpp"),
                    source_type=src,
                    core_ranges=pset,
                    compile_time_args=sender_ct,
                    runtime_args=sender_rt,
                    defines=key + zone_defs,
                    config=dm("RISCV_0", NOC1),
                ),
            ]
        program.kernels = kernels
        r, c = coord
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc
