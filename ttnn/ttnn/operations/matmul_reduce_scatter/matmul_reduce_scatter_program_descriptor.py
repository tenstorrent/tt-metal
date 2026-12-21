# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — plan and MeshProgramDescriptor (one generic_op dispatch per call).

Design: op_design.md. Per chip of a G-chip ring along cluster_axis:

- Matmul grid: the worker grid below logical row 0 (GR x GC cores). Grid rows own bands of M (ceil(Mt / GR) rows),
  grid columns own N: the left half of the columns computes the forward-direction half of each step's owner block,
  the right half the backward one, nb columns per core.
- Rounds: G steps x C chunks. Step t of direction d works on owner block (s - sign_d (1 + t)) mod G (sign +1
  forward, -1 backward): the chip first computes the piece it starts a chain with, its own block last. Chunk c is
  rows [c mb, c mb + mb) of every band.
- Transport strip: logical row 0. One port core per (direction, link), placed by NoC1 hops under its link's Ethernet
  core. Port (d, l) serves the matmul cores of half d in its link's column group: it pulls each finished piece from
  the core's L1 and writes it into the same core's landing slot on the next chip of direction d.

Kernel roles: reader (A row multicast | port gather), writer (W column multicast + finish + arrivals + own-block store
| port fabric sender), compute (matmul rounds + fp32 combine).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
READER = str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp")
WRITER = str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp")
COMPUTE = str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp")

# Circular buffers. cb_finished and cb_land are the FIRST two CBs on every matmul and port core ("staging"), so they
# start at the CB base on every core of every chip: a port reads a matmul core's cb_finished, and the upstream chip's
# port writes into a matmul core's cb_land, by this core's own address of the same CB.
CB_FINISHED = 0
CB_LAND = 1
CB_ACT = 2
CB_WEIGHT = 3
CB_ACC = 4
CB_PORT_CHUNKS = 5

# Knobs (single source of truth; op_design.md "Blocking Model").
MB = 3  # rows per round (block extent along M)
KB_MAX = 16  # K tiles per K-block (largest divisor of Kt not above this)
D_FIN = 2  # finished pieces a matmul core can hold ahead of its port (step-0 pieces; later ones finish in cb_land)
A_DEPTH = 3  # A blocks in flight per core: computed, multicast, read ahead
PORT_GROUP = 4  # chunks per port batch; cb_port_chunks holds 2 batches
MAILBOX_STRIDE = 16  # bytes per matmul core in a port's mailbox
MAILBOX_WORDS = 128  # uint32 words per core in the mailbox tensor (MAILBOX_STRIDE * 32 cores)
W_SENDER_OFFSET = 4  # W multicast sender of grid column j: grid row (j + offset) mod GR (off the A senders' diagonal)
FWD, BWD = 0, 1
TILE = 32

_BH_ETH_TRANSLATED_X0 = 20


# ----------------------------------------------------------------------------------------------------------------------
# Placement helpers (adapted from examples/fabric_all_gather: Ethernet core lists from the cluster descriptor, NoC1-hop
# nearest worker). The Ethernet channel of a connection is the first runtime arg setup_fabric_connection returns, so
# no device probe is needed.
# ----------------------------------------------------------------------------------------------------------------------
_ETH_MAP_CACHE = {}
_NOC_GRID_CACHE = {}


def _arch_yaml(mesh_device):
    return {"BLACKHOLE": "blackhole_140_arch.yaml", "WORMHOLE_B0": "wormhole_b0_80_arch.yaml"}[
        str(mesh_device.arch()).split(".")[-1]
    ]


def _eth_physical_lists(mesh_device):
    """{asic unique id: ([physical (x, y) of Ethernet channel i], translated, translated->physical tensix x)}."""
    key = id(mesh_device)
    if key in _ETH_MAP_CACHE:
        return _ETH_MAP_CACHE[key][1]
    import yaml

    desc = yaml.safe_load(open(ttnn.cluster.serialize_cluster_descriptor()))
    root = os.environ.get("TT_METAL_HOME", os.getcwd())
    soc = yaml.safe_load(open(os.path.join(root, "tt_metal", "soc_descriptors", _arch_yaml(mesh_device))))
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
    _ETH_MAP_CACHE[key] = (mesh_device, lists)
    return lists


def _noc_grid(mesh_device):
    key = id(mesh_device)
    if key not in _NOC_GRID_CACHE:
        import yaml

        root = os.environ.get("TT_METAL_HOME", os.getcwd())
        grid = yaml.safe_load(open(os.path.join(root, "tt_metal", "soc_descriptors", _arch_yaml(mesh_device))))["grid"]
        _NOC_GRID_CACHE[key] = (mesh_device, (int(grid["x_size"]), int(grid["y_size"])))
    return _NOC_GRID_CACHE[key][1]


def _chip_maps(mesh_device, coord):
    node = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    uid = int(ttnn.cluster.get_chip_unique_id_from_fabric_node_id(mesh_device, int(node.mesh_id), int(node.chip_id)))
    return _eth_physical_lists(mesh_device).get(uid, (None, False, {}))


def _eth_xy(mesh_device, coord, peer, link):
    """Physical NoC (x, y) of the Ethernet core serving `link` from `coord` to `peer`."""
    me = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    other = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*peer))
    scratch = ttnn.ProgramDescriptor()
    channel = int(list(ttnn.setup_fabric_connection(mesh_device, me, other, link, scratch, ttnn.CoreCoord(0, 0)))[0])
    eth_list, translated, _ = _chip_maps(mesh_device, coord)
    if eth_list is not None and channel < len(eth_list):
        return eth_list[channel]
    return (_BH_ETH_TRANSLATED_X0 + channel, 1)


def _worker_nearest_noc1(mesh_device, coord, eth_xy, taken, allowed):
    """Logical worker core (from `allowed`, not taken) with the fewest NoC1 hops (-Y then -X, wrapping) to the
    Ethernet core at physical eth_xy; ties to the lower row, then the lower column."""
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


# ----------------------------------------------------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------------------------------------------------
_PLAN_CACHE = {}


def _largest_divisor_at_most(n, cap):
    return max(d for d in range(1, min(n, cap) + 1) if n % d == 0)


def plan(mesh_device, a_shape, w_shape, *, cluster_axis, num_links):
    """Geometry, schedule and placement for every chip of the mesh (cached per mesh, shapes, links)."""
    key = (id(mesh_device), tuple(a_shape), tuple(w_shape), cluster_axis, num_links)
    if key in _PLAN_CACHE:
        return _PLAN_CACHE[key][1]
    rows, cols = tuple(mesh_device.shape)
    G = (rows, cols)[cluster_axis]
    Mt, Kt, Nt = a_shape[-2] // TILE, a_shape[-1] // TILE, w_shape[-1] // TILE
    grid = mesh_device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    GR, GC = gy - 1, gx  # matmul grid: logical rows 1..gy-1
    if GC % 2 or GR < 1:
        raise ValueError(f"matmul_reduce_scatter: a {gx}x{gy} worker grid cannot be split into two direction halves")
    half_cols = GC // 2
    block_w = Nt // G
    if block_w % 2:
        raise ValueError(f"matmul_reduce_scatter: the owner block ({block_w} tiles wide) does not split into two halves")
    half_w = block_w // 2
    if half_w % half_cols:
        raise ValueError(
            f"matmul_reduce_scatter: a half block of {half_w} tiles does not divide over {half_cols} grid columns"
        )
    nb = half_w // half_cols
    if nb > 4:
        raise ValueError(f"matmul_reduce_scatter: {nb} columns per core exceed the fp32 DEST subblock (4)")
    if half_cols % num_links:
        raise ValueError(f"matmul_reduce_scatter: {half_cols} columns per half do not split over {num_links} links")
    cols_per_link = half_cols // num_links
    band = math.ceil(Mt / GR)
    mb = min(MB, band)
    C = math.ceil(band / mb)
    kb = _largest_divisor_at_most(Kt, KB_MAX)
    # A row blocks of the row-major rounds: whole W K-blocks, dividing both Kt and the head's mb x kb block (CB wrap)
    ka = max(d for d in range(kb, mb * kb + 1, kb) if Kt % d == 0 and (mb * kb) % d == 0)
    if ka != mb * kb:  # the reader's read-ahead keeps one block size: cb_act slot j mod A_DEPTH
        raise ValueError(f"matmul_reduce_scatter: K ({Kt} tiles) has no A row block of mb x kb = {mb * kb} tiles")

    groups = [[(r, c) for c in range(cols)] for r in range(rows)] if cluster_axis == 1 else [
        [(r, c) for r in range(rows)] for c in range(cols)
    ]
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    row0 = {(x, 0) for x in range(gx)}
    chips = {}
    for grp in groups:
        for s, coord in enumerate(grp):
            nxt, prv = grp[(s + 1) % G], grp[(s - 1) % G]
            for d, peer in ((FWD, nxt), (BWD, prv)):
                links = list(ttnn.get_forwarding_link_indices(mesh_device, node(coord), node(peer)))
                if len(links) < num_links:
                    raise ValueError(
                        f"matmul_reduce_scatter: {coord} -> {peer} has {len(links)} usable link(s), {num_links} "
                        f"requested (fabric={ttnn.get_fabric_config(mesh_device)})"
                    )
            ports, taken = {}, set()
            for d, peer in ((FWD, nxt), (BWD, prv)):
                links = list(ttnn.get_forwarding_link_indices(mesh_device, node(coord), node(peer)))
                for l in range(num_links):
                    exy = _eth_xy(mesh_device, coord, peer, links[l])
                    core = _worker_nearest_noc1(mesh_device, coord, exy, taken, row0)
                    if core is None:
                        raise ValueError("matmul_reduce_scatter: logical row 0 has too few cores for the ports")
                    taken.add(core)
                    ports[(d, l)] = dict(core=core, link=links[l], peer=peer)
            chips[coord] = dict(s=s, next=nxt, prev=prv, ports=ports)
    p = dict(
        G=G, Mt=Mt, Kt=Kt, Nt=Nt, gx=gx, gy=gy, GR=GR, GC=GC, half_cols=half_cols, block_w=block_w, half_w=half_w,
        nb=nb, cols_per_link=cols_per_link, band=band, mb=mb, C=C, kb=kb, ka=ka, num_k_blocks=Kt // kb, L=num_links,
        chips=chips,
    )
    _PLAN_CACHE[key] = (mesh_device, p)
    return p


def owner(s, d, t, G):
    """Owner block of step t, direction d, on ring position s: the chain start first, the own block last."""
    sign = 1 if d == FWD else -1
    return (s - sign * (1 + t)) % G


def l1_footprint(p, a_tile_bytes, w_tile_bytes, out_tile_bytes):
    """Bytes of CBs on a matmul core and on a port core (op_design.md L1 ledger)."""
    piece = p["mb"] * p["nb"]
    staging = out_tile_bytes * (D_FIN + (p["G"] - 1) * p["C"]) * piece
    matmul = (staging + a_tile_bytes * A_DEPTH * p["mb"] * p["kb"] + 2 * w_tile_bytes * p["Kt"] * p["nb"]
              + 4096 * piece)
    port = staging + 2 * PORT_GROUP * (ttnn.get_tt_fabric_max_payload_size_bytes() // out_tile_bytes) * out_tile_bytes
    return matmul, port


# ----------------------------------------------------------------------------------------------------------------------
# Descriptor
# ----------------------------------------------------------------------------------------------------------------------
def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in sorted(cores)])


def _cb(index, num_pages, page_size, dtype, cores):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_size,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


_ABLATIONS = {  # MRS_ABLATE flag -> kernel defines (perf breakdown only: stub a payload, keep every handshake)
    "MM": [("SKIP_COMPUTE", "1")],  # matmul LLK call (matmul_block helper switch)
    "COMBINE": [("CKL_ELTWISE_CHAIN_SKIP_COMPUTE", "1")],  # the fp32 add / copy math (eltwise chain switch)
    "ADRAM": [("MRS_ABL_ADRAM", "1")],  # A DRAM reads
    "AMC": [("MRS_ABL_AMC", "1")],  # A multicast payload (one NoC word)
    "WDRAM": [("MRS_ABL_WDRAM", "1")],  # W DRAM reads
    "WMC": [("MRS_ABL_WMC", "1")],  # W multicast payload (one NoC word)
    "STORE": [("MRS_ABL_STORE", "1")],  # own-block DRAM writes
    "XPAY": [("MRS_ABL_XPAY", "1")],  # port pull + fabric payload (packets, headers, increments stay)
    "NOPEER": [("MRS_ABL_NOPEER", "1")],  # the whole cross-chip exchange (fence, sends, arrival waits)
}


def _zone_defines():
    """Stage zones (MaybeDeviceZoneScope in the kernels) are compiled in only for a stage breakdown (host env
    MRS_STAGE_ZONES=1); ablation stubs only for an ablation run (host env MRS_ABLATE=<flag>,<flag>, _ABLATIONS)."""
    defines = [("MRS_STAGE_ZONES", "1")] if os.environ.get("MRS_STAGE_ZONES") == "1" else []
    for flag in filter(None, os.environ.get("MRS_ABLATE", "").split(",")):
        defines += _ABLATIONS[flag.strip().upper()]
    return defines


def create_mesh_program_descriptor(
    mesh_device, a, w, out, p, *, arrival_addr, ready_addr, mailbox_addr, math_fidelity
):
    G, Mt, Nt, Kt = p["G"], p["Mt"], p["Nt"], p["Kt"]
    gx, GR, GC, half_cols = p["gx"], p["GR"], p["GC"], p["half_cols"]
    mb, nb, kb, C, nkb = p["mb"], p["nb"], p["kb"], p["C"], p["num_k_blocks"]
    a_tb, w_tb, o_tb = int(a.buffer_aligned_page_size()), int(w.buffer_aligned_page_size()), int(
        out.buffer_aligned_page_size()
    )
    piece = mb * nb
    chunk_max = max(1, ttnn.get_tt_fabric_max_payload_size_bytes() // o_tb)
    a_addr, w_addr, out_addr = int(a.buffer_address()), int(w.buffer_address()), int(out.buffer_address())
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    virt = lambda xy: mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(*xy))
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    dm = lambda risc, noc: ttnn.DataMovementConfigDescriptor(
        processor=getattr(ttnn.DataMovementProcessor, risc), noc=getattr(ttnn.NOC, noc)
    )
    mm_cores = [(x, 1 + g) for g in range(GR) for x in range(GC)]
    mm_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(GC - 1, GR))])
    max_cores_per_port = p["cols_per_link"] * GR
    if max_cores_per_port * MAILBOX_STRIDE > MAILBOX_WORDS * 4:
        raise ValueError("matmul_reduce_scatter: the mailbox shard is too small for the cores of one port")

    def band_of(g):
        start = g * p["band"]
        return start, max(0, min(p["band"], Mt - start))

    def port_of(x):
        d = FWD if x < half_cols else BWD
        xl = x % half_cols
        return d, xl // p["cols_per_link"], xl

    def cores_of_port(d, l):
        xs = [d * half_cols + l * p["cols_per_link"] + i for i in range(p["cols_per_link"])]
        return [(x, 1 + g) for g in range(GR) for x in xs]  # band-major: the order rows finish in

    # Multicast channels (shared by every chip's program): A along grid rows, W down grid columns, both staggered.
    mc_a = ttnn.Mcast(
        mesh_device,
        ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=True),
        mm_crs,
        GC,
        ttnn.McastFixedSenderConfig(sender_index=0, placement=ttnn.McastSenderPlacement.Staggered),
        ttnn.McastCoreOrder.RowMajor,
    )
    mc_w = ttnn.Mcast(
        mesh_device,
        ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake=True),
        mm_crs,
        GR,
        ttnn.McastFixedSenderConfig(sender_index=W_SENDER_OFFSET % GR, placement=ttnn.McastSenderPlacement.Staggered),
        ttnn.McastCoreOrder.ColumnMajor,
    )

    mesh_desc = ttnn.MeshProgramDescriptor()
    for coord, ch in p["chips"].items():
        s = ch["s"]
        ports = ch["ports"]
        port_cores = [pt["core"] for pt in ports.values()]
        staging_crs = _crs(mm_cores + port_cores)
        port_crs = _crs(port_cores)
        k_of = {}
        for (d, l), pt in ports.items():
            for k, xy in enumerate(cores_of_port(d, l)):
                k_of[xy] = (k, pt["core"])

        # ---- runtime args ----
        reader_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for x, y in mm_cores:
            start, rows_valid = band_of(y - 1)
            d, l, xl = port_of(x)
            k, port_core = k_of[(x, y)]
            pv = virt(port_core)
            reader_rt[x][y] = [a_addr, start, rows_valid]
            w_cols = [owner(s, d, t, G) * p["block_w"] + d * p["half_w"] + xl * nb for t in range(G)]
            writer_rt[x][y] = [
                w_addr,
                out_addr,
                start,
                rows_valid,
                d * p["half_w"] + xl * nb,
                arrival_addr,
                pv.x | (pv.y << 8),
                mailbox_addr + k * MAILBOX_STRIDE,
            ] + w_cols

        # ---- kernels ----
        mm_reader = ttnn.KernelDescriptor(
            kernel_source=READER,
            core_ranges=mm_crs,
            compile_time_args=[CB_ACT, mb, kb, Kt, nkb, C, G, a_tb, p["ka"], A_DEPTH] + a_ct,
            runtime_args=reader_rt,
            defines=_zone_defines(),
            config=dm("RISCV_1", "NOC_0"),
        )
        mm_writer = ttnn.KernelDescriptor(
            kernel_source=WRITER,
            core_ranges=mm_crs,
            compile_time_args=[CB_WEIGHT, CB_LAND, CB_FINISHED, mb, nb, kb, nkb, C, G, D_FIN, w_tb, o_tb, Nt,
                               p["block_w"], 0] + w_ct + o_ct,  # [14] = consumed semaphore id, set below
            runtime_args=writer_rt,
            defines=_zone_defines(),
            config=dm("RISCV_0", "NOC_1"),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=COMPUTE,
            core_ranges=mm_crs,
            compile_time_args=[CB_ACT, CB_WEIGHT, CB_ACC, CB_LAND, CB_FINISHED, mb, nb, kb, nkb, C, G, p["ka"]],
            runtime_args=[],
            # the matmul's row MOP (api/compute/matmul.h) exists on Blackhole only; elsewhere the per-tile MOP
            defines=_zone_defines() + ([("MRS_ROW_MOP", "1")] if "BLACKHOLE" in str(mesh_device.arch()) else []),
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=math_fidelity,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
                math_approx_mode=False,
            ),
        )
        descriptor = ttnn.ProgramDescriptor()
        mc_a.attach(descriptor, "a", [mm_reader], 0)
        mc_w.attach(descriptor, "w", [mm_writer], mc_a.next_semaphore_id())
        consumed_id = mc_w.next_semaphore_id()
        ct = list(mm_writer.compile_time_args)
        ct[14] = consumed_id
        mm_writer.compile_time_args = ct
        descriptor.semaphores = list(descriptor.semaphores) + [
            ttnn.SemaphoreDescriptor(id=consumed_id, core_type=ttnn.CoreType.WORKER, core_ranges=mm_crs, initial_value=0)
        ]

        port_reader_rt, port_sender_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (d, l), pt in ports.items():
            x, y = pt["core"]
            served = cores_of_port(d, l)
            cores_args = []
            for k, xy in enumerate(served):
                v = virt(xy)
                cores_args += [v.x | (v.y << 8) | (k << 16), band_of(xy[1] - 1)[1]]
            port_reader_rt[x][y] = [consumed_id, mailbox_addr, len(served)] + cores_args
            peer = pt["peer"]
            # the port on the destination chip that sends into this chip: same link, opposite direction
            peer_port = virt(p["chips"][peer]["ports"][(1 - d, l)]["core"])
            dst = node(peer)
            head = [ready_addr, peer_port.x, peer_port.y, int(dst.mesh_id), int(dst.chip_id), arrival_addr,
                    len(served)] + cores_args
            # fabric connection args go last; the setup adds the connection's semaphores on the port core
            conn = list(ttnn.setup_fabric_connection(mesh_device, node(coord), dst, pt["link"], descriptor,
                                                     ttnn.CoreCoord(x, y)))
            port_sender_rt[x][y] = head + conn

        port_key = [("MRS_PORT", "1")] + _zone_defines()
        port_reader = ttnn.KernelDescriptor(
            kernel_source=READER,
            core_ranges=port_crs,
            compile_time_args=[CB_PORT_CHUNKS, CB_FINISHED, piece, D_FIN, o_tb, chunk_max, PORT_GROUP, MAILBOX_STRIDE,
                               max_cores_per_port, C, G, mb, nb, CB_LAND],
            runtime_args=port_reader_rt,
            defines=port_key,
            config=dm("RISCV_1", "NOC_0"),
        )
        port_sender = ttnn.KernelDescriptor(
            kernel_source=WRITER,
            core_ranges=port_crs,
            compile_time_args=[CB_PORT_CHUNKS, CB_LAND, piece, o_tb, chunk_max, PORT_GROUP, max_cores_per_port, C, G,
                               mb, nb],
            runtime_args=port_sender_rt,
            defines=port_key,
            config=dm("RISCV_0", "NOC_1"),
        )
        descriptor.kernels = [mm_reader, mm_writer, compute, port_reader, port_sender]
        descriptor.cbs = [
            _cb(CB_FINISHED, D_FIN * piece, o_tb, ttnn.bfloat16, staging_crs),
            _cb(CB_LAND, (G - 1) * C * piece, o_tb, ttnn.bfloat16, staging_crs),
            _cb(CB_ACT, A_DEPTH * mb * kb, a_tb, a.dtype, mm_crs),
            _cb(CB_WEIGHT, 2 * Kt * nb, w_tb, w.dtype, mm_crs),  # two steps: step t + 1 streams during step t
            _cb(CB_ACC, piece, 4096, ttnn.float32, mm_crs),  # round 0 (the head) only
            _cb(CB_PORT_CHUNKS, 2 * PORT_GROUP, chunk_max * o_tb, ttnn.bfloat16, port_crs),
        ]
        r, c = coord
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = descriptor
    return mesh_desc
