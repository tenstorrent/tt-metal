# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter: the mesh program (one ProgramDescriptor per chip, one generic_op dispatch).

Per chip p of a ring of G along cluster_axis (design: op_design.md):
  * matmul cores: WN column-workers x R grid rows (<= 110). Core (w, y) owns A rows y MC .. (resident, multicast
    once along the row) and, at step t, the frame columns f = (w - t B) mod WN + i WN of a B-column frame (East
    half: cols 0..H-1 of owner (p - 1 - t) mod G; West half: cols H..B-1 of owner (p + 1 + t) mod G). W columns
    stream per K-block down each grid column (multicast). Step 0's block goes out bf16; steps 1..G-1 add the
    neighbour's landed partial in fp32 DEST; step G-1 is the chip's own output block.
  * port cores (one per direction and link, last grid column rows 0 .. 2L-1): pull each core's East / West run of
    the step from its L1 (NoC1) as soon as that core has packed the step (its field of the port's step counters),
    packed back to back in readiness order, and send the step's runs as full fabric packets (NoC0; a packet
    spanning runs is one scatter write) into the landing slots of the next column-workers (w + B mod WN) on the
    neighbour chip, then one flushed increment to that chip's notifier. A ready fence at entry keeps a chip from
    writing into a neighbour that has not started the same call.
  * notifier cores (one per incoming direction and link, last grid column rows 2L .. 4L-1): when a step has landed
    (the router issues the flushed increment only after every earlier write is acknowledged), increment the arrival
    counter of each matmul core of the link's rows (one posted NoC1 atomic per core).
"""

from __future__ import annotations

import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
READER = str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp")
COMPUTE = str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp")
WRITER = str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp")
NOTIFIER = str(KERNEL_DIR / "matmul_reduce_scatter_notifier.cpp")
PACK_PACKETS = 8  # cb_stage holds this many full fabric packets of runs packed back to back

CB_A, CB_W, _CB_UNUSED, CB_PARTIAL, CB_SEND, CB_LANDING, CB_OUT, CB_STAGE, CB_ORDER = range(9)  # 2: was the spill CB
MAX_MATMUL_CORES = 110  # di/dt limit for matmul work on Blackhole
KB_MAX = 32  # K tiles per window (cb_w holds two windows)
STAGE_BATCH = 4  # port reader: runs per read barrier (kernel constant); cb_stage holds 2 batches
TILE = 32
STEP_SEM = 8  # first program semaphore id of a port's step counters; above the Mcast channels' ids (checked)
NUM_SEMAPHORES = 16  # program semaphores per core (tt::tt_metal::NUM_SEMAPHORES)
# Stage zones (kernels/mrs_schedule.hpp): compiled in with TT_MRS_ZONES=1, for per-stage breakdowns.
ZONE_DEFINES = [("MRS_ZONES", "1")] if os.environ.get("TT_MRS_ZONES") == "1" else []
# Debug aid: TT_MRS_SALT=<anything> changes every kernel's hash, forcing a fresh JIT compile (first-call races).
if os.environ.get("TT_MRS_SALT"):
    ZONE_DEFINES = ZONE_DEFINES + [("MRS_SALT", os.environ["TT_MRS_SALT"])]
# Breakdown aid: TT_MRS_ABLATE=mm,add,wread,wmc,aread,amc,gather,send,out stubs those stages' payloads and keeps their
# synchronization (kernels/mrs_schedule.hpp). Wrong output by design: perf breakdowns only.
ZONE_DEFINES = ZONE_DEFINES + [
    (f"MRS_ABLATE_{x.strip().upper()}", "1") for x in os.environ.get("TT_MRS_ABLATE", "").split(",") if x.strip()
]


# ----------------------------------------------------------------------------------------------------------------
# Schedule (host twin of kernels/mrs_schedule.hpp)
# ----------------------------------------------------------------------------------------------------------------


def step_cols(w, t, B, H, WN):
    """(first frame col, cols, East cols) of column-worker w at step t (whole columns, no split)."""
    r = (w - t * B) % WN
    n = -(-(B - r) // WN) if r < B else 0
    e = -(-(H - r) // WN) if r < H else 0
    return r, n, e


def step_block(w, t, B, H, WN, MC, split):
    """(whole cols, East cols, half-column rows) of worker w at step t; split = (K, LO) or None (kernels:
    mrs::step_cols with MRS_SPLIT_K / _LO / _HI). The x = B mod WN workers r < x keep rows [0, LO) of their extra col
    q WN + r, worker r + K takes rows [LO, MC)."""
    r, n, e = step_cols(w, t, B, H, WN)
    if split:
        k, lo = split
        q, x = divmod(B, WN)
        if r < x:
            return n - 1, e, lo
        if k <= r < k + x:
            return n, e, MC - lo
    return n, e, 0


def step_tiles(w, t, B, H, WN, MC, split):
    n, _, hn = step_block(w, t, B, H, WN, MC, split)
    return MC * n + hn


def _split_plan(B, WN, MC, G):
    """(K, LO) of the balanced extra columns, or None (whole columns). B = q WN + x: the x workers r < x hold one more
    column than the rest at every step. Split each extra column's MC rows into [0, LO) (stays on r) and [LO, MC) (on
    worker r + K, K >= x so a helper is never an extra-column worker). K is the smallest that lowers the busiest
    worker's tiles over the call; none: no split (MC = 1, x = 0, q = 0, or no K helps)."""
    q, x = divmod(B, WN)
    if MC < 2 or x == 0 or q == 0:
        return None
    lo = MC // 2
    H = B // 2

    def busiest(split):
        return max(sum(step_tiles(w, t, B, H, WN, MC, split) for t in range(G)) for w in range(WN))

    base, best = busiest(None), None
    for k in range(x, WN - x + 1):
        m = busiest((k, lo))
        if m < base and (best is None or m < best[0]):
            best = (m, k)
    return (best[1], lo) if best else None


def _kb(Kt):
    return max(d for d in range(1, min(Kt, KB_MAX) + 1) if Kt % d == 0)


def _step0_unit_cols(nmax):
    """Columns per W unit of step 0's windows: the largest divisor of NMAX that leaves at least two units (1 if none)."""
    return max(d for d in range(1, max(1, nmax // 2) + 1) if nmax % d == 0)


class Geometry:
    """Everything the kernels' compile-time schedule needs, from the shapes and the live grid."""

    def __init__(self, mesh_device, a_shape, w_shape, G, num_links):
        grid = mesh_device.compute_with_storage_grid_size()
        self.gx, self.gy = int(grid.x), int(grid.y)
        self.Mt, self.Kt, self.Nt = a_shape[-2] // TILE, a_shape[-1] // TILE, w_shape[-1] // TILE
        self.G, self.L = G, num_links
        self.B = self.Nt // G
        self.H = self.B // 2
        self.ROWS = self.gy
        self.MC = -(-self.Mt // self.ROWS)
        self.R = -(-self.Mt // self.MC)  # grid rows used
        self.WN = min(self.gx - 1, MAX_MATMUL_CORES // self.R)
        if self.Mt % self.MC or self.WN < 1 or 4 * num_links > self.gy:
            raise ValueError(
                f"matmul_reduce_scatter: no plan for Mt={self.Mt} on a {self.gx}x{self.gy} grid with {num_links} links"
            )
        self.KB = _kb(self.Kt)
        self.NMAX = -(-self.B // self.WN)
        self.G0 = _step0_unit_cols(self.NMAX)  # step 0's W windows come as KB x G0 units (kernels: MRS_G0)
        self.split = _split_plan(self.B, self.WN, self.MC, G)  # balanced extra columns (Perf 2)
        blocks = [step_block(w, t, self.B, self.H, self.WN, self.MC, self.split) for w in range(self.WN) for t in range(G)]
        self.SLOT = max(max(self.MC * e, self.MC * (n - e) + hn) for n, e, hn in blocks)  # longest run
        # send / landing slots of the whole call (no slot is reused within a call)
        per_core = [sum(step_tiles(w, t, self.B, self.H, self.WN, self.MC, self.split) for t in range(G - 1))
                    for w in range(self.WN)]
        self.SLOTS_TILES = max(per_core)
        # W columns per step never exceed NMAX: a helper of a split column has q whole columns + the half
        assert all(n + (1 if hn else 0) <= self.NMAX for n, _, hn in blocks)
        k, lo = self.split or (0, 0)
        self.SPLIT_DEFINES = [("MRS_SPLIT_K", str(k)), ("MRS_SPLIT_LO", str(lo)), ("MRS_SPLIT_HI", str(self.MC - lo))] \
            if self.split else []
        self.BLOCK_TILES = self.MC * self.NMAX
        self.port_col = self.gx - 1
        # Last grid column: the 2L ports in rows 0 .. 2L-1, the 2L arrival notifiers in rows 2L .. 4L-1.
        self.notifier_row0 = 2 * num_links
        # A port's step counters: core i of a link (i = (row - first row) WN + w) owns a field of FB bits in word
        # i // per (program semaphore STEP_SEM + i // per). A field counts the steps (<= G - 1) the core has packed
        # that have a run the port's way, so it never carries into the next field.
        self.FB = max(1, (G - 1).bit_length())
        self.per = 32 // self.FB
        rows_per_link = max(hi - lo for lo, hi in (self.link_rows(l) for l in range(num_links)))
        self.nsems = -(-(rows_per_link * self.WN) // self.per)
        if STEP_SEM + self.nsems > NUM_SEMAPHORES:
            raise ValueError(
                f"matmul_reduce_scatter: {rows_per_link * self.WN} cores per link need {self.nsems} step-counter words "
                f"({self.FB} bits a core), more than the {NUM_SEMAPHORES - STEP_SEM} free program semaphores"
            )

    def link_rows(self, l):
        """Grid rows whose runs go over link l."""
        per = -(-self.R // self.L)
        return l * per, min(self.R, (l + 1) * per)

    def port_core(self, d, l):
        return ttnn.CoreCoord(self.port_col, d * self.L + l)

    def notifier_core(self, d, l):
        """The core that fans out the arrival of the runs coming in from direction d over link l (idle col-11 cores)."""
        return ttnn.CoreCoord(self.port_col, self.notifier_row0 + d * self.L + l)

    def l1_bytes(self):
        """Per matmul core (the L1 ledger in op_design.md)."""
        return (
            2048 * self.MC * self.Kt
            + 1088 * 2 * self.KB * self.NMAX
            + 4096 * self.BLOCK_TILES
            + 2048 * (2 * self.SLOTS_TILES + self.BLOCK_TILES)
        )


# ----------------------------------------------------------------------------------------------------------------
# Ring plan: neighbours, links, fabric nodes (cached per mesh)
# ----------------------------------------------------------------------------------------------------------------

_PLAN_CACHE, _SEM_CACHE = {}, {}
RING_CONFIGS = (
    ttnn.FabricConfig.FABRIC_2D_TORUS_X,
    ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
    ttnn.FabricConfig.FABRIC_1D_RING,
)


def usable_links(mesh_device, cluster_axis):
    """Fewest links any ring hop along cluster_axis offers under the live fabric config (0: a hop has no route)."""
    rows, cols = tuple(mesh_device.shape)
    G = (rows, cols)[cluster_axis]
    node = lambda rc: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*rc))
    fewest = None
    for r in range(rows if cluster_axis == 1 else 1):
        for c in range(cols if cluster_axis == 0 else 1):
            for p in range(G):
                me = (r, p) if cluster_axis == 1 else (p, c)
                for step in (1, -1):
                    q = (p + step) % G
                    peer = (r, q) if cluster_axis == 1 else (q, c)
                    n = len(ttnn.get_forwarding_link_indices(mesh_device, node(me), node(peer)))
                    fewest = n if fewest is None else min(fewest, n)
    return fewest or 0


def ring_plan(mesh_device, cluster_axis, num_links):
    """{coord: dict(p, G, next, prev, links={d: [link idx]})}; raises ValueError when the ring cannot be run."""
    key = (id(mesh_device), cluster_axis, num_links)
    if key in _PLAN_CACHE:
        return _PLAN_CACHE[key][1]
    if ttnn.get_fabric_config() not in RING_CONFIGS:
        raise ValueError(
            f"matmul_reduce_scatter: topology=Ring needs a fabric config that wraps cluster_axis {cluster_axis} "
            f"(got {ttnn.get_fabric_config()})"
        )
    rows, cols = tuple(mesh_device.shape)
    G = (rows, cols)[cluster_axis]
    node = lambda rc: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*rc))
    chips = {}
    for r in range(rows):
        for c in range(cols):
            p = c if cluster_axis == 1 else r
            at = (lambda q: (r, q % G)) if cluster_axis == 1 else (lambda q: (q % G, c))
            nxt, prv = at(p + 1), at(p - 1)
            links = {}
            for d, peer in ((0, nxt), (1, prv)):
                found = list(ttnn.get_forwarding_link_indices(mesh_device, node((r, c)), node(peer)))
                if len(found) < num_links:
                    raise ValueError(
                        f"matmul_reduce_scatter: hop {(r, c)} -> {peer} has {len(found)} usable link(s), "
                        f"{num_links} requested (fabric {ttnn.get_fabric_config()})"
                    )
                links[d] = found[:num_links]
            chips[(r, c)] = dict(p=p, G=G, next=nxt, prev=prv, links=links)
    _PLAN_CACHE[key] = (mesh_device, chips)
    return chips


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def global_semaphores(mesh_device, geo):
    """(East arrival and West arrival on the matmul cores, ready on the port cores, notify on the notifier cores),
    created once per mesh and grid (a blocking write each, so every chip holds 0 before any increment can arrive; no
    host synchronize)."""
    key = (id(mesh_device), geo.WN, geo.R, geo.port_col, geo.L)
    if key not in _SEM_CACHE:
        mm = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(geo.WN - 1, geo.R - 1))])
        ports = _crs([geo.port_core(d, l) for d in range(2) for l in range(geo.L)])
        notifiers = _crs([geo.notifier_core(d, l) for d in range(2) for l in range(geo.L)])
        sems = (
            ttnn.create_global_semaphore(mesh_device, mm, 0),
            ttnn.create_global_semaphore(mesh_device, mm, 0),
            ttnn.create_global_semaphore(mesh_device, ports, 0),
            ttnn.create_global_semaphore(mesh_device, notifiers, 0),
        )
        _SEM_CACHE[key] = (mesh_device, sems)
    return tuple(int(ttnn.get_global_semaphore_address(s)) for s in _SEM_CACHE[key][1])


# ----------------------------------------------------------------------------------------------------------------
# Program
# ----------------------------------------------------------------------------------------------------------------


def _cb(index, dtype, page, pages, cores):
    return ttnn.CBDescriptor(
        total_size=page * pages,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


def _dm(risc, noc):
    return ttnn.DataMovementConfigDescriptor(processor=getattr(ttnn.DataMovementProcessor, risc), noc=noc)


def create_mesh_program_descriptor(mesh_device, a, w, out, geo, chips, compute_config, sems):
    arrival_e, arrival_w, ready_addr, notify_addr = sems
    # Transport (Perf 1, measured on the 1x4 Galaxy ring): the port gather runs on NoC1 and the fabric sender on NoC0,
    # so each port's traffic stays on its own grid row (with all four senders on NoC1 they shared one column segment
    # to the Ethernet row); runs go out as full packets with no per-packet increment, and one flushed increment per
    # step to the receiving chip's notifier, which fans the arrival out with one posted NoC1 atomic per core (a NoC0
    # multicast fan-out competed with the W column multicasts and made the op ~20 us slower). Perf 2 (xport_early_gather):
    # the gather takes each core's run as soon as that core has packed the step (per-core fields in the port's step
    # counters) instead of after the whole link, so the link starts on a step with its first ready core; the sender
    # follows the gather's order table (cb_order).
    port_defines = [("MRS_PORT", "1"), *ZONE_DEFINES, *geo.SPLIT_DEFINES]
    pkt = max(1, min(7, int(ttnn.get_tt_fabric_max_payload_size_bytes()) // int(out.buffer_aligned_page_size())))
    cap = PACK_PACKETS * pkt
    ocap = -(-(cap + 1) // 8) * 8  # order-table words: more than the runs cb_stage can hold (>= 1 tile each)
    G, B, H, WN, R, MC, L = geo.G, geo.B, geo.H, geo.WN, geo.R, geo.MC, geo.L
    a_addr, w_addr, out_addr = int(a.buffer_address()), int(w.buffer_address()), int(out.buffer_address())
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    out_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    a_page, w_page = int(a.buffer_aligned_page_size()), int(w.buffer_aligned_page_size())
    out_page = int(out.buffer_aligned_page_size())
    fp32_page = 4096

    virt = mesh_device.worker_core_from_logical_core
    vx = [int(virt(ttnn.CoreCoord(x, 0)).x) for x in range(WN)]
    vy = [int(virt(ttnn.CoreCoord(0, y)).y) for y in range(geo.ROWS)]
    node = lambda rc: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*rc))

    mm_cores = [ttnn.CoreCoord(x, y) for y in range(R) for x in range(WN)]
    mm_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(WN - 1, R - 1))])
    ports = {(d, l): geo.port_core(d, l) for d in range(2) for l in range(L)}
    port_crs = _crs(list(ports.values()))
    mm_and_ports = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(WN - 1, R - 1))] + [ttnn.CoreRange(c, c) for c in ports.values()]
    )
    link_of_row = {y: l for l in range(L) for y in range(*geo.link_rows(l))}

    mm_defines = ZONE_DEFINES + [("MRS_G0", str(geo.G0))] + geo.SPLIT_DEFINES
    mesh_desc = ttnn.MeshProgramDescriptor()
    for coord, ch in chips.items():
        s = ch["p"]
        program = ttnn.ProgramDescriptor()
        program.cbs = [
            _cb(CB_A, a.dtype, a_page, MC * geo.Kt, mm_crs),
            _cb(CB_W, w.dtype, w_page, 2 * geo.KB * geo.NMAX, mm_crs),
            _cb(CB_PARTIAL, ttnn.float32, fp32_page, geo.BLOCK_TILES, mm_crs),
            _cb(CB_SEND, ttnn.bfloat16, out_page, geo.SLOTS_TILES, mm_and_ports),
            _cb(CB_LANDING, ttnn.bfloat16, out_page, geo.SLOTS_TILES, mm_and_ports),
            _cb(CB_OUT, ttnn.bfloat16, out_page, geo.BLOCK_TILES, mm_crs),
            _cb(CB_STAGE, ttnn.bfloat16, out_page, cap, port_crs),
            _cb(CB_ORDER, ttnn.bfloat16, 4 * ocap, 1, port_crs),  # scratch: the gather's order table (not a FIFO)
        ]

        # ---- matmul-core reader (W feed, NoC0): column senders in grid row 0 ----
        reader_ct = [geo.Kt, geo.KB, B, H, WN, geo.Nt, G, geo.NMAX, CB_W]
        readers = []
        for w_sends, members in ((1, [c for c in mm_cores if c.y == 0]), (0, [c for c in mm_cores if c.y > 0])):
            if not members:
                continue
            rt = ttnn.RuntimeArgs()
            for c in members:
                rt[c.x][c.y] = [w_addr, s, c.x]
            readers.append(
                ttnn.KernelDescriptor(
                    kernel_source=READER,
                    core_ranges=_crs(members),
                    compile_time_args=[w_sends, *reader_ct, *w_ct],
                    defines=mm_defines,
                    runtime_args=rt,
                    config=_dm("RISCV_1", ttnn.NOC.NOC_0),
                )
            )
        # ---- matmul-core writer (A feed on NoC1, step signals, landing, output): row senders in grid column 0 ----
        writer_ct = [B, H, WN, MC, G, geo.Kt, geo.KB]
        writer_ct_tail = [CB_A, CB_SEND, CB_LANDING, CB_OUT, *a_ct, *out_ct]
        writers = []
        for a_sends, members in ((1, [c for c in mm_cores if c.x == 0]), (0, [c for c in mm_cores if c.x > 0])):
            if not members:
                continue
            rt = ttnn.RuntimeArgs()
            for c in members:
                l = link_of_row[c.y]
                pe, pw = virt(ports[(0, l)]), virt(ports[(1, l)])
                i = (c.y - geo.link_rows(l)[0]) * WN + c.x  # my index on my link's ports
                rt[c.x][c.y] = [a_addr, out_addr, arrival_e, arrival_w, c.x, c.y, int(pe.x), int(pe.y), int(pw.x),
                                int(pw.y), i // geo.per, 1 << (geo.FB * (i % geo.per))]
            writers.append(
                ttnn.KernelDescriptor(
                    kernel_source=WRITER,
                    core_ranges=_crs(members),
                    compile_time_args=[a_sends, *writer_ct, STEP_SEM, *writer_ct_tail],
                    defines=mm_defines,
                    runtime_args=rt,
                    config=_dm("RISCV_0", ttnn.NOC.NOC_1),
                )
            )
        mc_w = ttnn.Mcast(
            mesh_device, ttnn.McastConfig(handshake=True), mm_crs, R, ttnn.McastFixedSenderConfig(),
            ttnn.McastCoreOrder.ColumnMajor,
        )
        mc_a = ttnn.Mcast(
            mesh_device, ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake=True), mm_crs, WN,
            ttnn.McastFixedSenderConfig(), ttnn.McastCoreOrder.RowMajor,
        )
        mc_w.attach(program, "w", readers, 0)
        mc_a.attach(program, "a", writers, mc_w.next_semaphore_id())
        step_sem = STEP_SEM
        assert mc_a.next_semaphore_id() <= step_sem, "multicast semaphores collide with the step counter"
        program.semaphores = list(program.semaphores) + [
            ttnn.SemaphoreDescriptor(id=step_sem + k, core_type=ttnn.CoreType.WORKER, core_ranges=port_crs,
                                     initial_value=0)
            for k in range(geo.nsems)
        ]

        # ---- compute ----
        compute_rt = ttnn.RuntimeArgs()
        for c in mm_cores:
            compute_rt[c.x][c.y] = [c.x]
        compute = ttnn.KernelDescriptor(
            kernel_source=COMPUTE,
            core_ranges=mm_crs,
            compile_time_args=[geo.Kt, geo.KB, MC, B, H, WN, G, geo.NMAX, CB_A, CB_W, CB_PARTIAL, CB_SEND, CB_LANDING,
                               CB_OUT],
            defines=mm_defines,
            runtime_args=compute_rt,
            config=compute_config,
        )

        # ---- ports: gather reader (NCRISC, NoC0) + fabric sender (BRISC, NoC1) ----
        port_reader_rt, port_sender_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (d, l), core in ports.items():
            y0, y1 = geo.link_rows(l)
            port_reader_rt[core.x][core.y] = [d, y0, y1, *vx, *vy]
            peer = ch["next"] if d == 0 else ch["prev"]
            peer_port = virt(ports[(1 - d, l)])
            ntf = virt(geo.notifier_core(d, l))  # the same logical core on the peer chip
            pn = node(peer)
            args = [d, y0, y1, ready_addr, notify_addr, int(ntf.x), int(ntf.y), int(peer_port.x), int(peer_port.y),
                    int(pn.mesh_id), int(pn.chip_id), *vx, *vy]
            args += list(ttnn.setup_fabric_connection(mesh_device, node(coord), pn, ch["links"][d][l], program, core))
            port_sender_rt[core.x][core.y] = args
        port_reader = ttnn.KernelDescriptor(
            kernel_source=READER,
            core_ranges=port_crs,
            compile_time_args=[B, H, WN, MC, G, cap, step_sem, CB_SEND, CB_STAGE, geo.ROWS, geo.FB, CB_ORDER, ocap],
            defines=port_defines,
            runtime_args=port_reader_rt,
            config=_dm("RISCV_1", ttnn.NOC.NOC_1),
        )
        port_sender = ttnn.KernelDescriptor(
            kernel_source=WRITER,
            core_ranges=port_crs,
            compile_time_args=[B, H, WN, MC, G, cap, CB_LANDING, CB_STAGE, geo.ROWS, pkt, CB_ORDER, ocap],
            defines=port_defines,
            runtime_args=port_sender_rt,
            config=_dm("RISCV_0", ttnn.NOC.NOC_0),
        )
        # ---- notifiers: one per incoming (direction, link), fan the step's arrival out to the link's rows ----
        notifier_rt = ttnn.RuntimeArgs()
        for d in range(2):
            for l in range(L):
                y0, y1 = geo.link_rows(l)
                core = geo.notifier_core(d, l)
                notifier_rt[core.x][core.y] = [y0, y1, (arrival_e, arrival_w)[d], notify_addr, *vy, *vx]
        notifier = ttnn.KernelDescriptor(
            kernel_source=NOTIFIER,
            core_ranges=_crs([geo.notifier_core(d, l) for d in range(2) for l in range(L)]),
            compile_time_args=[G, WN, geo.ROWS],
            defines=ZONE_DEFINES,
            runtime_args=notifier_rt,
            config=_dm("RISCV_0", ttnn.NOC.NOC_1),
        )
        program.kernels = [*readers, compute, *writers, port_reader, port_sender, notifier]
        r, c = coord
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc
