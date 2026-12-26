# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — host plan and MeshProgramDescriptor (op_design.md is the design of record).

One program per chip (its position p sets the schedule and the ports). Per chip:
  matmul rect (gx x gy cores at logical (0, 0)): reader (A row / W column multicast), compute (matmul pieces, then the
    stock-chain adds), writer (lands arrivals, hands finished pieces to the ports, stores the final piece);
  ports (logical column PORT_X, one core per link and direction): reader pulls finished pieces from the matmul cores'
    cb_send, sender writes them over the fabric into the same core's landing slot on the neighbour.

Everything per call that does not depend on tensor addresses is cached; see _DESC_CACHE.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# --- CB indices (mirror kernels/matmul_reduce_scatter_common.hpp mrs::cb) ---
CB_ACT, CB_WGT, CB_SPILL, CB_PARTIAL, CB_SEND, CB_LAND_FWD, CB_LAND_BWD, CB_SUM1, CB_STAGE, CB_OUT = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    16,
)
NUM_CBS = 64  # length of ComputeConfigDescriptor.unpack_to_dest_mode

# --- step kinds (mrs::step) ---
SEND_RAW, SEND_RELAY, FINAL = 0, 1, 2
FWD, BWD = 0, 1

# --- program semaphore ids ---
SEM_CONSUMED = (0, 1)  # matmul cores: pieces of cb_send the fwd / bwd port has pulled
SEM_CREDIT_IN = 2  # ports: matmul cores whose landing of a round is consumed (credits to forward)
SEM_MCAST_FIRST = 3

# --- knobs (op_design.md "Blocking Model"); each is the single source of its value ---
KB_MAX = 16  # largest K-block (tiles); kb = largest divisor of Kt <= KB_MAX that fits
D_STREAM = 2  # streamed operand windows
D_ROUND_MAX = 2  # landing rounds in flight (credits only when the round count exceeds it)
D_STAGE = 4  # port stage depth in pieces (Perf 1: with the pipelined pull)
MM_LEAD = 2  # matmuls issued ahead of the adds on a line (Perf 1, relay_cut_through); a ring issues all G first
FLUSH_GROUP = 4  # served cores per flushed fabric arrival increment (Perf 1: 4 beat 8; 16 regressed)
PORT_X = None  # logical column of the ports (None = the last column of the compute grid)
L1_HEADROOM = 64 * 1024

FP32_TILE = 4096
TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}

NOC0 = ttnn.NOC.RISCV_0_default
NOC1 = ttnn.NOC.RISCV_1_default


def _cdiv(a, b):
    return -(-a // b)


# ----------------------------------------------------------------------------------------------------------------------
# Groups, topology, links
# ----------------------------------------------------------------------------------------------------------------------


def group_coords(mesh, cluster_axis):
    rows, cols = tuple(mesh.shape)
    if cluster_axis == 1:
        return [[(r, c) for c in range(cols)] for r in range(rows)]
    return [[(r, c) for r in range(rows)] for c in range(cols)]


def _node(mesh, coord):
    return mesh.get_fabric_node_id(ttnn.MeshCoordinate(*coord))


_WRAPS = {
    "FABRIC_2D_TORUS_X": (1,),
    "FABRIC_2D_TORUS_Y": (0,),
    "FABRIC_2D_TORUS_XY": (0, 1),
    "FABRIC_1D_RING": (0, 1),
}

_LINK_CACHE = {}


def links_and_ring(mesh, cluster_axis, topology):
    """(usable links on every hop the schedule uses, ring?) — cached per mesh, fabric config, axis, topology.
    Raises ValueError for requests the live cluster cannot satisfy."""
    cfg = ttnn.get_fabric_config(mesh)
    key = (id(mesh), str(cfg), cluster_axis, str(topology))
    if key in _LINK_CACHE:
        return _LINK_CACHE[key][1]
    groups = group_coords(mesh, cluster_axis)
    G = len(groups[0])
    if G < 2:
        raise ValueError(f"matmul_reduce_scatter: cluster_axis={cluster_axis} has size {G} on mesh {tuple(mesh.shape)}")
    ring = topology == ttnn.Topology.Ring and G > 2
    if topology == ttnn.Topology.Ring and G > 2:
        if cluster_axis not in _WRAPS.get(str(cfg).split(".")[-1], ()):
            raise ValueError(
                f"matmul_reduce_scatter: Ring along axis {cluster_axis} needs a fabric config that wraps it (got {cfg})"
            )
    counts = []
    for grp in groups:
        for s in range(G):
            for t in (s + 1, s - 1):
                if not ring and not 0 <= t < G:
                    continue
                t %= G
                n = len(ttnn.get_forwarding_link_indices(mesh, _node(mesh, grp[s]), _node(mesh, grp[t])))
                if n == 0:
                    raise ValueError(
                        f"matmul_reduce_scatter: no fabric link {grp[s]} -> {grp[t]} "
                        f"({'Ring wrap' if ring else 'Linear hop'}, fabric {cfg})"
                    )
                counts.append(n)
    res = (min(counts), ring)
    _LINK_CACHE[key] = (mesh, res)
    return res


# ----------------------------------------------------------------------------------------------------------------------
# Schedule: what each position sends in each direction, and its steps
# ----------------------------------------------------------------------------------------------------------------------


def chip_schedule(G, p, ring):
    """(fwd [(slice, relay)], bwd [(slice, relay)], has_f, has_b), farthest destination first.

    Line: toward p+1 slices G-1 .. p+1 (relay unless p == 0), toward p-1 slices 0 .. p-1 (relay unless p == G-1);
    the stock chain: slice j's forward partial sum starts at chip 0, its backward one at chip G-1.
    Ring (G >= 3): toward p+1 the G//2 slices p+G//2 .. p+1, toward p-1 the other G-1-G//2 (both ring directions)."""
    if ring:
        nf, nb = G // 2, G - 1 - G // 2
        fwd = [((p + i) % G, i < nf) for i in range(nf, 0, -1)]
        bwd = [((p - i) % G, i < nb) for i in range(nb, 0, -1)]
        return fwd, bwd, nf > 0, nb > 0
    fwd = [(j, p > 0) for j in range(G - 1, p, -1)]
    bwd = [(j, p < G - 1) for j in range(0, p)]
    return fwd, bwd, p > 0, p < G - 1


def chip_steps(G, p, ring):
    """Steps in MM order = step order, the final step last.

    Line (Perf 1, relay_cut_through): ordered by the expected arrival of each step's input, in units of one slice
    transfer on a link — forward relay of slice j at chip p: (G-1-j) + p (chain origin chip 0 sends G-1 .. 1, p hops);
    backward relay: j + (G-1-p); a chain start (raw send) has no input: its queue index. Ties: the input that travelled
    fewer hops first. The estimate is monotonic within a direction, so each direction keeps its send order and a
    chip's sends still match its neighbour's arrivals. Ring: forward and backward sends interleaved (no arrival-order
    rule measured there)."""
    fwd, bwd, has_f, has_b = chip_schedule(G, p, ring)
    steps = []
    if ring:
        for i in range(max(len(fwd), len(bwd))):
            if i < len(fwd):
                steps.append((fwd[i][0], SEND_RELAY if fwd[i][1] else SEND_RAW, FWD))
            if i < len(bwd):
                steps.append((bwd[i][0], SEND_RELAY if bwd[i][1] else SEND_RAW, BWD))
    else:
        keyed = []
        for i, (j, relay) in enumerate(fwd):
            hops = p if relay else 0
            keyed.append(((G - 1 - j) + hops if relay else i, hops, (j, SEND_RELAY if relay else SEND_RAW, FWD)))
        for i, (j, relay) in enumerate(bwd):
            hops = (G - 1 - p) if relay else 0
            keyed.append((j + hops if relay else i, hops, (j, SEND_RELAY if relay else SEND_RAW, BWD)))
        keyed.sort(key=lambda t: (t[0], t[1]))
        steps = [t[2] for t in keyed]
    steps.append((p, FINAL, (has_f, has_b)))
    return steps


def step_word(st):
    j, kind, x = st
    if kind == FINAL:
        has_f, has_b = x
        return j | (kind << 8) | (int(has_f) << 11) | (int(has_b) << 12)
    return j | (kind << 8) | (x << 10)


def arrivals(steps, d):
    """Slices this chip receives travelling direction d, in the order its compute consumes them."""
    out = []
    for j, kind, x in steps:
        if kind == SEND_RELAY and x == d:
            out.append(j)
        elif kind == FINAL and x[d]:
            out.append(j)
    return out


def sends(steps, d):
    return [j for j, kind, x in steps if kind != FINAL and x == d]


def op_order(n_steps, lead):
    """The compute's op sequence: ('mm', i) / ('add', s). lead = matmuls issued ahead of the adds."""
    ops, issued = [], 0
    for s in range(n_steps):
        while issued < n_steps and issued <= s + lead:
            ops.append(("mm", issued))
            issued += 1
        ops.append(("add", s))
    return ops


def send_fifo(steps, lead):
    """{step index: its cb_send FIFO position within a round}: raw sends are pushed by their matmul, relays by their
    add (the writer and the port both follow this order)."""
    pos, out = 0, {}
    for op, i in op_order(len(steps), lead):
        kind = steps[i][1]
        if (op == "mm" and kind == SEND_RAW) or (op == "add" and kind == SEND_RELAY):
            out[i] = pos
            pos += 1
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Split plan
# ----------------------------------------------------------------------------------------------------------------------


@dataclass
class Plan:
    Mt: int
    Kt: int
    Nt: int
    Ms: int
    Ns: int
    scatter_m: bool
    gx: int
    gy: int
    bm: int
    bn: int
    kb: int
    Rm: int
    Rn: int
    sb_h: int
    sb_w: int
    a_res: bool
    w_res: bool
    d_round: int
    lead: int
    a_tile: int
    w_tile: int
    o_tile: int
    footprint: dict = field(default_factory=dict)

    @property
    def P(self):
        return self.bm * self.bn

    @property
    def nkb(self):
        return self.Kt // self.kb

    @property
    def R(self):
        return self.Rm * self.Rn


def _subblock(bm, bn, limit=4):
    sw = max(d for d in range(1, min(bn, limit) + 1) if bn % d == 0)
    sh = max(d for d in range(1, min(bm, limit // sw) + 1) if bm % d == 0)
    return sh, sw


def _l1_budget(mesh):
    base = int(ttnn._ttnn.device.GetAllocatorBaseAddress(mesh, ttnn.BufferType.L1))
    try:
        low = mesh.lowest_occupied_compute_l1_address()
    except Exception:  # noqa: BLE001
        low = None
    try:
        size = int(mesh.l1_size_per_core())
    except Exception:  # noqa: BLE001
        size = 1572864
    top = int(low) if low is not None else size
    return top - base - L1_HEADROOM


def _footprint(bm, bn, kb, Kt, a_res, w_res, a_tile, w_tile, o_tile, worst, d_round):
    """Per matmul core bytes (op_design / l1_ledger 'Total per matmul core'). worst: max over chips of
    (n_partial, n_send, A_f, A_b, sum1)."""
    P = bm * bn
    n_partial, n_send, a_f, a_b, sum1 = worst
    nkb = Kt // kb
    act = (Kt * bm if a_res else D_STREAM * kb * bm) * a_tile
    wgt = (Kt * bn if w_res else D_STREAM * kb * bn) * w_tile
    fp32_pieces = (1 if nkb > 1 else 0) + n_partial + n_send + d_round * (a_f + a_b) + sum1
    return {"act": act, "wgt": wgt, "fp32": fp32_pieces * P * FP32_TILE, "out": 2 * P * o_tile}


def _port_footprint(P, worst, d_round):
    """Per port core bytes: the send / landing CBs span the ports (same CB list everywhere) + the packet stage."""
    _, n_send, a_f, a_b, _ = worst
    pkt_tiles = max(1, min(P, ttnn.get_tt_fabric_max_payload_size_bytes() // FP32_TILE))
    return (n_send + d_round * (a_f + a_b)) * P * FP32_TILE + D_STAGE * _cdiv(P, pkt_tiles) * pkt_tiles * FP32_TILE


def make_plan(mesh, a_shape, w_shape, *, G, ring, scatter_dim, a_dtype, w_dtype, o_dtype):
    Mt, Kt, Nt = a_shape[-2] // 32, a_shape[-1] // 32, w_shape[-1] // 32
    scatter_m = scatter_dim == -2
    Ms, Ns = (Mt // G, Nt) if scatter_m else (Mt, Nt // G)
    grid = mesh.compute_with_storage_grid_size()
    gx_max, gy_max = grid.x - 1, grid.y  # the last column holds the ports
    a_tile, w_tile, o_tile = TILE_BYTES[a_dtype], TILE_BYTES[w_dtype], TILE_BYTES[o_dtype]
    # Carve-out: the ring keeps all G matmuls ahead of the adds — a low lead with the interleaved (non-arrival)
    # order measured a regression on the line (Perf 1: +26 us at lead 1, +28 us at lead 2), and the ring has no
    # arrival-order rule yet.
    lead = G if (ring or MM_LEAD is None) else MM_LEAD
    # worst chip of the group for the per-round piece counts
    worst = [0, 0, 0, 0, 0]
    for p in range(G):
        st = chip_steps(G, p, ring)
        n_partial = sum(1 for _, k, _ in st if k != SEND_RAW)
        n_send = sum(1 for _, k, _ in st if k != FINAL)
        fin = st[-1][2]
        vals = (n_partial, n_send, len(arrivals(st, FWD)), len(arrivals(st, BWD)), int(fin[0] and fin[1]))
        worst = [max(a, b) for a, b in zip(worst, vals)]
    budget = _l1_budget(mesh)
    bm, bn = _cdiv(Ms, gy_max), _cdiv(Ns, gx_max)
    divs = [d for d in range(min(KB_MAX, Kt), 0, -1) if Kt % d == 0]
    kbi = 0
    while True:
        kb = divs[kbi]
        # rounds this split needs (the landing depth depends on it)
        gy, gx = min(gy_max, _cdiv(Ms, bm)), min(gx_max, _cdiv(Ns, bn))
        R = _cdiv(Ms, gy * bm) * _cdiv(Ns, gx * bn)
        d_round = min(R, D_ROUND_MAX)
        fits = None
        # prefer the slice-invariant operand resident (A for column stripes, W for row bands)
        for res in (True, False):
            a_res, w_res = (False, res) if scatter_m else (res, False)
            fp = _footprint(bm, bn, kb, Kt, a_res, w_res, a_tile, w_tile, o_tile, worst, d_round)
            if sum(fp.values()) <= budget and _port_footprint(bm * bn, worst, d_round) <= budget:
                fits = (a_res, w_res, fp)
                break
        if fits is not None:
            break
        if bn > 1 and bn >= bm:
            bn = _cdiv(bn, 2)
        elif bm > 1:
            bm = _cdiv(bm, 2)
        elif kbi + 1 < len(divs):
            kbi += 1
        else:
            raise RuntimeError(f"matmul_reduce_scatter: no split fits L1 ({budget} B) for A {a_shape} W {w_shape}")
    a_res, w_res, fp = fits
    sb_h, sb_w = _subblock(bm, bn)
    return Plan(
        Mt=Mt,
        Kt=Kt,
        Nt=Nt,
        Ms=Ms,
        Ns=Ns,
        scatter_m=scatter_m,
        gx=gx,
        gy=gy,
        bm=bm,
        bn=bn,
        kb=kb,
        Rm=_cdiv(Ms, gy * bm),
        Rn=_cdiv(Ns, gx * bn),
        sb_h=sb_h,
        sb_w=sb_w,
        a_res=a_res,
        w_res=w_res,
        d_round=d_round,
        lead=lead,
        a_tile=a_tile,
        w_tile=w_tile,
        o_tile=o_tile,
        footprint=fp,
    )


# ----------------------------------------------------------------------------------------------------------------------
# Cached per-mesh resources: global semaphores (persistent counters) and the port mailboxes
# ----------------------------------------------------------------------------------------------------------------------

_SEM_CACHE = {}
_MBOX_CACHE = {}
MBOX_STRIDE = 16  # bytes per mailbox word (one L1-aligned word per served core)


def _rect_crs(gx, gy):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])


def _port_x(mesh):
    return mesh.compute_with_storage_grid_size().x - 1 if PORT_X is None else PORT_X


def _port_col_crs(mesh):
    px, gy = _port_x(mesh), mesh.compute_with_storage_grid_size().y
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(px, 0), ttnn.CoreCoord(px, gy - 1))])


def global_sems(mesh):
    """(arrival fwd, arrival bwd) on every possible matmul core, (credit) on every possible port core. Created once
    per mesh (they persist across calls: every kernel re-arms what it consumed by subtraction)."""
    key = id(mesh)
    if key not in _SEM_CACHE:
        grid = mesh.compute_with_storage_grid_size()
        rect = _rect_crs(grid.x - 1, grid.y)
        ports = _port_col_crs(mesh)
        sems = (
            ttnn.create_global_semaphore(mesh, rect, 0),
            ttnn.create_global_semaphore(mesh, rect, 0),
            ttnn.create_global_semaphore(mesh, ports, 0),
        )
        ttnn.synchronize_device(mesh)  # every counter is zero before any chip's first call increments a neighbour's
        _SEM_CACHE[key] = (mesh, sems, tuple(int(ttnn.get_global_semaphore_address(s)) for s in sems))
    return _SEM_CACHE[key][2]


def mailbox(mesh):
    """One word per served matmul core on every port core, zeroed once; each port reader re-arms its words to 0 at
    the end of a call (trace-safe: no host write per call)."""
    key = id(mesh)
    if key not in _MBOX_CACHE:
        import torch  # host side only

        grid = mesh.compute_with_storage_grid_size()
        words = (grid.x - 1) * grid.y * MBOX_STRIDE // 4
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_port_col_crs(mesh), (1, words), ttnn.ShardOrientation.ROW_MAJOR),
        )
        mbox = ttnn.from_torch(
            torch.zeros((grid.y, words), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=mc,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        ttnn.synchronize_device(mesh)
        _MBOX_CACHE[key] = (mesh, mbox, int(mbox.buffer_address()))
    return _MBOX_CACHE[key][2]


# ----------------------------------------------------------------------------------------------------------------------
# Group-wide CB capacities. Every chip's program declares the SAME CB list (sizes, formats, core ranges), so the
# allocator places each CB at the same L1 address on every chip of the mesh: a port writes into the neighbour's
# landing slots, and reads its own matmul cores' cb_send, at the address get_write_ptr() gives it locally (the
# send / landing CBs also span the port cores for exactly that). No scratch tensor: a cached descriptor then holds
# no buffer pointer that could dangle.
# ----------------------------------------------------------------------------------------------------------------------


def group_caps(G, ring):
    """Max over the group's chips, per round: (n_partial, n_send, A_f, A_b, sum1)."""
    caps = [0, 0, 0, 0, 0]
    for p in range(G):
        st = chip_steps(G, p, ring)
        fin = st[-1][2]
        vals = (
            sum(1 for _, k, _ in st if k != SEND_RAW),
            len(sends(st, FWD)) + len(sends(st, BWD)),
            len(arrivals(st, FWD)),
            len(arrivals(st, BWD)),
            int(fin[0] and fin[1]),
        )
        caps = [max(x, y) for x, y in zip(caps, vals)]
    return caps


# ----------------------------------------------------------------------------------------------------------------------
# The mesh program
# ----------------------------------------------------------------------------------------------------------------------


def _served(plan, L, l):
    """Matmul cores served by link l, in port order: row-major rect index % L == l."""
    cores = [(x, y) for y in range(plan.gy) for x in range(plan.gx)]
    return [c for i, c in enumerate(cores) if i % L == l]


def _groups(served):
    """[(leader, [members])] of FLUSH_GROUP consecutive served cores; the leader is the last one."""
    return [
        (served[g : g + FLUSH_GROUP][-1], served[g : g + FLUSH_GROUP][:-1]) for g in range(0, len(served), FLUSH_GROUP)
    ]


def _defines():
    """MRS_ZONES=1 in the environment compiles the kernels' stage zones in (op_design 'perf breakdown')."""
    return [("MRS_ZONES", "1")] if os.environ.get("MRS_ZONES") == "1" else []


def create_mesh_program_descriptor(mesh, a, w, out, plan, *, cluster_axis, ring, L, fidelity, out_dtype):
    groups = group_coords(mesh, cluster_axis)
    G = len(groups[0])
    arr_fwd_addr, arr_bwd_addr, credit_addr = global_sems(mesh)
    mbox_addr = mailbox(mesh)
    cap_partial, cap_send, cap_af, cap_ab, cap_sum1 = group_caps(G, ring)
    P = plan.P
    piece_bytes = P * FP32_TILE
    pkt_tiles = max(1, min(P, ttnn.get_tt_fabric_max_payload_size_bytes() // FP32_TILE))
    npk = _cdiv(P, pkt_tiles)
    rect = _rect_crs(plan.gx, plan.gy)
    px = _port_x(mesh)
    virt = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    port_cell = lambda d, l: (px, d * L + l)
    if 2 * L > mesh.compute_with_storage_grid_size().y:
        raise ValueError(f"matmul_reduce_scatter: {2 * L} port cores do not fit the port column")
    all_port_cells = [port_cell(d, l) for d in (FWD, BWD) for l in range(L)]
    all_ports = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in all_port_cells])
    union = rect.merge(all_ports)

    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    lead = plan.lead
    served = [_served(plan, L, l) for l in range(L)]
    pos_in_served = {}
    leaders = {}
    for l in range(L):
        for j, c in enumerate(served[l]):
            pos_in_served[c] = (l, j)
        for leader, members in _groups(served[l]):
            leaders[leader] = members

    programs = []  # [(MeshCoordinateRange, ProgramDescriptor)]: the caller patches tensor addresses per call
    for grp in groups:
        for p, coord in enumerate(grp):
            steps = chip_steps(G, p, ring)
            n_steps = len(steps)
            fifo = send_fifo(steps, lead)
            n_send = len(fifo)
            a_f, a_b = len(arrivals(steps, FWD)), len(arrivals(steps, BWD))
            n_partial = sum(1 for _, k, _ in steps if k != SEND_RAW)
            fin = steps[-1][2]
            program = ttnn.ProgramDescriptor()

            # ---- CBs (matmul rect) ----
            cbs = []

            def cb(idx, pages, dtype, page_bytes, crs=rect):
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=pages * page_bytes,
                        core_ranges=crs,
                        format_descriptors=[ttnn.CBFormatDescriptor(idx, dtype, page_bytes)],
                    )
                )

            # Order matters: the CBs that span rect + ports come first, so they sit at the lowest addresses on both
            # (the allocator places each CB above every CB already on any of its cores); then the port-only stage and
            # the rect-only CBs, which therefore share the same address range on disjoint cores (no dead gap on the
            # ports). Every chip declares this exact list, so every CB has one address mesh-wide.
            cb(CB_SEND, cap_send * P, ttnn.float32, FP32_TILE, crs=union)
            if cap_af:
                cb(CB_LAND_FWD, plan.d_round * cap_af * P, ttnn.float32, FP32_TILE, crs=union)
            if cap_ab:
                cb(CB_LAND_BWD, plan.d_round * cap_ab * P, ttnn.float32, FP32_TILE, crs=union)
            cb(CB_STAGE, D_STAGE * npk, ttnn.float32, pkt_tiles * FP32_TILE, crs=all_ports)
            cb(CB_ACT, plan.Kt * plan.bm if plan.a_res else D_STREAM * plan.kb * plan.bm, a.dtype, plan.a_tile)
            cb(CB_WGT, plan.Kt * plan.bn if plan.w_res else D_STREAM * plan.kb * plan.bn, w.dtype, plan.w_tile)
            if plan.nkb > 1:
                cb(CB_SPILL, P, ttnn.float32, FP32_TILE)
            cb(CB_PARTIAL, cap_partial * P, ttnn.float32, FP32_TILE)
            if cap_sum1:
                cb(CB_SUM1, P, ttnn.float32, FP32_TILE)
            cb(CB_OUT, 2 * P, out_dtype, plan.o_tile)

            # ---- common args (matmul rect) ----
            common = [
                int(a.buffer_address()),
                int(w.buffer_address()),
                int(out.buffer_address()),
                plan.Mt,
                plan.Nt,
                plan.Ms,
                plan.Ns,
                int(plan.scatter_m),
                plan.Rm,
                plan.Rn,
                n_steps,
            ] + [step_word(s) for s in steps]

            mm_ct = [plan.kb, plan.nkb, plan.bm, plan.bn, plan.gx, plan.gy, plan.sb_h, plan.sb_w, lead]
            reader_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for y in range(plan.gy):
                for x in range(plan.gx):
                    reader_rt[x][y] = [x, y]
                    l, j = pos_in_served[(x, y)]
                    pf, pb = virt(*port_cell(FWD, l)), virt(*port_cell(BWD, l))
                    members = leaders.get((x, y), None)
                    mw = []
                    if members is not None:
                        for mx, my in members:
                            v = virt(mx, my)
                            mw.append(v.x | (v.y << 16))
                    writer_rt[x][y] = (
                        [
                            x,
                            y,
                            pf.x | (pf.y << 16),
                            pb.x | (pb.y << 16),
                            j,
                            int(members is not None),
                            len(mw),
                        ]
                        + mw
                        + [0] * (FLUSH_GROUP - 1 - len(mw))
                    )

            reader = ttnn.KernelDescriptor(
                defines=_defines(),
                kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp"),
                core_ranges=rect,
                compile_time_args=mm_ct + [plan.a_tile, plan.w_tile, int(plan.a_res), int(plan.w_res)] + a_ct + w_ct,
                runtime_args=reader_rt,
                common_runtime_args=common,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
                ),
            )
            compute_cfg = ttnn.ComputeConfigDescriptor(
                math_fidelity=fidelity,
                fp32_dest_acc_en=True,  # the stock datapath (a floor for any requested config)
                math_approx_mode=False,
                dst_full_sync_en=False,
            )
            if plan.nkb > 1:
                # the K-block spill is reloaded straight into DEST (lossless; exactness fact 1). No other CB may carry
                # this mode: cb_partial / landing / sum1 are FPU add operands and must truncate to tf32 like stock.
                modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
                modes[CB_SPILL] = ttnn.UnpackToDestMode.UnpackToDestFp32
                compute_cfg.unpack_to_dest_mode = modes
            compute = ttnn.KernelDescriptor(
                defines=_defines(),
                kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp"),
                core_ranges=rect,
                compile_time_args=mm_ct + [int(out_dtype == ttnn.bfloat16)],
                runtime_args=ttnn.RuntimeArgs(),
                common_runtime_args=common,
                config=compute_cfg,
            )
            writer_common = common + [
                plan.d_round,
                cap_send,
                n_send,
                arr_fwd_addr,
                arr_bwd_addr,
                mbox_addr,
                SEM_CONSUMED[FWD],
                SEM_CONSUMED[BWD],
                SEM_CREDIT_IN,
                a_f,
                a_b,
            ]
            writer = ttnn.KernelDescriptor(
                defines=_defines(),
                kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp"),
                core_ranges=rect,
                compile_time_args=mm_ct + [plan.o_tile, MBOX_STRIDE, FLUSH_GROUP] + o_ct,
                runtime_args=writer_rt,
                common_runtime_args=writer_common,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                ),
            )
            program.semaphores = [
                ttnn.SemaphoreDescriptor(id=SEM_CONSUMED[FWD], core_ranges=rect, initial_value=0),
                ttnn.SemaphoreDescriptor(id=SEM_CONSUMED[BWD], core_ranges=rect, initial_value=0),
            ]
            mc_a = ttnn.Mcast(
                mesh,
                ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=True),
                rect,
                plan.gx,
                ttnn.McastFixedSenderConfig(sender_index=0, placement=ttnn.McastSenderPlacement.Staggered),
                ttnn.McastCoreOrder.RowMajor,
            )
            mc_w = ttnn.Mcast(
                mesh,
                ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=True),
                rect,
                plan.gy,
                # staggered with index 1: column x's sender is row (x + 1) % gy, never the A sender of its row (Perf 2)
                ttnn.McastFixedSenderConfig(sender_index=1 % plan.gy, placement=ttnn.McastSenderPlacement.Staggered),
                ttnn.McastCoreOrder.ColumnMajor,
            )
            mc_a.attach(program, "a", [reader], SEM_MCAST_FIRST)
            mc_w.attach(program, "w", [reader], mc_a.next_semaphore_id())
            kernels = [reader, compute, writer]

            # ---- ports ----
            port_cells = []
            pr_rt, ps_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for d in (FWD, BWD):
                q = p + (1 if d == FWD else -1)
                if ring:
                    q %= G
                elif not 0 <= q < G:
                    continue
                peer = grp[q]
                peer_steps = chip_steps(G, q, ring)
                my_sends = sends(steps, d)
                peer_arr = arrivals(peer_steps, d)
                assert my_sends == peer_arr, (p, d, my_sends, peer_arr)
                # what the peer's opposite port sends into this chip, and whether I forward credits for it
                peer_sends_here = sends(peer_steps, 1 - d)
                units = [fifo[i] for i, st in enumerate(steps) if st[1] != FINAL and st[2] == d]
                recv_a = len(peer_arr)
                n_credit_fwd = max(0, plan.R - plan.d_round) if peer_sends_here else 0
                n_credit_in = (1 + max(0, plan.R - plan.d_round)) if units else 0
                src_node, dst_node = _node(mesh, coord), _node(mesh, peer)
                link_ids = ttnn.get_forwarding_link_indices(mesh, src_node, dst_node)
                for l in range(L):
                    cx, cy = port_cell(d, l)
                    port_cells.append((cx, cy))
                    peer_port = virt(*port_cell(1 - d, l))
                    core_words = []
                    for mx, my in served[l]:
                        v = virt(mx, my)
                        core_words.append(v.x | (v.y << 16))
                    lead_flags = []
                    for c in served[l]:
                        lead_flags.append(int(c in leaders))
                    pr_rt[cx][cy] = (
                        [
                            len(served[l]),
                            len(units),
                            plan.R,
                            n_send,
                            cap_send,
                            SEM_CONSUMED[d],
                            mbox_addr,
                        ]
                        + units
                        + core_words
                    )
                    ps = [
                        len(served[l]),
                        len(units),
                        plan.R,
                        plan.d_round,
                        recv_a,
                        plan.d_round * (cap_af if d == FWD else cap_ab),  # landing CB capacity in pieces
                        CB_LAND_FWD if d == FWD else CB_LAND_BWD,
                        arr_fwd_addr if d == FWD else arr_bwd_addr,
                        credit_addr,
                        int(bool(peer_sends_here)),  # send the ready to the peer port that writes into this chip
                        peer_port.x | (peer_port.y << 16),
                        n_credit_fwd,
                        n_credit_in,
                        SEM_CREDIT_IN,
                        len(served[l]),  # local cores that report a consumed round to this port
                        int(dst_node.mesh_id),
                        int(dst_node.chip_id),
                    ] + [cw | (lf << 31) for cw, lf in zip(core_words, lead_flags)]
                    ps_rt[cx][cy] = ps
            if port_cells:
                pcrs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in port_cells])
                program.semaphores = list(program.semaphores) + [
                    ttnn.SemaphoreDescriptor(id=SEM_CREDIT_IN, core_ranges=pcrs, initial_value=0)
                ]
                port_ct = [piece_bytes, pkt_tiles * FP32_TILE, npk, MBOX_STRIDE, D_STAGE]
                # fabric connection args last (setup_fabric_connection appends its own semaphores)
                for d in (FWD, BWD):
                    q = p + (1 if d == FWD else -1)
                    if ring:
                        q %= G
                    elif not 0 <= q < G:
                        continue
                    src_node, dst_node = _node(mesh, coord), _node(mesh, grp[q])
                    link_ids = ttnn.get_forwarding_link_indices(mesh, src_node, dst_node)
                    for l in range(L):
                        cx, cy = port_cell(d, l)
                        args = list(ps_rt[cx][cy])
                        args += list(
                            ttnn.setup_fabric_connection(
                                mesh, src_node, dst_node, link_ids[l], program, ttnn.CoreCoord(cx, cy)
                            )
                        )
                        ps_rt[cx][cy] = args
                kernels.append(
                    ttnn.KernelDescriptor(
                        defines=_defines(),
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_reader.cpp"),
                        core_ranges=pcrs,
                        compile_time_args=port_ct,
                        runtime_args=pr_rt,
                        config=ttnn.DataMovementConfigDescriptor(
                            processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
                        ),
                    )
                )
                kernels.append(
                    ttnn.KernelDescriptor(
                        defines=_defines(),
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_sender.cpp"),
                        core_ranges=pcrs,
                        compile_time_args=port_ct + [FLUSH_GROUP],
                        runtime_args=ps_rt,
                        config=ttnn.DataMovementConfigDescriptor(
                            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                        ),
                    )
                )
            program.cbs = cbs
            program.kernels = kernels
            r, c = coord
            programs.append((ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c)), program))
    return programs


# kernels whose common runtime args start with (A, W, OUT) buffer addresses: reader, compute, writer
ADDR_KERNELS = (0, 1, 2)


def patch_and_assemble(programs, addrs):
    """Write this call's (A, W, OUT) addresses into the cached per-chip programs and assemble the mesh descriptor
    (a MeshProgramDescriptor stores copies, so it is rebuilt per call; ~tens of us, no plan or fabric work)."""
    mesh_desc = ttnn.MeshProgramDescriptor()
    for rng, program in programs:
        for ki in ADDR_KERNELS:
            k = program.kernels[ki]
            args = k.common_runtime_args
            if list(args[:3]) != list(addrs):
                args[0:3] = addrs
                k.common_runtime_args = args
        mesh_desc[rng] = program
    return mesh_desc
