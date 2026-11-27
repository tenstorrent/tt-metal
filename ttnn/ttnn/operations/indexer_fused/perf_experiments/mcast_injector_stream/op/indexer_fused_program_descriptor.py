# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""indexer_fused: one MeshProgramDescriptor (one program per chip) for regime R0 of op_design.md.

Per chip, on the compute grid (gx x gy, 11 x 10 on Blackhole):
  row 0      qr injector (0, 0), [wk | weights_proj] injector (gx - 1, 0), 2 * L port cores (centred)
  Q group    a Q_GRID-wide rectangle at (0, 1): q = heads(qr @ wq_b), columns split (whole heads under rope_hadamard),
             qr multicast by the injector
  A group    the cells right of the Q rectangle: hidden row bands, k / w partials ([wk | wp] multicast), the
             rows-scattered chain exchange through the ports, key LayerNorm + cache write, head weights write
Every block knob below is a single host constant; CB sizes, trip counts and the grid derive from them.
"""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---- Blocking-model knobs (op_design.md, Blocking Model) -------------------------------------------------------
Q_GRID = (8, 8)  # largest Q rectangle (x, y) at logical (0, 1): up to 64 Q cores, whole rows of Q_GRID[0]
KB_Q_MAX = 4  # q_k block (tiles); the largest divisor of Kt_q <= this
KB_A_MAX = 14  # hs_k block (tiles); the largest divisor of Kt_a <= this
DEPTH_Q = 2  # cb_qr_block depth (K-blocks)
DEPTH_WQB = 1  # cb_wqb_block depth (K-blocks) when the Q writer streams wq_b (WQB_ON_WRITER); 1 measured best
DEPTH_A = 2  # cb_wk_block depth (K-blocks); cb_wp_block's floor
# Exchange overlap (Refinement 3): a k RELAY cell relays its k entry right after its k partial, before the w partial,
# instead of after it; cb_wp_block then deepens to up to DEPTH_WP_MAX K-blocks (as L1 allows) so the multicast of
# weights_proj streams on while a relay cell waits for its k arrival.
EARLY_K_RELAY = True
DEPTH_WP_MAX = 4
DEPTH_PORT = 8  # cb_port_stage / cb_port_desc depth (entries)
# Shared-operand multicasts (Refinement 2, Kimi S640 perf case, fastest chip). Each multicast and its sender's DRAM
# reads run on NoC1, off the NoC0 links that carry the receivers' own DRAM reads (wq_b into the Q cores, hidden into
# the A cells): qr 41.45 -> 37.69 us, [wk | wp] 41.81 -> 37.69 us.
QR_MCAST_NOC = ttnn.NOC.NOC_1
KW_MCAST_NOC = ttnn.NOC.NOC_1
# Rotating senders (cores outside every group: qr on the free row below the Q rectangle, [wk | wp] on the port row
# right of the ports), each reading its rounds from DRAM at the start and multicasting them in turn; capped by the
# round count. 1 = one fixed sender. Rotation measured slower (qr 8: 38.89 us, [wk | wp] 4: 39.31 us, vs 37.69 us).
QR_SENDERS_MAX = 1
KW_SENDERS_MAX = 1
# wq_b streamed by the Q writer (BRISC, NoC1) instead of the Q reader, which then acks each qr round without waiting
# for its own wq_b block. Measured slower (44.80 us at depth 1): the extra wq_b pressure delays the A cells' reads.
WQB_ON_WRITER = False
# wq_b blocks in flight on the Q reader (NoC0, one transaction id per slot); the reader acks each qr round without
# waiting on the barrier of the block it just issued. 1 = one block issued, acked, then its barrier (the built loop).
WQB_READ_AHEAD = 1
# Q column map (nope only; rope_hadamard keeps whole heads contiguous): "contiguous" (core i owns n0 .. n0 + C - 1) or
# "bank_stride" (core i owns n0 + j * banks: one bank, adjacent slots, one C-tile read per k-row; consecutive cores on
# one bank) or "bank_spread" (the same per-core read, consecutive cores on consecutive banks).
Q_COL_MAP = "bank_stride"
ROPE_ROWS_MAX = 2  # rope_hadamard Q stage: tile-rows per rope + rotation pass (a divisor of Rb <= this that fits);
# small chunks let the q writes overlap the rope compute (Rb=5: 1 row measured 0.7-2.5 us faster than 5)
DEPTH_ROPE = 2  # rope_hadamard Q stage: cos / sin row chunks and bf8 output chunks in flight
# Q matmul accumulates in fp32 DEST even under a bf16-DEST floor: measured free on the perf case (Q compute is off the
# critical path) and it removes the +1.5% median magnitude bias of bf16 K-block accumulation in q.
Q_FP32_ACCUMULATE = True
# Stubbed-payload ablations (perf measurement only; wrong output by design). Members: "q" (Q group + qr injector
# return at once), "a" (A group, [wk | wp] injector and ports return at once), "wqb", "qr", "qmm", "qwr" (Q payloads),
# "hidden", "kw" (A payloads); nope only. Each becomes the kernel define IF_ABL_<NAME>.
ABLATE = frozenset()
# Split, credit-ahead multicast streams (kernels/mcs_stream.hpp): the injector core's other RISC reads the channel into
# MCS_STAGE staging slots per class, the sender RISC multicasts, receivers ack up to MCS_LOOKAHEAD rounds ahead.
MCS_QR = True
MCS_KW = True
MCS_STAGE = 3
MCS_LOOKAHEAD = 1
MCS_TRID = False  # the unsplit injectors: per-slot transaction-id read barriers (RoundClass), qr channel only
MCS_TRID_KW = False  # the same on the [wk | wp] injector
MCS_HELPER = False  # True: the multicast half uses the Mcast helper channel (handshake per round), receivers unchanged
EXCHANGE_DTYPE = ttnn.bfloat16  # chain entries on the fabric (partials MAY travel in bf16; sums are fp32)
MAILBOX_SLOT_BYTES = 16
META_STRIDE = 64  # one position word per 64 B (DRAM read alignment)
DESC_BYTES = 32
L1_RESERVE = 64 * 1024  # L1 headroom left for buffers this op does not own
D = 128

# ---- CB indices (semantic) ----------------------------------------------------------------------------------
CB_QR_BLOCK, CB_WQB_BLOCK, CB_Q_INTERM, CB_Q_OUT = 0, 1, 2, 3
CB_HIDDEN_BAND, CB_WK_BLOCK, CB_WP_BLOCK, CB_META = 4, 5, 6, 7
CB_GAMMA, CB_BETA, CB_REDUCE_SCALER = 8, 9, 10
CB_LAND_K_FWD, CB_LAND_K_BWD, CB_LAND_W_FWD, CB_LAND_W_BWD = 11, 12, 13, 14
CB_K_PARTIAL, CB_W_PARTIAL, CB_KW_SEND = 15, 16, 17
CB_K_SUM, CB_K_CENT, CB_LN_STAT, CB_K_CACHE, CB_WEIGHTS_OUT, CB_META_WRITER = 18, 19, 20, 21, 22, 23
CB_PORT_STAGE, CB_PORT_DESC, CB_PORT_META = 24, 25, 26
# rope_hadamard (indexer_fused_rope.hpp): [cos rows | sin rows], rotation, trans_matrix, [T@Rot rows 0..1 ; Rot], the
# K = 6 rope matmul input; Q group and A group each own a set. cb_k_norm: the A LayerNorm output before rope.
CB_Q_ROPE_CS, CB_Q_ROT, CB_Q_TRANS, CB_Q_ROT_EXT, CB_Q_ROPE_IN = 27, 28, 29, 30, 31
CB_A_ROPE_CS, CB_A_ROT, CB_A_TRANS, CB_A_ROT_EXT, CB_A_ROPE_IN, CB_K_NORM = 32, 33, 34, 35, 36, 37
CB_MCS_QR_STAGE, CB_MCS_QR_ROT, CB_MCS_QR_TRANS, CB_MCS_QR_CS, CB_MCS_QR_SIG = 38, 39, 40, 41, 42
CB_MCS_WK_STAGE, CB_MCS_WP_STAGE, CB_MCS_KW_ROT, CB_MCS_KW_TRANS, CB_MCS_KW_SIG = 43, 44, 45, 46, 47
ROPE_K = 6  # in0 tiles per row of the rope matmul

FWD, BWD = 0, 1


def _largest_divisor_le(n, cap):
    return max(d for d in range(1, min(n, cap) + 1) if n % d == 0)


def _crs(cores):
    out = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[0])])
    for c in cores[1:]:
        out = out.merge(ttnn.CoreRangeSet([ttnn.CoreRange(c, c)]))
    return out


def _rect(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _hash(key):
    return int.from_bytes(hashlib.sha1(repr(key).encode()).digest()[:8], "little") >> 1


def tp_groups(mesh_shape, sp_axis):
    """{coord: (s, t)} and the TP groups (lists of coords ordered by t)."""
    tp_axis = 1 - sp_axis
    R, C = mesh_shape
    st = {}
    for r in range(R):
        for c in range(C):
            st[(r, c)] = ((r, c)[sp_axis], (r, c)[tp_axis])
    sp, G = mesh_shape[sp_axis], mesh_shape[tp_axis]
    groups = [[None] * G for _ in range(sp)]
    for coord, (s, t) in st.items():
        groups[s][t] = coord
    return st, groups


def _node(mesh, coord):
    return mesh.get_fabric_node_id(ttnn.MeshCoordinate(*coord))


_LINK_CACHE = {}


def discover_links(mesh, sp_axis, ring):
    """Links usable on every hop of every TP group (L_disc); raises ValueError if a needed hop has none."""
    key = (id(mesh), sp_axis, ring)
    if key not in _LINK_CACHE:
        _, groups = tp_groups(tuple(mesh.shape), sp_axis)
        G = len(groups[0])
        n = None
        for grp in groups:
            hops = [(grp[t], grp[t + 1]) for t in range(G - 1)]
            if ring:
                hops.append((grp[G - 1], grp[0]))
            for a, b in hops:
                for src, dst in ((a, b), (b, a)):
                    try:
                        links = ttnn.get_forwarding_link_indices(mesh, _node(mesh, src), _node(mesh, dst))
                    except Exception as exc:  # noqa: BLE001
                        raise ValueError(f"indexer_fused: no fabric route {src} -> {dst}: {exc}") from exc
                    if not links:
                        raise ValueError(f"indexer_fused: no fabric link {src} -> {dst} (Ring needs a wrap link)")
                    n = len(links) if n is None else min(n, len(links))
        _LINK_CACHE[key] = (mesh, n or 0)
    return _LINK_CACHE[key][1]


def call_dtypes(hidden, qr, wk, wp, gamma):
    return {"act": hidden.dtype, "qr": qr.dtype, "weight": wk.dtype, "wp": wp.dtype, "affine": gamma.dtype}


def _rope_cbs(cs, rot, trans, ext, rope_in, cs_pages, rope_in_pages):
    bf16 = ttnn.bfloat16
    return [
        (cs, bf16, cs_pages, None),
        (rot, bf16, 16, None),
        (trans, bf16, 1, None),
        (ext, bf16, ROPE_K * 4, None),
        (rope_in, bf16, rope_in_pages, None),
    ]


def _q_cbs(plan, kb_q, rope_rows, dtypes, interm_dtype):
    """(index, dtype, pages, page_size) of every Q-group CB: the single source of their sizes (budget and program)."""
    out_rows, out_depth = q_out_chunks(plan.Rb, rope_rows if plan.rope else plan.Rb)
    cbs = [
        (CB_QR_BLOCK, dtypes["qr"], DEPTH_Q * plan.Rb * kb_q, None),
        (CB_WQB_BLOCK, dtypes["weight"], wqb_depth() * kb_q * plan.C, None),
        (CB_Q_INTERM, interm_dtype, plan.Rb * plan.C, None),
        (CB_Q_OUT, ttnn.bfloat8_b, out_depth * out_rows * plan.C, None),
    ]
    if plan.rope:
        cbs += _rope_cbs(
            CB_Q_ROPE_CS,
            CB_Q_ROT,
            CB_Q_TRANS,
            CB_Q_ROT_EXT,
            CB_Q_ROPE_IN,
            out_depth * 4 * out_rows,
            out_rows * plan.C // 4 * ROPE_K,
        )
    return cbs


def wqb_depth():
    """cb_wqb_block depth (K-blocks): the streaming slots when wq_b is streamed with transaction ids, else DEPTH_Q."""
    if WQB_ON_WRITER:
        return DEPTH_WQB
    return WQB_READ_AHEAD if WQB_READ_AHEAD > 1 else DEPTH_Q


def q_out_chunks(Rb, rows):
    """(rows per chunk, chunks in flight) of the Q output and the rope cos / sin stream: nope writes the whole block."""
    return rows, min(DEPTH_ROPE, Rb // rows)


def _a_cbs(plan, dtypes):
    """(index, dtype, pages, page_size) of every locally allocated A-group CB (the exchange CBs live in the per-call
    scratch): the single source of their sizes (budget and program)."""
    R, Hw, f32 = plan.R, plan.Hw, ttnn.float32
    cbs = [
        (CB_HIDDEN_BAND, dtypes["act"], R * plan.Kt_a, None),
        (CB_WK_BLOCK, dtypes["weight"], DEPTH_A * plan.kb_a * 4, None),
        (CB_WP_BLOCK, dtypes["wp"], plan.depth_wp * plan.kb_a * Hw, None),
        (CB_META, ttnn.uint32, 1, META_STRIDE),
        (CB_GAMMA, dtypes["affine"], 4, None),
        (CB_BETA, dtypes["affine"], 4, None),
        (CB_REDUCE_SCALER, ttnn.bfloat16, 1, None),
        (CB_K_PARTIAL, f32, R * 4, None),
        (CB_W_PARTIAL, f32, R * Hw, None),
        (CB_K_SUM, f32, R * 4, None),
        (CB_K_CENT, f32, R * 4, None),
        # mean, var and rstd pushes never wrap: the rstd read is indexed (Col broadcast, WaitUpfront)
        (CB_LN_STAT, f32, 3 * R, None),
        (CB_K_CACHE, ttnn.bfloat8_b, R * 4, None),
        (CB_WEIGHTS_OUT, ttnn.bfloat16, R * Hw, None),
        (CB_META_WRITER, ttnn.uint32, 1, 3 * META_STRIDE),
    ]
    if plan.rope:
        # cb_k_norm is pushed once per call (indexed reads must not wrap, unlike the reused cb_k_sum / cb_k_cent)
        cbs += [(CB_K_NORM, f32, R * 4, None)]
        cbs += _rope_cbs(CB_A_ROPE_CS, CB_A_ROT, CB_A_TRANS, CB_A_ROT_EXT, CB_A_ROPE_IN, 4 * R, ROPE_K * R)
    return cbs


def _cb_bytes(table):
    return sum(pages * (page or ttnn.tile_size(dt)) for _, dt, pages, page in table)


class Plan:
    """Geometry of one call shape: every block extent and core assignment, derived from the knobs above."""

    def __init__(self, mesh, *, S, Hs, Q, H, sp_axis, ring, num_links, dtypes, rope=False):
        self.mesh = mesh
        self.mesh_shape = tuple(mesh.shape)
        self.sp_axis = sp_axis
        self.coords_st, self.groups = tp_groups(self.mesh_shape, sp_axis)
        self.sp, self.G = len(self.groups), len(self.groups[0])
        self.ring = bool(ring) and self.G >= 3
        self.L = num_links
        self.S, self.Hs, self.Q, self.H = S, Hs, Q, H
        self.rope = bool(rope)
        self.S_t = S // 32
        self.Rb = self.S_t // self.G
        self.Kt_a, self.Kt_q = Hs // 32, Q // 32
        self.Nq_t, self.Hw = 4 * H, H // 32
        self.E = 4 + self.Hw

        grid = mesh.compute_with_storage_grid_size()
        self.gx, self.gy = grid.x, grid.y
        qx, qy_max = Q_GRID
        assert qx < self.gx and qy_max + 1 <= self.gy, "Q rectangle does not fit the grid"
        # Columns split over whole rows of Q cores; rope_hadamard keeps every head (4 columns) on one core.
        unit = 4 if self.rope else 1
        fits_q = [n for n in range(qx, qx * qy_max + 1, qx) if self.Nq_t % n == 0 and (self.Nq_t // n) % unit == 0]
        assert fits_q, f"{self.Nq_t} q columns do not split over whole Q rows"
        self.num_q = max(fits_q)
        qy = self.num_q // qx
        self.C = self.Nq_t // self.num_q
        self.q_cores = [ttnn.CoreCoord(x, 1 + y) for y in range(qy) for x in range(qx)]
        banks = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM).num_banks
        per_bank = self.Nq_t // banks
        stride_ok = not self.rope and self.Nq_t % banks == 0 and per_bank % self.C == 0
        if Q_COL_MAP == "bank_spread":
            stride_ok = stride_ok and self.num_q % banks == 0
        self.col_stride = banks if Q_COL_MAP != "contiguous" and stride_ok else 1
        if self.col_stride == 1:
            self.q_n0 = [i * self.C for i in range(self.num_q)]
        elif Q_COL_MAP == "bank_stride":
            self.q_n0 = [(i * self.C % per_bank) * banks + i * self.C // per_bank for i in range(self.num_q)]
        else:
            self.q_n0 = [(i // banks) * self.C * banks + i % banks for i in range(self.num_q)]
        self.q_crs = _rect(0, 1, qx - 1, qy)
        self.kb_a = _largest_divisor_le(self.Kt_a, KB_A_MAX)

        # A cells: the region right of the Q rectangle, rows 1 .. gy - 1, column-major.
        a_x0, a_h = qx, self.gy - 1
        a_cells_max = a_region_cells(self.gx, self.gy)
        self.R = -(-self.S_t // min(self.S_t, a_cells_max))
        used = -(-self.S_t // self.R)
        aw = -(-used // a_h)
        ah = -(-used // aw)
        self.cells = [ttnn.CoreCoord(a_x0 + c // ah, 1 + c % ah) for c in range(aw * ah)]
        self.cells_crs = _rect(a_x0, 1, a_x0 + aw - 1, ah)
        self.num_cells = len(self.cells)
        assert self.R <= self.Rb, "a cell's rows must not span more than two TP ranks (chain ordering)"

        x0 = self.gx // 2 - self.L
        num_kb_q = self.Kt_q // _largest_divisor_le(self.Kt_q, KB_Q_MAX)  # upper bound before the L1 clamp below
        qr_rounds = num_kb_q + (2 + self.Rb if self.rope else 0)
        kw_rounds = 2 * (self.Kt_a // self.kb_a) + (2 if self.rope else 0)
        # qr senders: the row below the Q rectangle when the grid has one, else the port row's left corner.
        free_row = Q_GRID[1] + 1
        if free_row < self.gy:
            n = max(1, min(QR_SENDERS_MAX, qx, qr_rounds))
            self.qr_senders = [ttnn.CoreCoord(x, free_row) for x in range(n)]
        else:
            self.qr_senders = [ttnn.CoreCoord(0, 0)]
        n = max(1, min(KW_SENDERS_MAX, self.gx - (x0 + 2 * self.L), kw_rounds))
        self.kw_senders = [ttnn.CoreCoord(self.gx - n + i, 0) for i in range(n)]
        self.ports = {(d, l): ttnn.CoreCoord(x0 + 2 * l + d, 0) for l in range(self.L) for d in (FWD, BWD)}
        self.ports_crs = _crs(list(self.ports.values()))
        self.mailbox_slots = -(-self.num_cells // self.L)
        self.slot_tiles = max(4, self.Hw)

        # L1 budget per core: the CB region below the per-call exchange scratch (MeshResources are already allocated
        # when a Plan is built, so free_l1 excludes them).
        x_tile = ttnn.tile_size(EXCHANGE_DTYPE)
        self.scratch_tiles = 3 * self.R * self.E
        free_l1 = ttnn.get_memory_view(mesh, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
        budget = free_l1 - L1_RESERVE - self.scratch_tiles * x_tile
        # Mechanism cap (op_design.md): kb_q is the largest divisor of Kt_q <= KB_Q_MAX whose Q footprint fits
        # (interm at its widest, fp32); then rope_rows the largest divisor of Rb <= ROPE_ROWS_MAX that still fits.
        rope_rows_opts = [d for d in range(min(self.Rb, ROPE_ROWS_MAX), 0, -1) if self.Rb % d == 0]
        fits = [
            (d, rr)
            for d in range(1, KB_Q_MAX + 1)
            for rr in (rope_rows_opts if self.rope else [self.Rb])
            if self.Kt_q % d == 0 and _cb_bytes(_q_cbs(self, d, rr, dtypes, ttnn.float32)) <= budget
        ]
        if not fits:
            raise ValueError(f"indexer_fused: the Q block (Rb={self.Rb}, C={self.C}) does not fit L1")
        self.kb_q, self.rope_rows = max(fits)
        num_kb_a = self.Kt_a // self.kb_a
        self.depth_wp = DEPTH_A
        if EARLY_K_RELAY:
            for d in range(max(DEPTH_A, min(DEPTH_WP_MAX, num_kb_a)), DEPTH_A, -1):
                self.depth_wp = d
                if _cb_bytes(_a_cbs(self, dtypes)) <= budget:
                    break
                self.depth_wp = DEPTH_A
        if _cb_bytes(_a_cbs(self, dtypes)) > budget:
            raise ValueError(f"indexer_fused: the A band (R={self.R}, Kt_a={self.Kt_a}) does not fit L1")

    def rows_of(self, c):
        r0 = c * self.R
        return r0, max(0, min(self.R, self.S_t - r0))

    def neighbours(self, coord):
        """(fwd coord or None, bwd coord or None) along this chip's TP group."""
        s, t = self.coords_st[coord]
        grp = self.groups[s]
        if self.ring:
            return grp[(t + 1) % self.G], grp[(t - 1) % self.G]
        return (grp[t + 1] if t + 1 < self.G else None), (grp[t - 1] if t > 0 else None)


def a_region_cells(gx, gy):
    """Cells of the A region (right of the Q rectangle, rows 1 .. gy - 1): the upper bound on A cells."""
    return (gx - Q_GRID[0]) * (gy - 1)


class MeshResources:
    """Per-mesh persistent state, independent of the call shape: the four arrival counters on the whole A region, the
    port ready counter and the port mailboxes on the whole port row. Created once per mesh (zeroed, one synchronize)
    and never freed by a later call; every call re-arms what it consumed."""

    def __init__(self, mesh):
        import torch  # host-side only

        grid = mesh.compute_with_storage_grid_size()
        gx, gy = grid.x, grid.y
        a_crs = _rect(Q_GRID[0], 1, gx - 1, gy - 1)
        port_row = _rect(0, 0, gx - 1, 0)
        words = a_region_cells(gx, gy) * MAILBOX_SLOT_BYTES // 4
        mb_mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(port_row, (1, words), ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.mailbox = ttnn.from_torch(
            torch.zeros(gx, words, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=mb_mc,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.arrive_sems = [ttnn.create_global_semaphore(mesh, a_crs, 0) for _ in range(4)]
        self.ready_sem = ttnn.create_global_semaphore(mesh, port_row, 0)
        ttnn.synchronize_device(mesh)  # every counter is zero before any chip's first call increments a neighbour's

    @property
    def arrive_addrs(self):
        """[(k, fwd), (k, bwd), (w, fwd), (w, bwd)]"""
        return [int(ttnn.get_global_semaphore_address(s)) for s in self.arrive_sems]

    @property
    def ready_addr(self):
        return int(ttnn.get_global_semaphore_address(self.ready_sem))

    @property
    def mailbox_addr(self):
        return int(self.mailbox.buffer_address())


class Exchange:
    """Per-call exchange scratch on the A cells: the send entries and the four landing zones, one L1 height-sharded
    buffer at the same address on every chip (one mesh allocation). An op intermediate: allocated by the call, freed
    when the caller drops it; the ready fence keeps every neighbour's writes inside this call's program."""

    def __init__(self, plan: Plan):
        R, E, Hw = plan.R, plan.E, plan.Hw
        self.x_tile = ttnn.tile_size(EXCHANGE_DTYPE)
        self.off_send = 0
        self.off_land = {
            (0, FWD): R * E,
            (0, BWD): R * E + 4 * R,
            (1, FWD): R * E + 8 * R,
            (1, BWD): R * E + 8 * R + Hw * R,
        }
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(plan.cells_crs, (plan.scratch_tiles * 32, 32), ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.scratch = ttnn.allocate_tensor_on_device(
            ttnn.Shape([plan.num_cells * plan.scratch_tiles * 32, 32]), EXCHANGE_DTYPE, ttnn.TILE_LAYOUT, plan.mesh, mc
        )

    @property
    def scratch_addr(self):
        return int(self.scratch.buffer_address())

    def landing_addr(self, part, d):
        return self.scratch_addr + self.off_land[(part, d)] * self.x_tile

    @property
    def send_addr(self):
        return self.scratch_addr + self.off_send * self.x_tile


def _cb(idx, dtype, pages, crs, page_size=None):
    page = page_size or ttnn.tile_size(dtype)
    return ttnn.CBDescriptor(
        total_size=pages * page,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)],
    )


def _ta(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _subblock(rows, cols, limit):
    sb_w = _largest_divisor_le(cols, limit)
    sb_h = _largest_divisor_le(rows, max(1, limit // sb_w))
    return sb_h, sb_w


def _sender_config(senders):
    if len(senders) == 1:
        return ttnn.McastExplicitFixedSenderConfig(senders)
    return ttnn.McastRotatingSenderConfig(_crs(senders), sender_order=ttnn.McastCoreOrder.RowMajor)


def _dm(risc, noc):
    return ttnn.DataMovementConfigDescriptor(processor=risc, noc=noc)


def _other_noc(noc):
    return ttnn.NOC.NOC_0 if noc == ttnn.NOC.NOC_1 else ttnn.NOC.NOC_1


def _mcs_split(
    mesh, program, cbs, sems, *, prefix, sender, receivers, noc, inj, rd_src, recv, classes, stage_dtypes, first_id
):
    """Turn one channel into the split credit-ahead stream: `inj` becomes the multicast half (mcs_sender.cpp), a new
    reader half (rd_src, same CT / common args as the injector) runs on the injector's other RISC, `recv` gets the
    MCS_<prefix>_* defines. classes: (count, tiles, tile_bytes, land_cb, recv_depth, stage_cb, stage_define)."""
    assert len(classes) <= 4
    virt = lambda c: mesh.worker_core_from_logical_core(c)
    group = _crs([sender]).merge(_crs(receivers))
    ring = MCS_LOOKAHEAD + 1
    credit = first_id
    data = first_id + ring
    total = sum(c[0] for c in classes)
    sig_cb = CB_MCS_QR_SIG if prefix == "QR" else CB_MCS_KW_SIG
    sender_crs = _crs([sender])
    if not MCS_HELPER:
        for i in range(ring + 1):
            sems.append(ttnn.SemaphoreDescriptor(id=first_id + i, core_ranges=group, initial_value=0))
        cbs.append(_cb(sig_cb, ttnn.uint32, total + 1, sender_crs, page_size=16))
    sc = []
    defines = []
    for (count, tiles, tile_bytes, land_cb, recv_depth, stage_cb, stage_define), dt in zip(classes, stage_dtypes):
        depth = 1 if count == 1 else max(2, min(MCS_STAGE, count))
        cbs.append(_cb(stage_cb, dt, depth * tiles, sender_crs))
        sc.append([count, tiles * tile_bytes, land_cb, recv_depth, stage_cb, tiles])
        defines += [(f"{stage_define}_CB", str(stage_cb)), (f"{stage_define}_DEPTH", str(depth))]
    pad = sc + [sc[0]] * (4 - len(sc))
    xs = [virt(c).x for c in receivers]
    ys = [virt(c).y for c in receivers]
    lo, hi = (min(xs), min(ys)), (max(xs), max(ys))
    rect = [hi[0], hi[1], lo[0], lo[1]] if noc == ttnn.NOC.NOC_1 else [lo[0], lo[1], hi[0], hi[1]]
    rd = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / rd_src),
        core_ranges=sender_crs,
        compile_time_args=list(inj.compile_time_args),
        common_runtime_args=list(inj.common_runtime_args),
        config=_dm(ttnn.DataMovementProcessor.RISCV_0, _other_noc(noc)),
    )
    rd.defines = defines
    if MCS_HELPER:
        inj.kernel_source = str(KERNEL_DIR / "mcs_helper_sender.cpp")
        inj.compile_time_args = [len(classes)] + sum(pad, [])
        inj.common_runtime_args = []
        if prefix == "KW":
            inj.defines = list(inj.defines) + [("MCS_CH_KW", "1")]
        return rd, first_id
    inj.kernel_source = str(KERNEL_DIR / "mcs_sender.cpp")
    inj.compile_time_args = [len(classes), len(receivers), credit, ring, data, sig_cb] + sum(pad, [])
    inj.common_runtime_args = []
    rt = ttnn.RuntimeArgs()
    rt[sender.x][sender.y] = rect
    inj.runtime_args = rt
    sv = virt(sender)
    recv.defines = list(recv.defines) + [
        (f"MCS_{prefix}", "1"),
        (f"MCS_{prefix}_SX", str(sv.x)),
        (f"MCS_{prefix}_SY", str(sv.y)),
        (f"MCS_{prefix}_CREDIT", str(credit)),
        (f"MCS_{prefix}_RING", str(ring)),
        (f"MCS_{prefix}_LOOKAHEAD", str(MCS_LOOKAHEAD)),
        (f"MCS_{prefix}_DATA", str(data)),
    ]
    return rd, data + 1


def create_mesh_program_descriptor(
    plan: Plan,
    res: MeshResources,
    xch: Exchange,
    *,
    hidden,
    qr,
    wk,
    gamma,
    beta,
    wq_b,
    wp,
    cache,
    slot,
    kv,
    valid,
    q_out,
    w_out,
    layer_idx,
    num_layers,
    epsilon,
    math_fidelity,
    fp32_dest_acc_en,
    cos=None,
    sin=None,
    trans=None,
    rot=None,
):
    mesh = plan.mesh
    R, Hw, E = plan.R, plan.Hw, plan.E
    tile = ttnn.tile_size
    bf16, bf8, f32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
    q_inj_crs = _crs(plan.qr_senders)
    kw_inj_crs = _crs(plan.kw_senders)
    q_group = q_inj_crs.merge(plan.q_crs)
    a_group = kw_inj_crs.merge(plan.cells_crs)
    pos_page = int(kv.buffer_aligned_page_size())
    virt = lambda c: mesh.worker_core_from_logical_core(c)
    q_fp32 = fp32_dest_acc_en or Q_FP32_ACCUMULATE
    q_interm_dtype = f32 if q_fp32 else bf16
    q_dest_limit = 4 if q_fp32 else 8
    # rope_hadamard: one head (4 tiles) per subblock row, so the rope stage's unit-major output is row-major
    q_sb_h, q_sb_w = (1, 4) if plan.rope else _subblock(plan.Rb, plan.C, q_dest_limit)
    rope = int(plan.rope)
    # nope: placeholder accessors (never constructed by the kernels) and zero addresses
    rope_t = (
        {"cos": cos, "sin": sin, "trans": trans, "rot": rot}
        if plan.rope
        else dict.fromkeys(("cos", "sin", "trans", "rot"), gamma)
    )
    rope_addr = {k: (v.buffer_address() if plan.rope else 0) for k, v in rope_t.items()}
    rope_tile = tile(bf16)
    num_kb_q = plan.Kt_q // plan.kb_q
    eps_bits = _f32_bits(epsilon)
    T_local_tiles = int(cache.shape[2]) // 32
    payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
    arrive = res.arrive_addrs

    # port reader: position scratch + per served cell (x, y, count, served) + per entry (src, bytes, landing, sem)
    port_meta_bytes = META_STRIDE + plan.mailbox_slots * 16 * (1 + 2 * R)
    dtypes = call_dtypes(hidden, qr, wk, wp, gamma)
    # Q group (+ the qr injector, whose cb_qr_block is the multicast staging slot at the same address); A group
    # (+ the [wk | wp] injector, staging slots at the receivers' addresses)
    cbs = [
        _cb(i, dt, n, q_group, ps) for i, dt, n, ps in _q_cbs(plan, plan.kb_q, plan.rope_rows, dtypes, q_interm_dtype)
    ]
    q_out_rows, q_out_depth = q_out_chunks(plan.Rb, plan.rope_rows)
    cbs += [_cb(i, dt, n, a_group, ps) for i, dt, n, ps in _a_cbs(plan, dtypes)]
    cbs += [
        # exchange scratch (per call, same address on every chip)
        ttnn.cb_descriptor_from_sharded_tensor(
            CB_KW_SEND, xch.scratch, xch.off_send * xch.x_tile, R * E * xch.x_tile, plan.cells_crs
        ),
    ]
    for (part, d), idx in (
        ((0, FWD), CB_LAND_K_FWD),
        ((0, BWD), CB_LAND_K_BWD),
        ((1, FWD), CB_LAND_W_FWD),
        ((1, BWD), CB_LAND_W_BWD),
    ):
        n = R * (4 if part == 0 else Hw)
        cbs.append(
            ttnn.cb_descriptor_from_sharded_tensor(
                idx, xch.scratch, xch.off_land[(part, d)] * xch.x_tile, n * xch.x_tile, plan.cells_crs
            )
        )
    cbs += [
        _cb(CB_PORT_STAGE, EXCHANGE_DTYPE, DEPTH_PORT * plan.slot_tiles, plan.ports_crs),
        _cb(CB_PORT_DESC, ttnn.uint32, DEPTH_PORT, plan.ports_crs, page_size=DESC_BYTES),
        _cb(CB_PORT_META, ttnn.uint32, 1, plan.ports_crs, page_size=port_meta_bytes),
    ]

    geo_ct = [plan.S_t, plan.Rb, plan.G, int(plan.ring), plan.sp, plan.S]
    port_coords = []
    for l in range(plan.L):
        for d in (FWD, BWD):
            v = virt(plan.ports[(d, l)])
            port_coords += [v.x, v.y]
    cell_coords = []
    for c in plan.cells:
        v = virt(c)
        cell_coords += [v.x, v.y]

    mesh_desc = ttnn.MeshProgramDescriptor()
    for coord, (s, t) in sorted(plan.coords_st.items()):
        program = ttnn.ProgramDescriptor()
        program.cbs = cbs
        fwd_peer, bwd_peer = plan.neighbours(coord)
        peers = {FWD: fwd_peer, BWD: bwd_peer}

        # ---- Q group ----
        qr_inj = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qr_injector.cpp"),
            core_ranges=q_inj_crs,
            compile_time_args=[CB_QR_BLOCK, plan.Rb, plan.kb_q, plan.Kt_q, tile(qr.dtype), DEPTH_Q]
            + [rope, CB_Q_ROPE_CS, CB_Q_ROT, CB_Q_TRANS, rope_tile, plan.S, plan.sp, pos_page]
            + [q_out_rows, q_out_depth]
            + _ta(qr)
            + _ta(kv)
            + sum((_ta(rope_t[k]) for k in ("cos", "sin", "rot", "trans")), []),
            common_runtime_args=[qr.buffer_address(), kv.buffer_address()]
            + [rope_addr[k] for k in ("cos", "sin", "rot", "trans")]
            + [t, s],
            config=_dm(ttnn.DataMovementProcessor.RISCV_1, QR_MCAST_NOC),
        )
        q_rt = ttnn.RuntimeArgs()
        for i, c in enumerate(plan.q_cores):
            q_rt[c.x][c.y] = [plan.q_n0[i]]
        q_reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "q_reader.cpp"),
            core_ranges=plan.q_crs,
            compile_time_args=[
                CB_QR_BLOCK,
                CB_WQB_BLOCK,
                plan.Rb,
                plan.kb_q,
                plan.C,
                plan.Kt_q,
                plan.Nq_t,
                tile(wq_b.dtype),
                rope,
                CB_Q_ROPE_CS,
                CB_Q_ROT,
                CB_Q_TRANS,
                q_out_rows,
                int(WQB_ON_WRITER),
                WQB_READ_AHEAD,
                plan.col_stride,
            ]
            + _ta(wq_b),
            common_runtime_args=[wq_b.buffer_address()],
            runtime_args=q_rt,
            config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
        )
        q_compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "q_compute.cpp"),
            core_ranges=plan.q_crs,
            compile_time_args=[
                CB_QR_BLOCK,
                CB_WQB_BLOCK,
                CB_Q_INTERM,
                CB_Q_OUT,
                plan.Rb,
                plan.C,
                plan.kb_q,
                num_kb_q,
                q_sb_h,
                q_sb_w,
                rope,
                CB_Q_ROPE_CS,
                CB_Q_ROT,
                CB_Q_TRANS,
                CB_Q_ROT_EXT,
                CB_Q_ROPE_IN,
                plan.rope_rows,
            ],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=math_fidelity, fp32_dest_acc_en=q_fp32, math_approx_mode=False
            ),
        )
        q_writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "q_writer.cpp"),
            core_ranges=plan.q_crs,
            compile_time_args=[CB_Q_OUT, plan.Rb, plan.C, q_sb_h, q_sb_w, tile(bf8), q_out_rows]
            + [int(WQB_ON_WRITER), CB_WQB_BLOCK, plan.kb_q, plan.Nq_t, num_kb_q, tile(wq_b.dtype), DEPTH_WQB]
            + [plan.col_stride]
            + _ta(q_out)
            + _ta(wq_b),
            common_runtime_args=[q_out.buffer_address(), wq_b.buffer_address()],
            runtime_args=q_rt,
            config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
        )

        # ---- A group ----
        kw_inj = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "wkwp_injector.cpp"),
            core_ranges=kw_inj_crs,
            compile_time_args=[
                CB_WK_BLOCK,
                CB_WP_BLOCK,
                plan.kb_a,
                plan.Kt_a,
                Hw,
                tile(wk.dtype),
                tile(wp.dtype),
                DEPTH_A,
                rope,
                CB_A_ROT,
                CB_A_TRANS,
                rope_tile,
                plan.depth_wp,
            ]
            + _ta(wk)
            + _ta(wp)
            + _ta(rope_t["rot"])
            + _ta(rope_t["trans"]),
            common_runtime_args=[wk.buffer_address(), wp.buffer_address(), rope_addr["rot"], rope_addr["trans"]],
            config=_dm(ttnn.DataMovementProcessor.RISCV_1, KW_MCAST_NOC),
        )
        a_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for c, core in enumerate(plan.cells):
            r0, rows = plan.rows_of(c)
            a_rt[core.x][core.y] = [r0, rows]
            w_rt[core.x][core.y] = [r0, rows, c]
        a_reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "indexer_fused_reader.cpp"),
            core_ranges=plan.cells_crs,
            compile_time_args=[
                CB_HIDDEN_BAND,
                CB_WK_BLOCK,
                CB_WP_BLOCK,
                CB_META,
                CB_GAMMA,
                CB_BETA,
                CB_REDUCE_SCALER,
                R,
                plan.Kt_a,
                plan.kb_a,
                Hw,
            ]
            + geo_ct
            + [tile(hidden.dtype), tile(gamma.dtype), pos_page]
            + [rope, CB_A_ROPE_CS, CB_A_ROT, CB_A_TRANS, rope_tile]
            + _ta(hidden)
            + _ta(gamma)
            + _ta(beta)
            + _ta(kv)
            + _ta(rope_t["cos"])
            + _ta(rope_t["sin"]),
            common_runtime_args=[
                hidden.buffer_address(),
                gamma.buffer_address(),
                beta.buffer_address(),
                kv.buffer_address(),
                t,
                s,
            ]
            + [rope_addr["cos"], rope_addr["sin"]],
            runtime_args=a_rt,
            config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
        )
        unpack_modes = [ttnn.UnpackToDestMode.Default] * 64
        unpack_modes[CB_K_PARTIAL] = ttnn.UnpackToDestMode.UnpackToDestFp32
        unpack_modes[CB_W_PARTIAL] = ttnn.UnpackToDestMode.UnpackToDestFp32
        a_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=math_fidelity, fp32_dest_acc_en=True, math_approx_mode=False)
        a_cfg.unpack_to_dest_mode = unpack_modes
        a_compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "indexer_fused_compute.cpp"),
            core_ranges=plan.cells_crs,
            compile_time_args=[
                CB_HIDDEN_BAND,
                CB_WK_BLOCK,
                CB_WP_BLOCK,
                CB_META,
                CB_GAMMA,
                CB_BETA,
                CB_REDUCE_SCALER,
                CB_LAND_K_FWD,
                CB_K_PARTIAL,
                CB_W_PARTIAL,
                CB_KW_SEND,
                CB_K_SUM,
                CB_K_CENT,
                CB_LN_STAT,
                CB_K_CACHE,
                CB_WEIGHTS_OUT,
                R,
                plan.Kt_a,
                plan.kb_a,
                Hw,
                plan.S_t,
                plan.Rb,
                plan.G,
                int(plan.ring),
                eps_bits,
                rope,
                CB_A_ROPE_CS,
                CB_A_ROT,
                CB_A_TRANS,
                CB_A_ROT_EXT,
                CB_A_ROPE_IN,
                CB_K_NORM,
                int(EARLY_K_RELAY),
            ],
            common_runtime_args=[t],
            runtime_args=a_rt,
            config=a_cfg,
        )
        a_writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "indexer_fused_writer.cpp"),
            core_ranges=plan.cells_crs,
            compile_time_args=[CB_KW_SEND, CB_K_CACHE, CB_WEIGHTS_OUT, CB_META_WRITER, R, Hw]
            + geo_ct
            + [plan.L, tile(bf8), tile(bf16), pos_page, T_local_tiles, MAILBOX_SLOT_BYTES, META_STRIDE]
            + [CB_LAND_K_FWD, int(EARLY_K_RELAY)]
            + _ta(cache)
            + _ta(w_out)
            + _ta(kv),
            common_runtime_args=[
                cache.buffer_address(),
                w_out.buffer_address(),
                slot.buffer_address(),
                kv.buffer_address(),
                valid.buffer_address(),
                layer_idx,
                num_layers,
                t,
                s,
                res.mailbox_addr,
            ]
            + arrive
            + port_coords,
            runtime_args=w_rt,
            config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
        )

        # Multicast channels first (their semaphore ids), then the fabric connections.
        program.semaphores = []
        next_id = 0
        if not MCS_HELPER:
            if not MCS_QR or MCS_HELPER:
                mc_qr = ttnn.Mcast(
                    mesh,
                    ttnn.McastConfig(noc=QR_MCAST_NOC, handshake=True),
                    plan.q_crs,
                    plan.num_q,
                    _sender_config(plan.qr_senders),
                )
                mc_qr.attach(program, "qr", [qr_inj, q_reader], next_id)
                next_id = mc_qr.next_semaphore_id()
            if not MCS_KW or MCS_HELPER:
                mc_kw = ttnn.Mcast(
                    mesh,
                    ttnn.McastConfig(noc=KW_MCAST_NOC, handshake=True),
                    plan.cells_crs,
                    plan.num_cells,
                    _sender_config(plan.kw_senders),
                )
                mc_kw.attach(program, "kw", [kw_inj, a_reader], next_id)
                next_id = mc_kw.next_semaphore_id()
        mcs_kernels = []
        if MCS_TRID and not MCS_QR:
            qr_inj.defines = list(qr_inj.defines) + [("MCS_TRID", "1")]
        if MCS_TRID_KW and not MCS_KW:
            kw_inj.defines = list(kw_inj.defines) + [("MCS_TRID", "1")]
        mcs_sems = list(program.semaphores)
        mcs_cbs = list(program.cbs)
        if MCS_QR:
            assert len(plan.qr_senders) == 1
            qcls = [
                (num_kb_q, plan.Rb * plan.kb_q, tile(qr.dtype), CB_QR_BLOCK, DEPTH_Q, CB_MCS_QR_STAGE, "MCS_QR_STAGE")
            ]
            qdt = [qr.dtype]
            if plan.rope:
                qcls += [
                    (1, 16, rope_tile, CB_Q_ROT, 1, CB_MCS_QR_ROT, "MCS_QR_ROT_STAGE"),
                    (1, 1, rope_tile, CB_Q_TRANS, 1, CB_MCS_QR_TRANS, "MCS_QR_TRANS_STAGE"),
                    (
                        plan.Rb // plan.rope_rows,
                        4 * plan.rope_rows,
                        rope_tile,
                        CB_Q_ROPE_CS,
                        q_out_depth,
                        CB_MCS_QR_CS,
                        "MCS_QR_CS_STAGE",
                    ),
                ]
                qdt += [bf16] * 3
            rd, next_id = _mcs_split(
                mesh,
                program,
                mcs_cbs,
                mcs_sems,
                prefix="QR",
                sender=plan.qr_senders[0],
                receivers=plan.q_cores,
                noc=QR_MCAST_NOC,
                inj=qr_inj,
                rd_src="mcs_qr_reader.cpp",
                recv=q_reader,
                classes=qcls,
                stage_dtypes=qdt,
                first_id=next_id,
            )
            mcs_kernels.append(rd)
        if MCS_KW:
            assert len(plan.kw_senders) == 1
            nkb_a = plan.Kt_a // plan.kb_a
            kcls = [
                (nkb_a, plan.kb_a * 4, tile(wk.dtype), CB_WK_BLOCK, DEPTH_A, CB_MCS_WK_STAGE, "MCS_WK_STAGE"),
                (nkb_a, plan.kb_a * Hw, tile(wp.dtype), CB_WP_BLOCK, plan.depth_wp, CB_MCS_WP_STAGE, "MCS_WP_STAGE"),
            ]
            kdt = [wk.dtype, wp.dtype]
            if plan.rope:
                kcls += [
                    (1, 16, rope_tile, CB_A_ROT, 1, CB_MCS_KW_ROT, "MCS_KW_ROT_STAGE"),
                    (1, 1, rope_tile, CB_A_TRANS, 1, CB_MCS_KW_TRANS, "MCS_KW_TRANS_STAGE"),
                ]
                kdt += [bf16] * 2
            rd, next_id = _mcs_split(
                mesh,
                program,
                mcs_cbs,
                mcs_sems,
                prefix="KW",
                sender=plan.kw_senders[0],
                receivers=plan.cells,
                noc=KW_MCAST_NOC,
                inj=kw_inj,
                rd_src="mcs_kw_reader.cpp",
                recv=a_reader,
                classes=kcls,
                stage_dtypes=kdt,
                first_id=next_id,
            )
            mcs_kernels.append(rd)
        if MCS_HELPER:
            program.cbs = mcs_cbs
            if not MCS_QR or MCS_HELPER:
                mc_qr = ttnn.Mcast(
                    mesh,
                    ttnn.McastConfig(noc=QR_MCAST_NOC, handshake=True),
                    plan.q_crs,
                    plan.num_q,
                    _sender_config(plan.qr_senders),
                )
                mc_qr.attach(program, "qr", [qr_inj, q_reader], next_id)
                next_id = mc_qr.next_semaphore_id()
            if not MCS_KW or MCS_HELPER:
                mc_kw = ttnn.Mcast(
                    mesh,
                    ttnn.McastConfig(noc=KW_MCAST_NOC, handshake=True),
                    plan.cells_crs,
                    plan.num_cells,
                    _sender_config(plan.kw_senders),
                )
                mc_kw.attach(program, "kw", [kw_inj, a_reader], next_id)
                next_id = mc_kw.next_semaphore_id()
        else:
            program.semaphores = mcs_sems
            program.cbs = mcs_cbs

        pr_rt, ps_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        layout = []
        for (d, l), core in sorted(plan.ports.items()):
            peer = peers[d]
            active = int(peer is not None)
            pr_rt[core.x][core.y] = [d, l, active]
            if not active:
                ps_rt[core.x][core.y] = [0]
                layout.append((d, l, 0))
                continue
            opp = virt(plan.ports[(1 - d, l)])
            pn = _node(mesh, peer)
            link_ids = ttnn.get_forwarding_link_indices(mesh, _node(mesh, coord), pn)
            args = [1, res.ready_addr, opp.x, opp.y, int(pn.chip_id), int(pn.mesh_id)]
            args += list(ttnn.setup_fabric_connection(mesh, _node(mesh, coord), pn, link_ids[l], program, core))
            ps_rt[core.x][core.y] = args
            layout.append((d, l, len(args)))
        # ---- ports ----
        port_reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "port_reader.cpp"),
            core_ranges=plan.ports_crs,
            compile_time_args=[CB_PORT_STAGE, CB_PORT_DESC, CB_PORT_META, R, Hw]
            + geo_ct
            + [plan.L, xch.x_tile, plan.slot_tiles, pos_page, MAILBOX_SLOT_BYTES, META_STRIDE, DEPTH_PORT]
            + [int(EARLY_K_RELAY)]
            + _ta(kv),
            common_runtime_args=[kv.buffer_address(), t, s, res.mailbox_addr, xch.send_addr]
            + [xch.landing_addr(part, d) for part in (0, 1) for d in (FWD, BWD)]
            + arrive
            + [plan.num_cells]
            + cell_coords,
            runtime_args=pr_rt,
            config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
        )
        port_sender = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "port_sender.cpp"),
            core_ranges=plan.ports_crs,
            compile_time_args=[CB_PORT_STAGE, CB_PORT_DESC, payload, plan.slot_tiles, xch.x_tile, DEPTH_PORT],
            runtime_args=ps_rt,
            config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
        )

        program.kernels = [qr_inj, q_reader, q_compute, q_writer, kw_inj, a_reader, a_compute, a_writer]
        program.kernels += [port_reader, port_sender] + mcs_kernels
        if ABLATE:
            abl = [(f"IF_ABL_{a.upper()}", "1") for a in sorted(ABLATE)]
            for k in program.kernels:
                k.defines = list(k.defines) + abl
        program.custom_program_hash = _hash(
            (
                "indexer_fused_mcs",
                coord,
                plan.mesh_shape,
                plan.sp_axis,
                plan.S,
                plan.Hs,
                plan.Q,
                plan.H,
                plan.ring,
                plan.L,
                str(hidden.dtype),
                str(qr.dtype),
                str(wk.dtype),
                str(wq_b.dtype),
                str(wp.dtype),
                str(gamma.dtype),
                str(beta.dtype),
                tuple(cache.shape),
                repr(cache.memory_config()),
                pos_page,
                str(math_fidelity),
                fp32_dest_acc_en,
                eps_bits,
                T_local_tiles,
                tuple(layout),
                Q_GRID,
                KB_Q_MAX,
                KB_A_MAX,
                DEPTH_Q,
                DEPTH_WQB,
                DEPTH_A,
                plan.depth_wp,
                EARLY_K_RELAY,
                DEPTH_PORT,
                tuple((c.x, c.y) for c in plan.qr_senders),
                tuple((c.x, c.y) for c in plan.kw_senders),
                WQB_ON_WRITER,
                WQB_READ_AHEAD,
                plan.col_stride,
                tuple(plan.q_n0),
                str(QR_MCAST_NOC),
                str(KW_MCAST_NOC),
                Q_FP32_ACCUMULATE,
                str(EXCHANGE_DTYPE),
                plan.rope,
                ROPE_ROWS_MAX,
                tuple(sorted(ABLATE)),
                (MCS_QR, MCS_KW, MCS_STAGE, MCS_LOOKAHEAD, MCS_HELPER, MCS_TRID, MCS_TRID_KW),
            )
        )
        r, c = coord
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc
