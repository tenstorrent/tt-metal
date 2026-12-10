# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — MeshProgramDescriptor: one ProgramDescriptor per chip, one ttnn.generic_op dispatch.

Per chip (op_design.md):
  matmul cores, two lanes (core rectangles), lane l computes the l-th half of every owner block, piece by piece:
    reader  (NCRISC, NoC0)  A / W DRAM reads by the line's first core + ttnn.Mcast (A resident when possible)
    compute (TRISCs)        compute_kernel_lib::matmul_block, fp32 DEST, bf16 piece into a 2-slot handoff CB
    writer  (BRISC,  NoC1)  publishes each finished piece to its worker (ready semaphore), waits for `done`
  worker cores (last grid column):
    port  (direction d, link l): gathers its link's share of each piece from the matmul cores' L1, adds the arrival
          (relay) or copies (chain start), fabric-sends into the downstream chip's scratch (raw EDM sender)
    final (lane l, link l'): gathers the chip's own block pieces, adds 1..2 arrivals, writes the output
Every block / depth knob is a module constant or comes out of plan_geometry(); nothing is inlined in a kernel.
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
READER = str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp")
COMPUTE = str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp")
WRITER = str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp")

# ---- knobs (single source of truth) ----
MAX_KB = 64  # K tiles per K-block (largest divisor of Kt <= MAX_KB that fits L1): few multicast rounds per piece
W_DEPTH = 2  # W K-blocks in flight
HANDOFF_SLOTS = 4  # bf16 pieces per matmul core in flight to the workers (piece k in slot k % HANDOFF_SLOTS)
HANDOFF_FOR_KB_FLOOR = True  # per call: HS_LOW handoff slots when HANDOFF_SLOTS would leave a lane a K-block <
# KB_MIN_STEPS in L1 and HS_LOW restores it (zone profile, GLM FFN packed2: K-block 8 -> 48 small steps whose fixed
# costs dominate; 2 slots give K-block 16: 318.9 -> 305.8 us; no other case changes plan). False: always HANDOFF_SLOTS.
HS_LOW = 2
KB_MIN_STEPS = 16
_HS_FIT = HANDOFF_SLOTS  # the slot count _fit_l1 charges (build_plan's retry sets it)
PKT_BATCH = 4  # packets per worker-reader barrier (gather + arrival reads)
PKT_DEPTH = 2 * PKT_BATCH  # packets per worker CB
INC_EVERY = 4  # fused write + arrival increment on every INC_EVERY-th packet of an item (and its last)
L1_BUDGET = 1_300_000  # bytes of CBs per matmul core
MAX_DEST_TILES = 4  # fp32 DEST, half sync
EFFICIENCY_SLACK = 1.10  # chunks: the largest C <= the design rule whose lane matmul time is <= 1.10 x C=1's
T_TILE_MM_NS = 24.0  # one 32x32x32 tile matmul at HiFi2 (sol.py's rate over 110 cores)
FIDELITY_COST = {"LoFi": 0.5, "HiFi2": 1.0, "HiFi3": 1.5, "HiFi4": 2.0}
LANE_DRAM_BYTES_PER_NS = 180.0  # DRAM read rate one lane's line senders reach (half the chip's)
AUTO_KNOBS = True  # measured chunk / K-block rule (hand_mrs sweep); off = model + MAX_KB
MIN_PIECE_WORK = 300  # auto: a piece's P x Kt (tile-K products per core) worth a chunk
L1_ARRIVALS = True  # ring + pieces >= L1_MIN_P tiles: arrivals land in the matmul cores' L1 (adds there; ports only
# forward; finals idle). Else the DRAM-scratch path (worker adds). Measured: line and small pieces lose (one packet per
# core: P-tile packets instead of PK-tile ones on the links that carry the most).
L1_MIN_P = 4
L1_RES_MIN_KB = (
    1  # with the landing zones in L1: an operand is resident only with a K-block of >= this (16 hurt GLM packed2)
)
CHUNKS_OVERRIDE = None  # int: force C (perf experiments); None = chunks_for()

# ---- CB indices (semantic) ----
CB_ACT = 0  # matmul in0 (A K-blocks; resident: the whole mt x Kt)
CB_WEIGHT = 1  # matmul in1 (W K-blocks)
CB_INTERM = 2  # fp32 packer-L1-acc accumulator
CB_HANDOFF = 3  # bf16 finished piece slots (2 x P)
CB_OWN = 4  # worker: gathered own partial, PK tiles per packet
CB_ARR_A = 5  # worker: arrival travelling East (port relays: its own direction)
CB_ARR_B = 6  # worker: arrival travelling West (finals of a line / West lane)
CB_SEND = 7  # worker: sum (or copy) to send / write
CB_ARR0 = 8  # L1 arrivals: landing zone of stream 0 (ring: the lane's direction; line: East), matmul + port cores
CB_ARR1 = 9  # L1 arrivals: landing zone of stream 1 (line: West)
CB_MMOUT = 10  # L1 arrivals: the matmul's own bf16 partial of a piece that gets an arrival added

# ---- program-local semaphore ids ----
# matmul cores: 0..3 are the two Mcast channels (A, W); SEM_DONE after them
SEM_DONE = 4  # matmul cores: done counters per consumer group (port E, port W, final): 4, 5, 6
SEM_DONE_G = (4, 5, 6)
# worker cores (disjoint from the matmul cores): ready counters [lane][parity], slot base mailbox [lane]
SEM_READY = tuple(range(2 * HANDOFF_SLOTS))  # workers: [lane * HANDOFF_SLOTS + slot parity]
SEM_BASE = (2 * HANDOFF_SLOTS, 2 * HANDOFF_SLOTS + 1)

ROLE_MM, ROLE_PORT, ROLE_FINAL = 0, 1, 2
GROUP_PORT_E, GROUP_PORT_W, GROUP_FINAL = 0, 1, 2
EAST, WEST = 0, 1
TB = 2048  # bf16 tile bytes (partials, arrivals, output)


def _cdiv(a, b):
    return -(-a // b)


# ------------------------------------------------------------------------------------------------------------------
# Geometry
# ------------------------------------------------------------------------------------------------------------------


def design_chunks(M, K, N, G, scatter_dim):
    """The prescribed design's chunk rule (mrs-ring-design.md): 2 for small blocks, 14 for a wide output with short
    K, 4 otherwise."""
    Mt, Nt = M // 32, N // 32
    block_tiles = (Mt * Nt) // G
    if block_tiles <= 320:
        return 2
    if scatter_dim == -1 and K <= 2048 and N >= 4 * K:
        return 14
    return 4


def _map_piece(ph, pw, rx, ry):
    """Tile an ph x pw piece onto an rx (cols) x ry (rows) rectangle. Orientation 0: piece rows on y; 1: on x.
    Returns (P, cores, orient, mt, nt, gm, gn)."""
    best = None
    for orient, (em, en) in enumerate(((ry, rx), (rx, ry))):
        mt = _cdiv(ph, min(em, ph))
        nt = _cdiv(pw, min(en, pw))
        gm, gn = _cdiv(ph, mt), _cdiv(pw, nt)
        key = (mt * nt, gm * gn, orient)
        if best is None or key < best[0]:
            best = (key, (mt * nt, gm * gn, orient, mt, nt, gm, gn))
    return best[1]


def _split_counts(ext, c):
    c = max(1, min(c, ext))
    cs = _cdiv(ext, c)
    return _cdiv(ext, cs), cs


class Lane:
    """One lane: its half of every owner block, its pieces, its core rectangle and per-core block."""

    def __init__(self, idx, half_axis, half_off, half_ext, bh, bw):
        self.idx = idx
        self.half_axis = half_axis  # 0: rows, 1: cols (of the owner block)
        self.half_off = half_off
        hh, hw = (half_ext, bw) if half_axis == 0 else (bh, half_ext)
        self.hh, self.hw = hh, hw
        self.chunk_axis = 1 if hw >= hh else 0

    def set_chunks(self, c, co=1):
        ext = self.hw if self.chunk_axis == 1 else self.hh
        oext = self.hh if self.chunk_axis == 1 else self.hw
        self.C, self.cs = _split_counts(ext, c)
        self.Co, self.os = _split_counts(oext, co)
        self.npo = self.C * self.Co  # pieces per owner
        if self.chunk_axis == 1:
            self.ph, self.pw = self.os, self.cs
        else:
            self.ph, self.pw = self.cs, self.os

    def piece_rect(self, q, block_r0, block_c0):
        """Rect (r0, c0, h, w) in partial-product tile coords of chunk q of this lane's half of a block at
        (block_r0, block_c0)."""
        ca, oa = q % self.C, q // self.C
        ext = self.hw if self.chunk_axis == 1 else self.hh
        oext = self.hh if self.chunk_axis == 1 else self.hw
        a_off, a_len = ca * self.cs, min(self.cs, ext - ca * self.cs)
        o_off, o_len = oa * self.os, min(self.os, oext - oa * self.os)
        if self.chunk_axis == 1:
            r_off, h, c_off, w = o_off, o_len, a_off, a_len
        else:
            r_off, h, c_off, w = a_off, a_len, o_off, o_len
        if self.half_axis == 0:
            r_off += self.half_off
        else:
            c_off += self.half_off
        return block_r0 + r_off, block_c0 + c_off, h, w


def plan_geometry(
    mesh_device,
    M,
    K,
    N,
    G,
    scatter_dim,
    a_tile_bytes,
    w_tile_bytes,
    num_links,
    chunks=None,
    fidelity="HiFi2",
    ring=True,
    l1arr=False,
):
    """Lanes, chunk counts, lane rectangles and per-core blocks. Pure host arithmetic on device-read values."""
    Mt, Kt, Nt = M // 32, K // 32, N // 32
    if scatter_dim == -1:
        bh, bw = Mt, Nt // G
    else:
        bh, bw = Mt // G, Nt
    half_axis = 1 if bw >= bh else 0
    hl = bw if half_axis == 1 else bh
    e0 = _cdiv(hl, 2)
    lanes = [Lane(0, half_axis, 0, e0, bh, bw)]
    if hl - e0 > 0:
        lanes.append(Lane(1, half_axis, e0, hl - e0, bh, bw))

    grid = mesh_device.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    n_workers = 2 * num_links + len(lanes) * num_links
    wcols = _cdiv(n_workers, gy)
    if gx - wcols < 2:
        raise ValueError(f"matmul_reduce_scatter: grid {gx}x{gy} too small for {n_workers} worker cores")
    worker_cells = [(gx - 1 - i // gy, i % gy) for i in range(n_workers)]
    rx = gx - wcols  # matmul region columns [0, rx), rows [0, gy)

    # lane rectangles: (x0, y0, cols, rows); vertical or horizontal cut
    if len(lanes) == 1:
        cuts = [[(0, 0, rx, gy)]]
    else:
        a, b = _cdiv(rx, 2), _cdiv(gy, 2)
        cuts = []
        if rx >= 2:
            cuts.append([(0, 0, a, gy), (a, 0, rx - a, gy)])
        if gy >= 2:
            cuts.append([(0, 0, rx, b), (0, b, rx, gy - b)])

    want = CHUNKS_OVERRIDE if CHUNKS_OVERRIDE is not None else (chunks or design_chunks(M, K, N, G, scatter_dim))

    fid = FIDELITY_COST.get(str(fidelity).rsplit(".", 1)[-1], 1.0)

    def kb_cap(P):
        """auto: >= 2 K-blocks per piece (K pipelining); 16-tile K-blocks for big pieces (P >= 6) and long K."""
        if not AUTO_KNOBS or CHUNKS_OVERRIDE is not None:
            return MAX_KB
        if P >= 6 and Kt >= 64:
            return 16
        return max(1, min(MAX_KB, Kt // 2))

    def evaluate(lane, rect, c, co=1):
        """(estimated ns, state) of one lane at chunk counts (c, co); None when no block fits L1. Estimate =
        max(matmul: whole tiles per core x pieces x Kt, DRAM: A and W bytes incl. re-reads of streamed operands)."""
        lane.set_chunks(c, co)
        P, cores, orient, mt, nt, gm, gn = _map_piece(lane.ph, lane.pw, rect[2], rect[3])
        rects = [
            lane.piece_rect(q, *((0, o * bw) if scatter_dim == -1 else (o * bh, 0)))
            for o in range(G)
            for q in range(lane.npo)
        ]
        rows_const = len({(r[0], r[2]) for r in rects}) == 1
        cols_const = len({(r[1], r[3]) for r in rects}) == 1
        zone = ((1 if ring else 2) * (G - 1) * lane.npo + 1) * P * TB if l1arr else 0
        fit = _fit_l1(
            mt,
            nt,
            Kt,
            a_tile_bytes,
            w_tile_bytes,
            rows_const,
            cols_const,
            kb_cap(P),
            zone,
            L1_RES_MIN_KB if l1arr else 1,
        )
        if fit is None:
            return None
        kb, a_res, w_res = fit
        mm_ns = len(rects) * P * Kt * T_TILE_MM_NS * fid
        a_bytes = (rects[0][2] if a_res else sum(r[2] for r in rects)) * Kt * a_tile_bytes
        w_bytes = (rects[0][3] if w_res else sum(r[3] for r in rects)) * Kt * w_tile_bytes
        dram_ns = (a_bytes + w_bytes) / LANE_DRAM_BYTES_PER_NS
        return max(mm_ns, dram_ns), (c, co, P, cores, orient, mt, nt, gm, gn, kb, a_res, w_res)

    def evaluate_lanes(cut, c):
        worst, states = 0.0, []
        for lane, rect in zip(lanes, cut):
            got = None
            for co in range(1, (lane.hh if lane.chunk_axis == 1 else lane.hw) + 1):
                got = evaluate(lane, rect, c, co)
                if got is not None:
                    break
            if got is None:
                return None
            worst = max(worst, got[0])
            states.append(got[1])
        return worst, states

    # chunk count: the largest C <= want whose estimate stays within EFFICIENCY_SLACK of the best C (more chunks
    # shorten the transport tail behind the last piece); then the cut with the lowest estimate
    best = None
    for cut in cuts:
        ests = {}
        for c in range(1, max(want, 1) + 1):
            e = evaluate_lanes(cut, c)
            if e is not None:
                ests[c] = e
        if not ests:
            continue
        floor = min(e[0] for e in ests.values())
        if CHUNKS_OVERRIDE is not None and want in ests:
            c_sel = want
        elif AUTO_KNOBS:
            c_model = max(c for c, e in ests.items() if e[0] <= EFFICIENCY_SLACK * floor)  # auto only lowers C
            # the largest C whose pieces keep >= MIN_PIECE_WORK tile-K products per core and whose A stays resident
            # (a streamed A is re-read from DRAM once per chunk); else C = 1
            ok = [
                c
                for c, e in ests.items()
                if c == 1 or (all(st[2] * Kt >= MIN_PIECE_WORK and st[10] for st in e[1]) and c <= c_model)
            ]
            c_sel = max(ok)
        else:
            c_sel = max(c for c, e in ests.items() if e[0] <= EFFICIENCY_SLACK * floor)
        key = (ests[c_sel][0], -c_sel)
        if best is None or key < best[0]:
            best = (key, cut, ests[c_sel][1])
    if best is None:
        raise ValueError("matmul_reduce_scatter: no piece size fits L1")
    _, cut, states = best
    for lane, rect, st in zip(lanes, cut, states):
        c, co, P, cores, orient, mt, nt, gm, gn, kb, a_res, w_res = st
        lane.set_chunks(c, co)
        lane.rect = rect
        lane.P, lane.cores, lane.orient, lane.mt, lane.nt, lane.gm, lane.gn = P, cores, orient, mt, nt, gm, gn
        lane.kb, lane.a_res, lane.w_res = kb, a_res, w_res
        lane.nkb = Kt // kb
        lane.sbh, lane.sbw = _subblock(mt, nt)
    return dict(Mt=Mt, Kt=Kt, Nt=Nt, bh=bh, bw=bw, lanes=lanes, worker_cells=worker_cells, gx=gx, gy=gy)


def _fit_l1(mt, nt, Kt, ta, tw, rows_const, cols_const, max_kb=None, extra=0, res_min_kb=1):
    """(kb, A resident, W resident) or None. An operand is resident (loaded once, re-pushed without data) when its
    rows / cols never change over the lane's pieces and its whole K fits; otherwise it streams double-buffered.
    Residency wins over a larger K-block (a streamed operand is re-read from DRAM every piece)."""
    options = sorted(
        {(a, w) for a in (rows_const, False) for w in (cols_const, False)},
        key=lambda o: (-int(o[0]) - int(o[1]), -int(o[0])),
    )
    kbs = sorted((d for d in range(1, min(max_kb or MAX_KB, Kt) + 1) if Kt % d == 0), reverse=True)
    for a_res, w_res in options:
        for kb in kbs:
            if (a_res or w_res) and kb < min(Kt, res_min_kb):
                break
            nkb = Kt // kb
            common = (mt * nt * 4096 if nkb > 1 else 0) + _HS_FIT * mt * nt * TB + extra
            a_b = mt * Kt * ta if a_res else 2 * mt * kb * ta
            w_b = Kt * nt * tw if w_res else W_DEPTH * kb * nt * tw
            if common + a_b + w_b <= L1_BUDGET:
                return kb, a_res, w_res
    return None


def _subblock(mt, nt):
    best = (1, 1)
    for h in range(1, mt + 1):
        if mt % h:
            continue
        for w in range(1, nt + 1):
            if nt % w or h * w > MAX_DEST_TILES:
                continue
            if h * w > best[0] * best[1] or (h * w == best[0] * best[1] and w > best[1]):
                best = (h, w)
    return best


# ------------------------------------------------------------------------------------------------------------------
# Schedule
# ------------------------------------------------------------------------------------------------------------------


def block_origin(o, geo, scatter_dim):
    return (0, o * geo["bw"]) if scatter_dim == -1 else (o * geo["bh"], 0)


def lane_pieces(s, G, ring, lane):
    """[(owner, q, group)] in compute order for chip position s. group: GROUP_PORT_E / _W / GROUP_FINAL."""
    out = []
    if ring:
        sign = 1 if lane.idx == 0 else -1
        port = GROUP_PORT_E if lane.idx == 0 else GROUP_PORT_W
        for t in range(G):
            o = (s - sign * (1 + t)) % G
            for q in range(lane.npo):
                out.append((o, q, port if t < G - 1 else GROUP_FINAL))
        return out
    return _line_schedule(G, lane.npo)[s]


_LINE_CACHE = {}


def _line_schedule(G, npo):
    """{s: [(owner, q, group)]} for a line (Perf 1: per-piece list schedule, unit-time steps, chips in lock step).
    Per chip three queues: East pieces (owners > s, farthest first, q ascending), West pieces (owners < s, farthest
    first), own pieces. At step t a chip may take a queue head whose upstream piece (same owner, q) the upstream
    neighbour took at a step < t (own: both arrivals). Among the feasible port heads it takes the direction it has fed
    least, so both ports drain at once; its own pieces go when no port piece is ready. Every dependency sits at a
    strictly earlier step, so processing in step order on every chip is deadlock-free (induction on the step), and
    each direction's queue order is the same on every chip, so a sender's per-receiver stream equals the receiver's
    consumption order (checked in create_mesh_program_descriptor)."""
    key = (G, npo)
    if key in _LINE_CACHE:
        return _LINE_CACHE[key]
    q_e = {s: [(o, q) for o in range(G - 1, s, -1) for q in range(npo)] for s in range(G)}
    q_w = {s: [(o, q) for o in range(0, s) for q in range(npo)] for s in range(G)}
    q_f = {s: [(s, q) for q in range(npo)] for s in range(G)}
    done = {}  # (chip, queue, o, q) -> step
    out = {s: [] for s in range(G)}
    fed = {s: [0, 0, 0] for s in range(G)}
    t = 0
    total = G * G * npo
    while sum(len(v) for v in out.values()) < total:
        assert t < 4 * total + 4, "matmul_reduce_scatter: line schedule stalled"
        took = []
        for s in range(G):
            cands = []
            if q_e[s]:
                o, q = q_e[s][0]
                if s == 0 or done.get((s - 1, 0, o, q), t) < t:
                    cands.append(0)
            if q_w[s]:
                o, q = q_w[s][0]
                if s == G - 1 or done.get((s + 1, 1, o, q), t) < t:
                    cands.append(1)
            if q_f[s] and not cands:
                o, q = q_f[s][0]
                if (s == 0 or done.get((s - 1, 0, o, q), t) < t) and (s == G - 1 or done.get((s + 1, 1, o, q), t) < t):
                    cands.append(2)
            if not cands:
                continue
            c = min(cands, key=lambda c: (fed[s][c], -len((q_e, q_w, q_f)[c][s]), c))
            o, q = (q_e, q_w, q_f)[c][s].pop(0)
            fed[s][c] += 1
            out[s].append((o, q, (GROUP_PORT_E, GROUP_PORT_W, GROUP_FINAL)[c]))
            took.append((s, c, o, q))
        for s, c, o, q in took:
            done[(s, c, o, q)] = t
        t += 1
    _LINE_CACHE[key] = out
    return out


def share_cores(lane, link, L):
    return list(range(link, lane.gm * lane.gn, L))


def share_tiles(lane, h, w, link, L):
    """Valid tiles of a piece (h x w) in link `link`'s share (stream length)."""
    n = 0
    for q in share_cores(lane, link, L):
        gi, gj = divmod(q, lane.gn)
        hv = max(0, min(lane.mt, h - gi * lane.mt))
        wv = max(0, min(lane.nt, w - gj * lane.nt))
        n += hv * wv
    return n


def _mm_core_xy(lane, gi, gj):
    x0, y0 = lane.rect[0], lane.rect[1]
    return (x0 + gj, y0 + gi) if lane.orient == 0 else (x0 + gi, y0 + gj)


# ------------------------------------------------------------------------------------------------------------------
# Global semaphores
# ------------------------------------------------------------------------------------------------------------------

_GLOBAL_SEMS = {}


def _global_semaphores(mesh_device, worker_set_key, worker_crs):
    key = (mesh_device.id(), worker_set_key)
    if key not in _GLOBAL_SEMS:
        sems = tuple(ttnn.create_global_semaphore(mesh_device, worker_crs, 0) for _ in range(3))
        ttnn.synchronize_device(mesh_device)  # every chip holds 0 before any peer's first increment
        _GLOBAL_SEMS[key] = sems
    return tuple(int(ttnn.get_global_semaphore_address(x)) for x in _GLOBAL_SEMS[key])


_MM_SEMS = {}


def _mm_arrival_semaphores(mesh_device, key, crs):
    """Two arrival counters (streams 0 / 1) on every matmul core, the same address on every core and chip."""
    k = (mesh_device.id(), key)
    if k not in _MM_SEMS:
        sems = tuple(ttnn.create_global_semaphore(mesh_device, crs, 0) for _ in range(2))
        ttnn.synchronize_device(mesh_device)
        _MM_SEMS[k] = sems
    return tuple(int(ttnn.get_global_semaphore_address(x)) for x in _MM_SEMS[k])


def _is_2d_fabric():
    return any(name == "FABRIC_2D" for name, _ in ttnn.get_fabric_kernel_defines("Linear"))


def _crs(cells):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cells])


def _rect_crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _cb(index, tiles, page, fmt, crs):
    return ttnn.CBDescriptor(
        total_size=tiles * page,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)],
    )


# ------------------------------------------------------------------------------------------------------------------
# Plan of the whole call (host) and the mesh program
# ------------------------------------------------------------------------------------------------------------------


def build_plan(
    mesh_device, a, w, *, cluster_axis, scatter_dim, topology, num_links, ring, chunks=None, fidelity="HiFi2"
):
    a_shape, w_shape = list(a.shape), list(w.shape)
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    rows, cols = tuple(mesh_device.shape)
    G = (rows, cols)[cluster_axis]
    args = (mesh_device, M, K, N, G, scatter_dim, ttnn.tile_size(a.dtype), ttnn.tile_size(w.dtype), num_links)
    # L1 arrivals only where they win (measured): a ring, pieces of >= L1_MIN_P tiles per core, and landing zones that
    # leave the plan's chunk count and residency as they are without them (else the DRAM-scratch path)
    geo = plan_geometry(*args, chunks, fidelity, ring, False)
    l1arr = False
    if L1_ARRIVALS and ring and min(lane.P for lane in geo["lanes"]) >= L1_MIN_P:
        try:
            g1 = plan_geometry(*args, chunks, fidelity, ring, True)
            key = lambda g: [(l.C, l.Co, l.a_res, l.w_res) for l in g["lanes"]]
            if key(g1) == key(geo) and min(lane.P for lane in g1["lanes"]) >= L1_MIN_P:
                geo, l1arr = g1, True
        except ValueError:
            pass
    hs = HANDOFF_SLOTS
    kmin = lambda g: min(l.kb for l in g["lanes"])
    if HANDOFF_FOR_KB_FLOOR and kmin(geo) < min(KB_MIN_STEPS, K // 32):
        global _HS_FIT
        _HS_FIT = HS_LOW
        try:
            g2 = plan_geometry(*args, chunks, fidelity, ring, l1arr)
            key = lambda g: [(l.C, l.Co, l.a_res, l.w_res) for l in g["lanes"]]
            if key(g2) == key(geo) and kmin(g2) > kmin(geo):
                geo, hs = g2, HS_LOW
        except ValueError:
            pass
        finally:
            _HS_FIT = HANDOFF_SLOTS
    geo["hs"] = hs
    geo["l1arr"] = l1arr
    geo.update(M=M, K=K, N=N, G=G, ring=ring, L=num_links, scatter_dim=scatter_dim, cluster_axis=cluster_axis)
    return geo


def create_mesh_program_descriptor(a, w, out, scratch_factory, geo, compute_kernel_config, links_of):
    mesh_device = a.device()
    rows, cols = tuple(mesh_device.shape)
    G, L, ring, sd, ca = geo["G"], geo["L"], geo["ring"], geo["scatter_dim"], geo["cluster_axis"]
    use_l1 = geo.get("l1arr", False)
    Mt, Kt, Nt = geo["Mt"], geo["Kt"], geo["Nt"]
    lanes = geo["lanes"]
    PK = max(1, min(ttnn.get_tt_fabric_max_payload_size_bytes() // TB, 64))
    num_banks = mesh_device.dram_grid_size().x * mesh_device.dram_grid_size().y
    is_2d = _is_2d_fabric()

    # ---- worker cells: ports (d, l), finals (lane, l)
    cells = geo["worker_cells"]
    port_cell, final_cell = {}, {}
    i = 0
    for l in range(L):
        for d in (EAST, WEST):
            port_cell[(d, l)] = cells[i]
            i += 1
    for l in range(L):
        for lane in lanes:
            final_cell[(lane.idx, l)] = cells[i]
            i += 1
    worker_cells = list(port_cell.values()) + list(final_cell.values())
    worker_crs = _crs(worker_cells)
    g_ready, g_arr_a, g_arr_b = _global_semaphores(mesh_device, tuple(worker_cells), worker_crs)
    virt = lambda xy: mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(*xy))

    def coord_of(r, c, pos):
        return (r, pos) if ca == 1 else (pos, c)

    # ---- per chip: schedule, items, stream sizes
    chips = {}
    for r in range(rows):
        for c in range(cols):
            s = (r, c)[ca]
            has = {EAST: ring or s < G - 1, WEST: ring or s > 0}
            lp = {lane.idx: lane_pieces(s, G, ring, lane) for lane in lanes}
            tables = {}
            for lane in lanes:
                tab = []
                for o, q, grp in lp[lane.idx]:
                    br, bc = block_origin(o, geo, sd)
                    tab.append((o, q, grp) + lane.piece_rect(q, br, bc))
                tables[lane.idx] = tab
            # port items: pieces of direction d, both lanes interleaved by k
            port_items = {}
            for d in (EAST, WEST):
                grp = GROUP_PORT_E if d == EAST else GROUP_PORT_W
                its = []
                nk = max(len(t) for t in tables.values())
                for k in range(nk):
                    for lane in lanes:
                        tab = tables[lane.idx]
                        if k < len(tab) and tab[k][2] == grp:
                            its.append((lane.idx, k))
                port_items[d] = its
            final_items = {
                lane.idx: [k for k, e in enumerate(tables[lane.idx]) if e[2] == GROUP_FINAL] for lane in lanes
            }
            chips[(r, c)] = dict(s=s, has=has, tables=tables, port_items=port_items, final_items=final_items)

    lane_by = {lane.idx: lane for lane in lanes}

    def item_tiles(ch, lane_idx, k, link):
        e = ch["tables"][lane_idx][k]
        return share_tiles(lane_by[lane_idx], e[5], e[6], link, L)

    def arr_mask(ch, li, k):
        """L1 arrivals: bit st = piece k of lane li on chip ch gets an arrival in stream st."""
        grp = ch["tables"][li][k][2]
        if ring:
            return 1 if k >= lane_by[li].npo else 0
        s_ = ch["s"]
        if grp == GROUP_PORT_E:
            return 1 if s_ > 0 else 0
        if grp == GROUP_PORT_W:
            return 2 if s_ < G - 1 else 0
        return (1 if _final_has(ch, EAST, G, ring, li) else 0) | (2 if _final_has(ch, WEST, G, ring, li) else 0)

    def dst_stream(d):
        return 0 if ring or d == EAST else 1

    def is_relay(ch, d, lane_idx, k):
        """Does chip ch receive this piece from upstream (direction d)?"""
        s, o = ch["s"], ch["tables"][lane_idx][k][0]
        if ring:
            return True if k >= lane_by[lane_idx].npo else False
        # line: East pieces at s have upstream iff s > 0; West iff s < G-1
        return s > 0 if d == EAST else s < G - 1

    # Every receiver stream must consume in the upstream sender's order (landing slots are allocated in that order)
    for coord, ch in chips.items():
        r, c = coord
        s_ = ch["s"]
        for d in (EAST, WEST):
            if not ch["has"][d]:
                continue
            dpos = (s_ + 1) % G if d == EAST else (s_ - 1) % G
            dch = chips[coord_of(r, c, dpos)]
            sent = {"port": [], **{li: [] for li in lane_by}}
            for li, k in ch["port_items"][d]:
                o, q = ch["tables"][li][k][:2]
                sent[li if o == dpos else "port"].append((li, o, q))
            got = [(li, *dch["tables"][li][k][:2]) for li, k in dch["port_items"][d] if is_relay(dch, d, li, k)]
            if sent["port"] != got:
                raise RuntimeError(f"matmul_reduce_scatter: relay stream order mismatch {coord} dir {d}")
            for li in lane_by:
                fin = [(li, *dch["tables"][li][k][:2]) for k in dch["final_items"][li]]
                if sent[li] != (fin if _final_has(dch, d, G, ring, li) else []):
                    raise RuntimeError(f"matmul_reduce_scatter: final stream order mismatch {coord} dir {d}")

    # Receiving streams per chip: port (d,l) relay stream; final (lane,l) arrivals from E and W.
    # Packets per stream (in consumption order), then bases (packet slots) per chip.
    for coord, ch in chips.items():
        streams = {}
        for d in (EAST, WEST):
            for l in range(L):
                streams[("port", d, l)] = sum(
                    _cdiv(item_tiles(ch, li, k, l), PK) for li, k in ch["port_items"][d] if is_relay(ch, d, li, k)
                )
        for lane in lanes:
            for l in range(L):
                for d in (EAST, WEST):
                    n = 0
                    for k in ch["final_items"][lane.idx]:
                        if _final_has(ch, d, G, ring, lane.idx):
                            n += _cdiv(item_tiles(ch, lane.idx, k, l), PK)
                    streams[("final", lane.idx, l, d)] = n
        base, bases = 0, {}
        for key in sorted(streams, key=str):
            bases[key] = base
            base += streams[key]
        ch["stream_base"] = bases
        ch["total_slots"] = base
    total_slots = max(1, max(ch["total_slots"] for ch in chips.values()))
    scratch_pages = _cdiv(total_slots, num_banks) * PK * num_banks
    scratch = scratch_factory(scratch_pages)

    # L1 arrivals: zone tiles per stream (max over chips and lanes: one CB size, so one address everywhere)
    zone_tiles = [0, 0]
    for ch in chips.values():
        for lane in lanes:
            ms = [arr_mask(ch, lane.idx, k) for k in range(len(ch["tables"][lane.idx]))]
            for st in (0, 1):
                zone_tiles[st] = max(zone_tiles[st], sum((m >> st) & 1 for m in ms) * lane.P)
    mm_rects = []
    for lane in lanes:
        x0, y0 = lane.rect[0], lane.rect[1]
        xs_, ys_ = (lane.gn, lane.gm) if lane.orient == 0 else (lane.gm, lane.gn)
        mm_rects.append((x0, y0, x0 + xs_ - 1, y0 + ys_ - 1))
    mm_crs = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(r[0], r[1]), ttnn.CoreCoord(r[2], r[3])) for r in mm_rects]
    )
    msem = _mm_arrival_semaphores(mesh_device, tuple(mm_rects), mm_crs)
    zone_crs = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(r[0], r[1]), ttnn.CoreCoord(r[2], r[3])) for r in mm_rects]
        + [ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in port_cell.values()]
    )

    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    s_ct = list(ttnn.TensorAccessorArgs(scratch).get_compile_time_args())
    a_addr, w_addr, o_addr, s_addr = (int(t.buffer_address()) for t in (a, w, out, scratch))
    ta, tw = ttnn.tile_size(a.dtype), ttnn.tile_size(w.dtype)
    out_cols = Nt // G if sd == -1 else Nt

    fid = compute_kernel_config.math_fidelity
    mm_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True)
    add_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    dm = lambda risc, noc: ttnn.DataMovementConfigDescriptor(
        processor=getattr(ttnn.DataMovementProcessor, risc), noc=getattr(ttnn.NOC, noc)
    )
    plan_key = [("MRS_PLAN", f"{Mt}_{Kt}_{Nt}_{G}_{L}_{int(ring)}_{sd}_{'_'.join(str(l.npo) for l in lanes)}")]
    plan_key += [
        ("MRS_HS", str(geo.get("hs", HANDOFF_SLOTS))),
        ("MRS_SEM_READY0", str(SEM_READY[0])),
        ("MRS_SEM_BASE0", str(SEM_BASE[0])),
        ("MRS_SEM_DONE0", str(SEM_DONE_G[0])),
        ("MRS_CB_ARR0", str(CB_ARR0)),
        ("MRS_CB_ARR1", str(CB_ARR1)),
    ]
    if use_l1:
        plan_key += [("MRS_L1ARR", "1")]

    # lane table entry words (common runtime args): r0 | c0 << 16, h | w << 16 | group << 30
    def table_words(tab):
        wds = []
        for o, q, grp, r0, c0, h, wd in tab:
            wds += [r0 | (c0 << 16), h | (wd << 16) | (grp << 30)]
        return wds

    # lane geometry words, shared by the workers: [mt, nt, gm, gn, P, orient, npieces, noc x of cols.., noc y of rows..]
    def lane_geo_words(lane):
        xs = [virt((lane.rect[0] + i, lane.rect[1])).x for i in range(lane.rect[2])]
        ys = [virt((lane.rect[0], lane.rect[1] + j)).y for j in range(lane.rect[3])]
        return [lane.mt, lane.nt, lane.gm, lane.gn, lane.P, lane.orient, len(xs), len(ys)] + xs + ys

    mesh_program = ttnn.MeshProgramDescriptor()
    for coord, ch in chips.items():
        r, c = coord
        s = ch["s"]
        kernels, cbs, sems = [], [], []
        program = ttnn.ProgramDescriptor()
        # landing zones first: the same L1 address on every matmul / port core of every chip (ports address the
        # downstream core's zone through their own copy of the CB)
        for idx_cb, zt in ((CB_ARR0, zone_tiles[0]), (CB_ARR1, zone_tiles[1])):
            if zt > 0 and use_l1:
                cbs.append(_cb(idx_cb, zt, TB, ttnn.bfloat16, zone_crs))

        # ---------------- matmul cores, per lane
        mcasts = []
        for lane in lanes:
            x0, y0, _, _ = lane.rect
            gm, gn, mt, nt = lane.gm, lane.gn, lane.mt, lane.nt
            if lane.orient == 0:
                xs, ys = gn, gm
            else:
                xs, ys = gm, gn
            act_crs = _rect_crs(x0, y0, x0 + xs - 1, y0 + ys - 1)
            a_tiles = mt * Kt if lane.a_res else 2 * mt * lane.kb
            w_tiles = Kt * nt if lane.w_res else W_DEPTH * lane.kb * nt
            cbs += [
                _cb(CB_ACT, a_tiles, ta, a.dtype, act_crs),
                _cb(CB_WEIGHT, w_tiles, tw, w.dtype, act_crs),
                _cb(CB_HANDOFF, geo.get("hs", HANDOFF_SLOTS) * lane.P, TB, ttnn.bfloat16, act_crs),
            ]
            if lane.nkb > 1:
                cbs.append(_cb(CB_INTERM, lane.P, 4096, ttnn.float32, act_crs))
            if use_l1:
                cbs.append(_cb(CB_MMOUT, lane.P, TB, ttnn.bfloat16, act_crs))
            masks = [arr_mask(ch, lane.idx, k) for k in range(len(ch["tables"][lane.idx]))]
            roff, coff = (0, s * (Nt // G)) if sd == -1 else (s * (Mt // G), 0)
            tab = ch["tables"][lane.idx]
            tab_words = table_words(tab)
            # consumers of this lane's pieces, per link: (port E, port W, final)
            reader_ct_tail = [
                CB_ACT,
                CB_WEIGHT,
                mt,
                nt,
                lane.kb,
                lane.nkb,
                Kt,
                Nt,
                int(lane.a_res),
                int(lane.w_res),
                ta,
                tw,
            ]
            reader_ct_tail += a_ct + w_ct
            groups = {}
            mm_writer_rt = ttnn.RuntimeArgs()
            for gi in range(gm):
                for gj in range(gn):
                    x, y = _mm_core_xy(lane, gi, gj)
                    q = gi * gn + gj
                    a_send = int(gj == 0)  # first core of the A line (same gi)
                    w_send = int(gi == 0)  # first core of the W line (same gj)
                    groups.setdefault((a_send, w_send), []).append((x, y, gi, gj))
                    link = q % L
                    cons = []
                    for key in (("p", EAST), ("p", WEST), ("f", lane.idx)):
                        cell = port_cell[(key[1], link)] if key[0] == "p" else final_cell[(key[1], link)]
                        v = virt(cell)
                        cons += [v.x, v.y]
                    base_targets = []
                    if q == 0:
                        tgt = list(port_cell.values()) + [final_cell[(lane.idx, l)] for l in range(L)]
                        for cell in tgt:
                            v = virt(cell)
                            base_targets += [v.x, v.y]
                    mm_writer_rt[x][y] = (
                        cons
                        + [len(base_targets) // 2]
                        + base_targets
                        + [gi, gj, o_addr, roff, coff, out_cols, msem[0], msem[1]]
                    )
            reader_kernels = []
            for (a_send, w_send), members in groups.items():
                rt = ttnn.RuntimeArgs()
                for x, y, gi, gj in members:
                    rt[x][y] = [a_addr, w_addr, gi, gj]
                reader_kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=READER,
                        core_ranges=_crs([(m[0], m[1]) for m in members]),
                        compile_time_args=[ROLE_MM, a_send, w_send] + reader_ct_tail,
                        runtime_args=rt,
                        common_runtime_args=[len(tab)] + tab_words,
                        defines=plan_key + [("MRS_ROLE", "0")],
                        config=dm("RISCV_1", "NOC_0"),
                    )
                )
            order_a = ttnn.McastCoreOrder.RowMajor if lane.orient == 0 else ttnn.McastCoreOrder.ColumnMajor
            order_w = ttnn.McastCoreOrder.ColumnMajor if lane.orient == 0 else ttnn.McastCoreOrder.RowMajor
            mc_a = ttnn.Mcast(
                mesh_device, ttnn.McastConfig(handshake=True), act_crs, gn, ttnn.McastFixedSenderConfig(), order_a
            )
            mc_w = ttnn.Mcast(
                mesh_device, ttnn.McastConfig(handshake=True), act_crs, gm, ttnn.McastFixedSenderConfig(), order_w
            )
            mcasts.append((mc_a, mc_w, reader_kernels))
            kernels += reader_kernels
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=COMPUTE,
                    core_ranges=act_crs,
                    compile_time_args=[
                        ROLE_MM,
                        CB_ACT,
                        CB_WEIGHT,
                        CB_INTERM,
                        CB_HANDOFF,
                        mt,
                        nt,
                        lane.kb,
                        lane.nkb,
                        lane.sbh,
                        lane.sbw,
                        len(tab),
                        CB_MMOUT,
                        CB_ARR0,
                        CB_ARR1,
                        lane.P,
                    ],
                    runtime_args=[],
                    common_runtime_args=masks,
                    defines=plan_key + [("MRS_ROLE", "0")],
                    config=mm_cfg,
                )
            )
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=WRITER,
                    core_ranges=act_crs,
                    compile_time_args=[ROLE_MM, CB_HANDOFF, lane.P, SEM_DONE, lane.idx, CB_ARR0, CB_ARR1, mt, nt]
                    + o_ct,
                    runtime_args=mm_writer_rt,
                    common_runtime_args=[len(tab)] + tab_words + masks,
                    defines=plan_key + [("MRS_ROLE", "0")],
                    config=dm("RISCV_0", "NOC_1"),
                )
            )
            for sid in SEM_DONE_G:
                sems.append(ttnn.SemaphoreDescriptor(id=sid, core_ranges=act_crs, initial_value=0))

        # ---------------- workers
        wk_cbs_tiles = PKT_DEPTH * PK
        for idx_cb in (CB_OWN, CB_ARR_A, CB_ARR_B, CB_SEND):
            cbs.append(_cb(idx_cb, wk_cbs_tiles, TB, ttnn.bfloat16, worker_crs))
        for sid in SEM_READY + SEM_BASE:
            sems.append(ttnn.SemaphoreDescriptor(id=sid, core_ranges=worker_crs, initial_value=0))

        common = [len(lanes)]
        for lane in lanes:
            common += [len(ch["tables"][lane.idx])] + table_words(ch["tables"][lane.idx])
        for lane in lanes:
            common += lane_geo_words(lane)
        wk_ct = [CB_OWN, CB_ARR_A, CB_ARR_B, CB_SEND, PK, L, INC_EVERY, num_banks, PKT_BATCH, SEM_DONE]
        wk_ct += [0] * 6  # (sem ids now come from the MRS_SEM_* defines; keeps the accessor offset at 16)

        rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        port_wr_cells, final_cells_used = [], []
        upstream = lambda d: (s - 1) % G if d == EAST else (s + 1) % G
        downstream = lambda d: (s + 1) % G if d == EAST else (s - 1) % G
        for (d, l), cell in port_cell.items():
            x, y = cell
            if not ch["has"][d]:
                rd_rt[x][y] = [0]
                cp_rt[x][y] = [0]
                wr_rt[x][y] = [0]
                continue
            its = ch["port_items"][d]
            words = []
            relay_flags = []
            for li, k in its:
                relay = is_relay(ch, d, li, k)
                n = item_tiles(ch, li, k, l)
                words += [li | (k << 1) | (int(relay) << 12), n]
                relay_flags.append(relay)
            # reader: [n_items, arr stream base, arr sem, scratch addr, items...]
            rd_rt[x][y] = [len(its), ch["stream_base"][("port", d, l)], s_addr, l, g_arr_a] + words
            if use_l1:
                cp_rt[x][y] = [0]  # L1 arrivals: the port forwards the matmul cores' sums as they are
            else:
                cp_rt[x][y] = [len(its)] + [((1 if rl else 0) | (n << 4)) for (rl, n) in zip(relay_flags, words[1::2])]
            # sender: destinations on the downstream chip
            dpos = downstream(d)
            dcoord = coord_of(r, c, dpos)
            dch = chips[dcoord]
            dest = []
            vp = virt(port_cell[(d, l)])
            dest += [vp.x, vp.y, g_arr_a, dch["stream_base"][("port", d, l)]]
            for lane in lanes:
                vf = virt(final_cell[(lane.idx, l)])
                dest += [vf.x, vf.y, g_arr_a if d == EAST else g_arr_b, dch["stream_base"][("final", lane.idx, l, d)]]
            while len(dest) < 12:
                dest += [0, 0, 0, 0]
            dwords = []
            for li, k in its:
                o = ch["tables"][li][k][0]
                dsel = 1 + li if o == dpos else 0
                dwords += [dsel | (int(is_relay(ch, d, li, k)) << 2) | (item_tiles(ch, li, k, l) << 4)]
            peer_opp = virt(port_cell[(1 - d, l)])
            node = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
            dnode = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*dcoord))
            route = int(dnode.chip_id) if is_2d else 1
            ordw, nord = [], {}
            for li, k in its:
                nord[li] = nord.get(li, 0) + 1
                ordw.append(li | (k << 1) | (dst_stream(d) << 12) | ((nord[li] - 1) << 13))
            if use_l1:
                wr_rt[x][y] = (
                    [1, g_ready, peer_opp.x, peer_opp.y, int(dnode.mesh_id), route, msem[0], msem[1], l]
                    + [len(its)]
                    + ordw
                )
            else:
                wr_rt[x][y] = (
                    [1, s_addr, g_ready, peer_opp.x, peer_opp.y, int(dnode.mesh_id), route]
                    + dest
                    + [ch["stream_base"][("port", d, l)], g_arr_a, len(its)]
                    + dwords
                )
            port_wr_cells.append((cell, node, dnode, links_of(coord, dcoord)[l]))
        for (li, l), cell in final_cell.items():
            x, y = cell
            if use_l1:  # the matmul cores add the last arrival(s) and write the output themselves
                rd_rt[x][y], cp_rt[x][y], wr_rt[x][y] = [0], [0], [0]
                continue
            its = ch["final_items"][li]
            hE, hW = _final_has(ch, EAST, G, ring, li), _final_has(ch, WEST, G, ring, li)
            words = []
            for k in its:
                words += [li | (k << 1), item_tiles(ch, li, k, l)]
            rd_rt[x][y] = [
                len(its),
                ch["stream_base"][("final", li, l, EAST)],
                ch["stream_base"][("final", li, l, WEST)],
                int(hE) | (int(hW) << 1),
                s_addr,
                l,
                g_arr_a,
                g_arr_b,
            ] + words
            cp_rt[x][y] = [len(its)] + [(int(hE) | (int(hW) << 1) | (n << 4)) for n in words[1::2]]
            roff, coff = (0, s * (Nt // G)) if sd == -1 else (s * (Mt // G), 0)
            # final writer: also reads the arrival packets (Perf 1: off the reader, which gathers the own tiles)
            wr_rt[x][y] = [
                len(its),
                o_addr,
                roff,
                coff,
                out_cols,
                l,
                s_addr,
                ch["stream_base"][("final", li, l, EAST)],
                ch["stream_base"][("final", li, l, WEST)],
                int(hE) | (int(hW) << 1),
                g_arr_a,
                g_arr_b,
            ] + words
            final_cells_used.append(cell)

        port_cells = list(port_cell.values())
        final_cells = list(final_cell.values())
        port_crs, final_crs = _crs(port_cells), _crs(final_cells)
        role = lambda r_: plan_key + [("MRS_ROLE", str(r_))]
        for cells_, crs_, r_ in ((port_cells, port_crs, ROLE_PORT), (final_cells, final_crs, ROLE_FINAL)):
            kernels += [
                ttnn.KernelDescriptor(
                    kernel_source=READER,
                    core_ranges=crs_,
                    compile_time_args=wk_ct + s_ct,
                    runtime_args=_subset_rt(rd_rt, cells_),
                    common_runtime_args=common,
                    defines=role(r_),
                    config=dm("RISCV_1", "NOC_0"),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=COMPUTE,
                    core_ranges=crs_,
                    compile_time_args=[CB_OWN, CB_ARR_A, CB_ARR_B, CB_SEND, PK],
                    runtime_args=_subset_rt(cp_rt, cells_),
                    defines=role(r_),
                    config=add_cfg,
                ),
            ]
        port_writer_idx = len(kernels)
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=WRITER,
                core_ranges=port_crs,
                compile_time_args=wk_ct + s_ct,
                runtime_args=_subset_rt(wr_rt, port_cells),
                common_runtime_args=common,
                defines=role(ROLE_PORT),
                config=dm("RISCV_0", "NOC_1"),
            )
        )
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=WRITER,
                core_ranges=final_crs,
                compile_time_args=wk_ct + o_ct + s_ct,
                runtime_args=_subset_rt(wr_rt, final_cells),
                common_runtime_args=common,
                defines=role(ROLE_FINAL),
                config=dm("RISCV_0", "NOC_1"),
            )
        )
        program.cbs = cbs
        program.semaphores = sems
        # Mcast attachment (A then W per lane; lanes are disjoint so they reuse ids 0..3), before the kernels are
        # copied into the program: attach rewrites the reader descriptors in place
        for mc_a, mc_w, reader_kernels in mcasts:
            mc_a.attach(program, "a", reader_kernels, 0)
            mc_w.attach(program, "w", reader_kernels, mc_a.next_semaphore_id())
        program.kernels = kernels
        # fabric connections go LAST on each port writer
        for cell, node, dnode, link in port_wr_cells:
            args = ttnn.setup_fabric_connection(mesh_device, node, dnode, link, program, ttnn.CoreCoord(*cell))
            program.kernels[port_writer_idx].runtime_args[cell[0]][cell[1]].extend(args)
        mesh_program[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_program, scratch


def _subset_rt(rt, cells):
    out = ttnn.RuntimeArgs()
    for x, y in cells:
        out[x][y] = list(rt[x][y])
    return out


def _final_has(ch, d, G, ring, lane_idx):
    """Does the final (own block) of this chip receive an arrival travelling in direction d?"""
    s = ch["s"]
    if ring:
        return d == (EAST if lane_idx == 0 else WEST)
    return s > 0 if d == EAST else s < G - 1
