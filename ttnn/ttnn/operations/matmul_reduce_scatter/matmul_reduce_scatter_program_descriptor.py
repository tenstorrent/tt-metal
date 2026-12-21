# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — host plan and the one MeshProgramDescriptor (op_design.md is the specification).

One generic_op dispatch per call. Per chip, one program:
  matmul rectangle (gx-1) x gy, cut into two halves H_0 (rows [0, gy/2)) and H_1 (rows [gy/2, gy)), one per ring
  direction; each half computes, item by item in transport order, its piece of every block with a 2D-multicast
  matmul (A along A-lines, W along W-lines), adds the arrival(s) in fp32 DEST, and hands the bf16 piece to a port
  (or stores it when the block is this chip's);
  strip (column gx-1): 2 * num_links port cores (direction, link) pulling finished pieces and sending them over the
  fabric into the neighbour's same-core landing slots.

Every knob of the Blocking Model is derived ONCE here, in make_plan(): C (chunks per half), orientation, kb,
residency modes, depths, pkt_tiles, links, grid and port cells. Every CB size, loop bound and table is computed from
the plan. _PLAN_OVERRIDES pins any knob per case for the perf rounds.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

TILE = 32
BF16_TILE_BYTES = 2048
FP32_TILE_BYTES = 4096
HALVES = 2  # one half per ring direction (R7 one-direction ring = 1, rejected)
D_STREAM = 2  # streamed operand windows in flight
D_FIN = 2  # cb_finished piece slots
# Line plans take LINE_D_FIN cb_finished slots when that keeps the plan's K-block (see _tune_plan)
LINE_D_FIN = 4
# Packer L1 accumulation across K-blocks (nkb >= 3): each non-last K-block packs onto the same fp32 spill pages with
# the packer adding, and the last K-block reloads once, instead of a pack + fp32 reload per K-block boundary.
PACKER_L1_ACC = True
# Packed transport: the port reader and sender fill every fabric packet (up to the payload's tiles, up to 4 served
# cores per packet as one scatter write) instead of one packet per core and piece. "auto": only when at least two
# cores' pieces fit one packet (2 P <= payload tiles); larger pieces save too few packets to pay for the scatter
# headers. Forced pack (eval/ccl_perf, fastest chip, a07u28, 2026-12-19): P = 3 kimi_k3_q_a_proj -10.3%,
# glm53_q_a_proj_rows -9.3%, kimi_k31_q_a_proj_rows -3.5%, deepseek_v3_q_a_proj -0.7%; P >= 6 cases -0.5% .. +0.9%.
# Override with "pack" (0 / 1).
PACK_PIECES = "auto"
D_STAGE = 8  # cb_port_stage packets
# Port pipeline (Refinement 3). The port reader keeps up to PORT_READ_DEPTH packet pulls in flight across the cores it
# serves (trid ring; 1 = the old read / barrier / push per packet). The port sender sends up to STAGE_BATCH packets,
# across cores, between flushes (one header each, <= 8). The sender holds at most STAGE_BATCH pages while it waits,
# so PORT_READ_DEPTH + STAGE_BATCH <= D_STAGE keeps the reader's reservation from blocking on it.
PORT_READ_DEPTH = 4
STAGE_BATCH = 4
# Served cores per arrival signal (Refinement 3). A fused write + increment with flush drains the receiving router's
# channel; on every packet it halves the link rate (references/blackhole-fabric.md rule 4). A port's served cores form
# groups of this many consecutive walk positions; only the group's last core (the leader) gets the flushed increment,
# and its writer forwards one local increment to the others. 1 = a flushed fused packet per core (no forwarding).
ARRIVAL_FLUSH_GROUP = 8
# Port cells on the strip column (Refinement 3). "split": fwd ports in rows [0, L), bwd ports in rows
# [half_h, half_h + L) (the Phase 0 layout); "top": all 2L ports in rows [0, 2L), next to the Ethernet row
# (references/blackhole-fabric.md rule 6: senders close to their Ethernet core).
PORT_ROWS = "top"
# Port NoCs (Perf 1, transport_link_rate). The ports sit in the strip column at the east edge; NoC1 (the sender's
# NoC) routes -Y then -X, so every port's fabric writes turn west in the Ethernet row and the ports whose link's
# Ethernet core is in the west half share those segments with every other port (the bare 1x4 line all-gather: 20.6
# GB/s per link stacked vs 32.4 under the Ethernet cores). "far": a port whose link's Ethernet core is horizontally
# closer eastward (NoC0, +X, wrapping) than westward runs its sender on NoC0 and its reader on NoC1, so its writes
# travel its own row instead (bare: 30.8 GB/s per link, the strip kept). "noc1": every sender on NoC1 (pre-Perf 1).
PORT_NOC = "far"
# Line item order (Refinement 3, OVERLAP). "slot": slot ascending, farthest owner first (Phase 0: a middle chip runs
# every fwd block before any bwd block, so the bwd block its upstream-end neighbour needs last is computed late).
# "arrival": owners by estimated arrival (hops + queue rank of the owner in the upstream sender's farthest-first
# stream), ties to the item whose outgoing link carries less, then farthest first. Within a direction both orders
# are farthest first and the own block is last, so every receiver's arrival ordinals follow its sender's order.
LINE_ORDER = "arrival"
# Output subblock tiles per DEST sync mode (fp32 DEST): half sync 4, full sync 8 (dest_helpers.hpp get_dest_limit).
SB_LIMIT_HALF, SB_LIMIT_FULL = 4, 8
# DEST sync mode (Refinement 4). "full": the op runs DEST in full sync whatever the caller asks, so an output subblock
# can hold 8 fp32 tiles (a 2x3 core block is one subblock instead of two 1x3 ones); the math/pack overlap it gives
# up is one pack of <= 8 tiles per subblock against kb * h * w tile-multiplies. "caller": the caller's
# dst_full_sync_en (False by default: half sync, 4-tile subblocks, the Phase 0 behaviour). Precision is unchanged
# (fp32 DEST either way).
DEST_SYNC = "caller"
# Line rotation (Refinement 4). The ceil split of a piece over a half's lines leaves the short remainder strip (or
# empty lines) on the same last lines for every piece, so those lines idle while the others set the matmul's critical
# path (flagged shape: 14 cols over 5 W-lines = 3,3,3,3,2 for all 8 pieces: 48 tiles on the busiest core vs 44.8
# mean). "piece": piece (owner, ch) gives line idx the strip (idx + owner * C + ch) % lines, so the short strip
# rotates over the lines (46 tiles). Only on an axis whose operand is STREAMed (reloaded per item): a resident A slab /
# STEP W window keeps its rows / cols across items. "none": the plain split (0 rotation, the pre-R4 kernels).
LINE_ROTATE = "piece"
# Operand-line sender placement (Refinement 2). "Uniform": the first core of every line sends (all W-line senders
# of an M_ON_X plan stack in logical column 0 and share one NoC0 link: est. 110 us for the W read on the flagged
# shape). "Staggered": line g's sender is core g % line_len of its line (a diagonal: every sender on its own column
# and row; est. 43 us). The kernels only ask "am I my line's sender", so either placement runs the same code.
SENDER_PLACEMENT = "Staggered"
# Split feed (bucket algorithms, 2026-12-14): every LOAD window is cut in two parts, each read and multicast by its own
# sender of the line (second families "a2" / "w2", sender half a line from the first), as the ttnn op's resident
# regime does. W splits only with kb >= 2. Override with _PLAN_OVERRIDES["feed_split"] or TT_MRS_FEED_SPLIT =
# "none" | "a" | "w" | "aw".
# Why it was tried: the stage ablation (a05u24, fastest chip) says the operand feed costs 30% of deepseek_v3_q_a_proj,
# 18% of kimi_k31_o_proj, 16% of glm53_dense_ffn_down, mostly its DRAM-read half, and the perf calculator ranks
# the split feed first for the q_a / o_proj / FC shapes.
# Measured (eval/ccl_perf, 5 experiments, fastest / slowest chip vs "none"): "aw" deepseek_v3_q_a_proj -2.6 / +2.4%,
# glm53_q_a_proj_rows +0.1 / +2.6%, glm53_o_proj +3.9 / +4.2%, kimi_k31_o_proj -3.1 / -0.5%, kimi_k27_dflash_fc
# +0.7 / +1.5%, glm53_dense_ffn_down +2.4 / +1.8%; "w" alone is no better. Golden-correct on all six, but a second
# sender does not recover the feed's share: the feed is not bound by one core's read issue. Off by default.
FEED_SPLIT = "none"
# Tiles per operand multicast round (Refinement 2): a LOAD window is read and multicast in rounds of about this many
# tiles, the reads of round r + 1 in flight while round r is multicast (kernels: stream_window). 0 = one round per
# window (the read-all / barrier / send schedule). Capped by MAX_ROUND_TILES (reads per transaction id).
MCAST_ROUND_TILES = 0
# Multicast issued without waiting for its source to drain (SourceL1Guard::CallerManaged): the sender's next DRAM
# read overlaps it (kernels: stream_window). False = the blocking send.
ASYNC_MCAST = True
MAX_ROUND_TILES = 255  # NOC_MAX_TRANSACTION_ID_COUNT: outstanding reads one trid can count
L1_HEADROOM = 64 * 1024
CHUNK_CANDIDATES = (1, 2, 4)
CHUNK_TIE = 0.03
# Ties go to the largest C whose pieces still give a core at least MIN_PIECE_TILES output tiles (P); with none that
# large, to the C with the largest P. Each core's share of a piece is one fabric packet of min(7, P) tiles, so a
# small P means many tiny packets: glm53_q_a_proj_rows took C = 4 (P = 1) at 92.9 us, C = 1 (P = 4) runs 53.1 us;
# deepseek_v3_q_a_proj / kimi_k3_q_a_proj C = 2 (P = 2) 56.4 / 86.0 us, C = 1 (P = 3) 44.9 / 63.0 us. With a large P the
# larger C still wins (the first send starts earlier): kimi_k31_o_proj C = 2 (P = 6) 146.0 us, C = 1 (P = 12) 183.4 us
# (eval/ccl_perf, fastest chip, a05u24, 2026-12-14).
MIN_PIECE_TILES = 4
# ranking constants for choose_chunks (Blackhole p150; the rule only ranks C, it is not a perf claim)
_CLK_HZ = 1.35e9
_TILE_K_CYCLES = {  # cycles per 32x32x32 tile-multiply step per fidelity
    "LoFi": 16,
    "HiFi2": 32,
    "HiFi3": 48,
    "HiFi4": 64,
}
_DRAM_BYTES_PER_S = 400e9

# command bits of the item word (twins of mrs::item in kernels/matmul_reduce_scatter_common.hpp)
LOAD_A, LOAD_W = 1 << 24, 1 << 25
ARR_FWD, ARR_BWD = 1 << 26, 1 << 27
OUT_FWD, OUT_BWD = 1 << 28, 1 << 29
FINAL = 1 << 30
FWD, BWD = 0, 1
# CB ids (twins of mrs::cb)
CB_ACT, CB_WEIGHT, CB_SPILL, CB_FINISHED, CB_LAND_FWD, CB_LAND_BWD, CB_ZERO, CB_PORT_STAGE = 0, 1, 2, 3, 4, 5, 6, 8
CB_HOLD = 7  # finish=hold: fp32 matmul of an item with arrival(s) before its add (twin of mrs::cb::HOLD)
# Finish of an item with arrival(s) (overlap_first_send). "hook": wait + add inside the matmul helper's hook after
# the FIRST output subblock (the rest of the item's matmul runs after the arrival). "hold": the whole matmul first,
# packed fp32 to cb_hold, then wait + reload (lossless) + the same adds.
FINISH = "hook"
NUM_CBS = 64  # circular buffers per core (NUM_CIRCULAR_BUFFERS): length of the per-CB unpack_to_dest_mode list
SEM_CONSUMED_FWD, SEM_CONSUMED_BWD, SEM_COUNT = 0, 1, 2
MBOX_STRIDE = 16  # bytes between a port's mailbox words (one word per served core); passed to the port reader as CT

CALL, STEP, STREAM = "CALL", "STEP", "STREAM"
M_ON_Y, M_ON_X = "M_ON_Y", "M_ON_X"
RING, LINE = "RING", "LINE"

# Private knob pins for perf work: keys "C", "kb", "orientation", "a_mode", "w_mode", "sender_placement",
# "round_tiles", "async_mcast", "d_stage", "port_read_depth", "stage_batch", "flush_group", "port_rows", "port_noc",
# "line_order", "dest_sync", "line_rotate", "d_fin", "l1_acc", "pack",
# "kb_rule".
_PLAN_OVERRIDES: dict = {}
# perf work only: TT_MRS_OVERRIDES='{"C": 1}' pins knobs from the environment (merged in at import)
_PLAN_OVERRIDES.update(json.loads(os.environ.get("TT_MRS_OVERRIDES") or "{}"))


def _ablations():
    """Stage ablations for the perf breakdown (kernels: mrs::ablate). TT_MRS_ABLATE = comma list of
    no_xfer / no_math / no_read / no_mcast / no_dram. Results are WRONG under any ablation: measure with CCL_PERF_QUICK=1 only.
    """
    names = {n.strip().lower() for n in os.environ.get("TT_MRS_ABLATE", "").split(",") if n.strip()}
    bad = names - {"no_xfer", "no_math", "no_read", "no_mcast", "no_dram"}
    if bad:
        raise ValueError(f"TT_MRS_ABLATE: unknown stage(s) {sorted(bad)}")
    return sorted(names)


# Line end chips (overlap_first_send). An end chip's outgoing link carries G - 1 blocks, the most of any link, and it
# can only start once the chip's first item is finished: its first item's operand load + matmul is exposed. The end
# chips have compute slack (their items wait on the link, not the reverse), so there: kb_end <= Kt / 4 (the first
# matmul starts on K-block 0 while the rest of the first item's A / W still streams) and finish=hold (the own-block
# add right after its arrival). The middle chips keep the plan (they are compute-saturated: a smaller kb or the hold
# pack/reload slows them). "plan" = no end-chip change.
END_POLICY = "first_send"


def _feed_split_mode():
    """FEED_SPLIT, pinned by _PLAN_OVERRIDES["feed_split"] or (perf work) the TT_MRS_FEED_SPLIT environment variable."""
    return str(_PLAN_OVERRIDES.get("feed_split", os.environ.get("TT_MRS_FEED_SPLIT", FEED_SPLIT)))


def _feed_split(a_len, w_len, kb):
    """(split A, split W) for one chip's program: each family splits only with a second core on its line, W only
    with two k-rows per window to share."""
    mode = _feed_split_mode()
    if mode not in ("none", "a", "w", "aw"):
        raise ValueError(f"feed_split={mode}: none, a, w or aw")
    return ("a" in mode and a_len >= 2), ("w" in mode and w_len >= 2 and kb >= 2)


def _end_policy(plan):
    if _PLAN_OVERRIDES.get("end_policy", END_POLICY) != "first_send":
        return {}
    cap = min(plan.kb, max(1, plan.Kt // 4))
    kb_end = max(d for d in range(1, cap + 1) if plan.Kt % d == 0)
    return {"kb": kb_end, "finish": "hold"}


def _finish():
    return _PLAN_OVERRIDES.get("finish", FINISH)


CB_WMC_RING = 10  # W multicast hand-off (Perf 2): reader -> writer round ring (scratch, never pushed)


def _zones():
    """Per-stage device zones (kernels: MaybeDeviceZoneScope, permanent). TT_MRS_ZONES=1 compiles them in (define
    MRS_ZONES); off by default, because the zones overflow the device profiler's buffer in the eval/ccl_perf harness
    (2500 calls per experiment). Turn on for a single profiled call: scripts/run_safe_pytest.sh --profile."""
    return os.environ.get("TT_MRS_ZONES", "") == "1"


def _split(n, k):
    """n tiles into k contiguous strips, the first n % k one tile longer."""
    base, rem = divmod(n, k)
    return [base + (1 if i < rem else 0) for i in range(k)]


def _line_extent(extent, lines, idx):
    """Twin of mrs::line_extent: tiles of line idx under the ceil split (0 when the split runs out)."""
    per = -(-extent // lines)
    off = idx * per
    return 0 if off >= extent else min(per, extent - off)


def _subblock(core_m, core_n, limit):
    """Twin of mrs::choose_subblock: the largest h * w <= limit with h | core_m and w | core_n (ties: wider w)."""
    best = (1, 1)
    for h in range(1, min(core_m, limit) + 1):
        if core_m % h:
            continue
        w = 1
        while w <= core_n and h * w <= limit:
            if core_n % w == 0 and h * w >= best[0] * best[1]:
                best = (h, w)
            w += 1
    return best


def _piece_rot(plan, owner, ch):
    """(M-line, N-line) rotation of piece (owner, ch): the same on every chip and in every kernel (item word bits
    16-23, port unit word bits 8-15). Twin of mrs::item::rot_m / rot_n; mrs::line_extent applies it."""
    if _PLAN_OVERRIDES.get("line_rotate", LINE_ROTATE) == "none":
        return 0, 0
    k = owner * plan.C + ch
    rm = k % plan.lines_m if plan.a_mode == STREAM else 0
    rn = k % plan.lines_n if plan.w_mode == STREAM else 0
    return rm, rn


def _a_halves_match(plan, items):
    """True iff, on this chip, every item's A window is identical in both halves for every M line: same LOAD bit (a
    function of the item index only), same core_m and same first global A row (twins of the reader's line_extent /
    row0). Then an M_ON_X plan's two half-column A-lines carry the same bytes in the same push order, and one
    full-column A-line (one DRAM read, one multicast to all gy cores) feeds both halves (a_shared_halves, Perf 2).
    Holds for -1 when the chunks cut the block's columns (every piece has all blk_rows rows) and the A rotation is
    0 (A resident) or the halves walk the same owners (Line); never when the chunks cut rows (the halves own
    different rows)."""
    lm = plan.lines_m
    for i in range(len(items[0])):
        rows = []
        for h in range(HALVES):
            o, ch, _ = items[h][i]
            pr, _, r0, _ = plan.pieces[h][ch]
            rm, _ = _piece_rot(plan, o, ch)
            per = -(-pr // lm)
            base = (o * plan.blk_rows if plan.scatter_rows else 0) + r0
            rows.append(
                tuple(
                    (
                        0 if ((m + rm) % lm) * per >= pr else min(per, pr - ((m + rm) % lm) * per),
                        base + ((m + rm) % lm) * per,
                    )
                    for m in range(lm)
                )
            )
        if rows[0] != rows[1]:
            return False
    return True


def _fidelity_name(fid):
    return str(fid).split(".")[-1]


@dataclass
class Plan:
    G: int
    Mt: int
    Kt: int
    Nt: int
    scatter_rows: bool
    blk_rows: int
    blk_cols: int
    along_cols: bool
    C: int
    pieces: list  # [h][ch] = (pr, pc, r0, c0) inside the block
    orientation: str
    lines_m: int
    lines_n: int
    nom_m: int
    nom_n: int
    P: int  # slot tiles: nom_m * nom_n (P_fin = P_land)
    kb: int
    a_mode: str
    w_mode: str
    a_slabs: int
    w_slabs: int
    gx: int
    gy: int
    rect_w: int
    half_h: int
    a_tile_bytes: int
    w_tile_bytes: int
    footprint: int = 0
    budget: int = 0
    d_fin: int = D_FIN  # cb_finished piece slots
    full_sync: bool = False  # DEST full sync (DEST_SYNC / the caller's dst_full_sync_en); sets sb_limit
    extra: dict = field(default_factory=dict)

    @property
    def nkb(self):
        return self.Kt // self.kb

    @property
    def sb_limit(self):
        """Output subblock tile limit: the one value compute, writer and spill sizing all use."""
        return SB_LIMIT_FULL if self.full_sync else SB_LIMIT_HALF

    @property
    def spill_pages(self):
        """cb_partial_spill capacity: P rounded up to a multiple of every output-subblock size any core packs. The
        matmul helper spills one subblock per push, and a push must not straddle the FIFO end; the compute realigns
        the (empty) spill FIFO to its base before every piece, so with this capacity every push lands whole."""
        sizes = set()
        for half in self.pieces:
            for pr, pc, _, _ in half:
                for mi in range(self.lines_m):
                    cm = _line_extent(pr, self.lines_m, mi)
                    for ni in range(self.lines_n):
                        cn = _line_extent(pc, self.lines_n, ni)
                        if cm and cn:
                            h, w = _subblock(cm, cn, self.sb_limit)
                            sizes.add(h * w)
        step = math.lcm(*sizes) if sizes else 1
        return -(-self.P // step) * step

    @property
    def round_tiles(self):
        return int(_PLAN_OVERRIDES.get("round_tiles", MCAST_ROUND_TILES))

    @property
    def a_round_tiles(self):
        """A tiles per multicast round (the A window is dense, rounds are flat tile ranges)."""
        window = self.nom_m * self.kb
        want = self.round_tiles or window
        return max(1, min(want, window, MAX_ROUND_TILES))

    @property
    def w_round_rows(self):
        """W k-rows (nom_n tiles each) per multicast round."""
        want = (self.round_tiles or self.kb * self.nom_n) // self.nom_n
        return max(1, min(want, self.kb, MAX_ROUND_TILES // self.nom_n))

    def cap_pages(self, which):
        mode, nom, slabs = (
            (self.a_mode, self.nom_m, self.a_slabs) if which == "A" else (self.w_mode, self.nom_n, self.w_slabs)
        )
        if mode == STREAM:
            return D_STREAM * nom * self.kb
        if mode == STEP:
            return nom * self.Kt
        return slabs * nom * self.Kt


def _pieces(blk_rows, blk_cols, C):
    along_cols = blk_cols >= blk_rows
    long = blk_cols if along_cols else blk_rows
    strips = _split(long, HALVES * C)
    pieces = [[None] * C for _ in range(HALVES)]
    off = 0
    for s, ln in enumerate(strips):
        h, ch = divmod(s, C)
        pieces[h][ch] = (blk_rows, ln, 0, off) if along_cols else (ln, blk_cols, off, 0)
        off += ln
    return along_cols, pieces


def _orient(pieces, rect_w, half_h, orientation):
    lm, ln = (half_h, rect_w) if orientation == M_ON_Y else (rect_w, half_h)
    cost = max(sum(-(-pr // lm) * -(-pc // ln) for pr, pc, _, _ in half) for half in pieces)
    nom_m = max(-(-pr // lm) for half in pieces for pr, _, _, _ in half)
    nom_n = max(-(-pc // ln) for half in pieces for _, pc, _, _ in half)
    return cost, lm, ln, nom_m, nom_n


def _landing_pages_per_dir(G, C, schedule):
    """Arrivals per core per direction, worst chip (the landing scratch is one mesh-wide allocation)."""
    if schedule == RING:
        return (G - 1) * C, (G - 1) * C
    fwd = max(((G - p) * C if p > 0 else 0) for p in range(G))
    bwd = max(((p + 1) * C if p < G - 1 else 0) for p in range(G))
    return fwd, bwd


def _l1_size(mesh):
    try:
        return int(mesh.l1_size_per_core())
    except Exception:  # noqa: BLE001
        return 1572864 if "BLACKHOLE" in str(mesh.arch()).upper() else 1499136


def _l1_budget(mesh):
    """L1 this call may fill: from the allocator base up to the lowest L1 buffer already on the mesh (static CBs
    grow up from the base, this call's slot scratch is allocated top-down below that buffer), minus headroom. The
    output (when L1) is allocated before the plan, so it is already below `lowest`."""
    base = int(ttnn._ttnn.device.GetAllocatorBaseAddress(mesh, ttnn.BufferType.L1))
    low = mesh.lowest_occupied_compute_l1_address()
    top = int(low) if low is not None else _l1_size(mesh)
    return top - base - L1_HEADROOM


def _footprint(plan, schedule, fin=None):
    P = plan.P
    a = plan.cap_pages("A") * plan.a_tile_bytes
    w = plan.cap_pages("W") * plan.w_tile_bytes
    spill = plan.spill_pages * FP32_TILE_BYTES if plan.nkb > 1 else 0
    spill += plan.spill_pages * FP32_TILE_BYTES if (fin or _finish()) == "hold" else 0  # cb_hold
    fwd, bwd = _landing_pages_per_dir(plan.G, plan.C, schedule)
    land = (max(fwd, bwd) if schedule == RING else fwd + bwd) * P
    return a + w + spill + (plan.d_fin * P + land) * BF16_TILE_BYTES + BF16_TILE_BYTES


def _divisors_desc(n):
    return [d for d in range(n, 0, -1) if n % d == 0]


def _with_modes(plan, schedule, a_mode, w_mode, kb):
    plan.a_mode, plan.w_mode, plan.kb = a_mode, w_mode, kb
    plan.footprint = _footprint(plan, schedule)
    return plan.footprint <= plan.budget


def _choose_residency(plan, schedule):
    """Regime selection (op_design "Regime selection"): owner-invariant operand residency first."""
    inv, var = ("A", "W") if not plan.scatter_rows else ("W", "A")
    # chunks cut the block's long side: the invariant operand's slab varies with the chunk iff that side is its own
    inv_varies = (not plan.along_cols) if inv == "A" else plan.along_cols
    var_chunk_invariant = (not plan.along_cols) if var == "W" else plan.along_cols
    plan.a_slabs = plan.C if (inv == "A" and inv_varies) else 1
    plan.w_slabs = plan.C if (inv == "W" and inv_varies) else 1
    kb0 = min(plan.Kt, 8)

    def modes(inv_m, var_m):
        return (inv_m, var_m) if inv == "A" else (var_m, inv_m)

    inv_mode = CALL if _with_modes(plan, schedule, *modes(CALL, STREAM), kb0) else STREAM
    var_mode = STREAM
    if var_chunk_invariant and plan.C > 1 and _with_modes(plan, schedule, *modes(inv_mode, STEP), kb0):
        var_mode = STEP
    for im, vm in ((inv_mode, var_mode), (inv_mode, STREAM), (STREAM, STREAM)):
        for kb in _divisors_desc(plan.Kt):
            if _with_modes(plan, schedule, *modes(im, vm), kb):
                return True
    return False


KB_SPLIT_C1 = True  # see _tune_plan


def _tune_plan(plan, schedule):
    """Two measured refinements on top of the largest K-block that fits (eval/ccl_perf, fastest chip, LoudBox 1x4,
    2026-12-15/16; each change only where it keeps the plan inside the L1 budget):

    Ring, one K-block (nkb = 1): run two K-blocks (kb = the largest divisor of Kt <= Kt / 2). Forced kb = Kt / 2:
    mimo_v26_flash_o_proj -10.3%, kimi_k31_q_a_proj_rows -5.7%, deepseek_v3_q_a_proj -3.7%, glm53_q_a_proj_rows
    -3.3%, kimi_k31_o_proj -3.3%, kimi_k27_dflash_fc +0.2%. The same cut on Line plans measures 0 to +0.5%.

    Line: LINE_D_FIN cb_finished slots when the plan's K-block still fits (kimi_k3_o_proj -4.6%; kda_o_proj,
    q_a_proj, dspark_fc, dense_ffn_down_packed4 within +-0.3%). Where the extra slots would cost K-block size it
    keeps D_FIN: kimi_k3_dense_ffn_down with D_FIN = 4 drops kb 12 -> 8 and runs +13.8%.
    """
    if schedule == RING and plan.nkb == 1 and plan.Kt >= 2:
        kb = plan.kb
        half = max(d for d in range(1, plan.Kt // 2 + 1) if plan.Kt % d == 0)
        if not _with_modes(plan, schedule, plan.a_mode, plan.w_mode, half):
            _with_modes(plan, schedule, plan.a_mode, plan.w_mode, kb)
    # Ring, one chunk (an item is a whole owner block), two K-blocks, >= 6 output tiles per core: four K-blocks.
    # The first matmul waits for a whole first window and C = 1 has no smaller item to hide it; with packer L1 acc
    # the extra boundaries are cheap. kb / 2 measured (a05u28, 2026-12-21): glm53_dense_ffn_down -5.6%, mimo
    # mlp_down -6.5%, glm53_o_proj -3.5%, mimo o_proj -2.8%; the same cut where C = 2 or P = 3: +1.6% to +4.4%.
    if (
        _PLAN_OVERRIDES.get("kb_rule", KB_SPLIT_C1)
        and schedule == RING
        and plan.C == 1
        and plan.nkb == 2
        and plan.P >= 6
        and plan.Kt >= 4
    ):
        kb = plan.kb
        quarter = max(d for d in range(1, plan.kb // 2 + 1) if plan.Kt % d == 0)
        if not _with_modes(plan, schedule, plan.a_mode, plan.w_mode, quarter):
            _with_modes(plan, schedule, plan.a_mode, plan.w_mode, kb)
    if schedule == LINE and plan.d_fin < LINE_D_FIN:
        d_fin = plan.d_fin
        plan.d_fin = LINE_D_FIN
        if not _with_modes(plan, schedule, plan.a_mode, plan.w_mode, plan.kb):
            plan.d_fin = d_fin
            _with_modes(plan, schedule, plan.a_mode, plan.w_mode, plan.kb)


def _apply_overrides(plan, schedule):
    ov = _PLAN_OVERRIDES
    if "d_fin" in ov:
        plan.d_fin = int(ov["d_fin"])
    if "a_mode" in ov or "w_mode" in ov or "kb" in ov or "d_fin" in ov:
        _with_modes(plan, schedule, ov.get("a_mode", plan.a_mode), ov.get("w_mode", plan.w_mode), ov.get("kb", plan.kb))


def _plan_for_C(base, C, schedule, budget):
    along_cols, pieces = _pieces(base["blk_rows"], base["blk_cols"], C)
    rect_w, half_h = base["rect_w"], base["half_h"]
    orient = _PLAN_OVERRIDES.get("orientation")
    cands = [orient] if orient else [M_ON_Y, M_ON_X]
    best = None
    for o in cands:
        cost, lm, ln, nom_m, nom_n = _orient(pieces, rect_w, half_h, o)
        key = (cost, nom_m * nom_n)
        if best is None or key < best[0]:
            best = (key, o, lm, ln, nom_m, nom_n)
    (_, cost_p), o, lm, ln, nom_m, nom_n = best[0], best[1], best[2], best[3], best[4], best[5]
    plan = Plan(
        G=base["G"],
        Mt=base["Mt"],
        Kt=base["Kt"],
        Nt=base["Nt"],
        scatter_rows=base["scatter_rows"],
        blk_rows=base["blk_rows"],
        blk_cols=base["blk_cols"],
        along_cols=along_cols,
        C=C,
        pieces=pieces,
        orientation=o,
        lines_m=lm,
        lines_n=ln,
        nom_m=nom_m,
        nom_n=nom_n,
        P=nom_m * nom_n,
        kb=1,
        a_mode=STREAM,
        w_mode=STREAM,
        a_slabs=1,
        w_slabs=1,
        gx=base["gx"],
        gy=base["gy"],
        rect_w=rect_w,
        half_h=half_h,
        a_tile_bytes=base["a_tile_bytes"],
        w_tile_bytes=base["w_tile_bytes"],
        budget=budget,
        full_sync=base["full_sync"],
    )
    plan.extra["tiles_per_core"] = best[0][0]
    fits = _choose_residency(plan, schedule)
    return plan, fits


def _dram_bytes(plan):
    """Bytes the line senders read per chip per call under the plan's residency (one half's items x 2)."""
    total = 0
    NI = plan.G * plan.C
    for h in range(HALVES):
        for i in range(NI):
            ch = i % plan.C
            pr, pc, _, _ = plan.pieces[h][ch]
            if _loads(plan, "A", i):
                total += pr * plan.Kt * plan.a_tile_bytes
            if _loads(plan, "W", i):
                total += pc * plan.Kt * plan.w_tile_bytes
    return total + plan.blk_rows * plan.blk_cols * BF16_TILE_BYTES


def _loads(plan, which, i):
    """LOAD (new data) vs credit-only REUSE of item i's windows. Items come in groups of C chunks per owner."""
    mode, slabs = (plan.a_mode, plan.a_slabs) if which == "A" else (plan.w_mode, plan.w_slabs)
    if mode == STREAM:
        return True
    if mode == STEP:
        return i % plan.C == 0
    return i < slabs


def make_plan(mesh, a_shape, w_shape, *, G, scatter_dim, schedule, fidelity, a_dtype, w_dtype, dst_full_sync_en=False):
    """plan = make_plan(...): every knob once (op_design "Every knob is a parameter")."""
    Mt, Kt, Nt = a_shape[-2] // TILE, a_shape[-1] // TILE, w_shape[-1] // TILE
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    if gy % 2:
        raise ValueError(f"matmul_reduce_scatter: the worker grid height {gy} must be even (two halves)")
    scatter_rows = scatter_dim == -2
    base = dict(
        G=G,
        Mt=Mt,
        Kt=Kt,
        Nt=Nt,
        scatter_rows=scatter_rows,
        blk_rows=Mt // G if scatter_rows else Mt,
        blk_cols=Nt if scatter_rows else Nt // G,
        gx=gx,
        gy=gy,
        rect_w=gx - 1,
        half_h=gy // 2,
        a_tile_bytes=ttnn.tile_size(a_dtype),
        w_tile_bytes=ttnn.tile_size(w_dtype),
        # before any footprint: the spill capacity depends on the subblock sizes this mode allows
        full_sync=bool(dst_full_sync_en) or _PLAN_OVERRIDES.get("dest_sync", DEST_SYNC) == "full",
    )
    budget = _l1_budget(mesh)
    long = max(base["blk_rows"], base["blk_cols"])
    cyc = _TILE_K_CYCLES.get(_fidelity_name(fidelity), 32)

    if "C" in _PLAN_OVERRIDES:
        plan, fits = _plan_for_C(base, int(_PLAN_OVERRIDES["C"]), schedule, budget)
    else:
        scored = []
        for C in CHUNK_CANDIDATES:
            if HALVES * C > long:
                continue
            plan, fits = _plan_for_C(base, C, schedule, budget)
            t_mm = G * plan.extra["tiles_per_core"] * Kt * cyc / _CLK_HZ
            t_dram = _dram_bytes(plan) / _DRAM_BYTES_PER_S
            scored.append((max(t_mm, t_dram), C, plan, fits))
        if not scored:
            scored = [(0.0, 1, *_plan_for_C(base, 1, schedule, budget))]
        best_t = min(s[0] for s in scored)
        # ties (within CHUNK_TIE) go to the larger C (the first send starts earlier) while its pieces keep
        # P >= MIN_PIECE_TILES per core; below that, to the largest P (fewer, fuller packets)
        tied = [s for s in scored if s[0] <= best_t * (1 + CHUNK_TIE)]
        full = [s for s in tied if s[2].P >= MIN_PIECE_TILES]
        if full:
            _, C, plan, fits = max(full, key=lambda s: s[1])
        else:
            _, C, plan, fits = max(tied, key=lambda s: (s[2].P, -s[1]))
        # clamp up: the smallest C >= C* whose per-core footprint fits L1 (C_L1)
        while not fits and HALVES * (C + 1) <= long:
            C += 1
            plan, fits = _plan_for_C(base, C, schedule, budget)
    if not fits:
        raise ValueError(
            f"matmul_reduce_scatter: no chunk count fits L1 for A{tuple(a_shape)} W{tuple(w_shape)} "
            f"(footprint {plan.footprint} > budget {plan.budget}; the short-side cut C_short is not built)"
        )
    _tune_plan(plan, schedule)
    _apply_overrides(plan, schedule)
    return plan


# ---------------------------------------------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------------------------------------------


def _line_owner_order(G, p):
    """Line owner order of chip p (LINE_ORDER), own block last."""
    others = [b for b in range(G) if b != p]
    if _PLAN_OVERRIDES.get("line_order", LINE_ORDER) == "slot":

        def slot(b):
            return p if b > p else G - 1 - p

        return sorted(others, key=lambda b: (slot(b), -abs(b - p))) + [p]

    def arrival(b):  # hops travelled + rank in the upstream farthest-first stream; 0 = no arrival (an end chip)
        if b > p:
            return 0 if p == 0 else p + (G - 1 - b)
        return 0 if p == G - 1 else (G - 1 - p) + b

    def out_load(b):  # owners this chip sends on the item's link
        return G - 1 - p if b > p else p

    return sorted(others, key=lambda b: (arrival(b), out_load(b), -abs(b - p))) + [p]


def chip_items(G, p, C, schedule):
    """Per half: [(owner, ch, flags)] in transport order (flags: ARR_*, OUT_*, FINAL; LOAD_* added later)."""
    halves = []
    for h in range(HALVES):
        items = []
        if schedule == RING:
            sign = 1 if h == 0 else -1
            arr, out = (ARR_FWD, OUT_FWD) if h == 0 else (ARR_BWD, OUT_BWD)
            for t in range(G):
                o = (p - sign * (1 + t)) % G
                f = (arr if t > 0 else 0) | (out if t < G - 1 else FINAL)
                items += [(o, ch, f) for ch in range(C)]
        else:
            for b in _line_owner_order(G, p):
                if b > p:
                    f = (ARR_FWD if p > 0 else 0) | OUT_FWD
                elif b < p:
                    f = (ARR_BWD if p < G - 1 else 0) | OUT_BWD
                else:
                    f = FINAL | (ARR_FWD if p > 0 else 0) | (ARR_BWD if p < G - 1 else 0)
                items += [(b, ch, f) for ch in range(C)]
        halves.append(items)
    return halves


def arrival_ordinals(items, arr_bit):
    """{(owner, ch): ordinal} of the items carrying arr_bit, in item order."""
    out = {}
    for o, ch, f in items:
        if f & arr_bit:
            out[(o, ch)] = len(out)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Cached per-mesh resources (global semaphores, scratch): created once, a later call only patches addresses
# ---------------------------------------------------------------------------------------------------------------

_SEM_CACHE: dict = {}
_MBOX_CACHE: dict = {}


def _crs_rect(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _port_rows():
    return _PLAN_OVERRIDES.get("port_rows", PORT_ROWS)


def _port_cell(plan, L, d, l):
    """Strip cell of port (direction d, link l) under PORT_ROWS (the single definition)."""
    sx = plan.gx - 1
    if _port_rows() == "top":
        return (sx, d * L + l)
    return (sx, l) if d == FWD else (sx, plan.half_h + l)


def _strip_crs(plan, L):
    return ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))
            for d in (FWD, BWD)
            for c in (_port_cell(plan, L, d, l) for l in range(L))
        ]
    ).merge(ttnn.CoreRangeSet([]))


def _semaphores(mesh, plan, L):
    key = (id(mesh), plan.gx, plan.gy, L, _port_rows())
    if key not in _SEM_CACHE:
        rect = _crs_rect(0, 0, plan.rect_w - 1, plan.gy - 1)
        strip = _strip_crs(plan, L)
        sems = (
            ttnn.create_global_semaphore(mesh, rect, 0),  # arrivals travelling fwd
            ttnn.create_global_semaphore(mesh, rect, 0),  # arrivals travelling bwd
            ttnn.create_global_semaphore(mesh, strip, 0),  # ready (ports)
        )
        ttnn.synchronize_device(mesh)  # every counter is zero before any chip's first call
        _SEM_CACHE[key] = (mesh, sems)
    return tuple(int(ttnn.get_global_semaphore_address(s)) for s in _SEM_CACHE[key][1])


def _mailbox(mesh, plan, L, mbox_words):
    """Port mailboxes: one word per served matmul core on each port core. Persistent per (mesh, rect, L) -- its size
    depends on the grid and the link count only, never on the plan -- zeroed once at creation and re-armed to 0 by
    the port reader at the end of every call (trace-safe: no host write per call)."""
    key = (id(mesh), plan.gx, plan.gy, L, _port_rows())
    if key not in _MBOX_CACHE:
        import torch  # host-side only

        n_ports = 2 * L
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_strip_crs(plan, L), (1, mbox_words), ttnn.ShardOrientation.ROW_MAJOR),
        )
        mbox = ttnn.from_torch(
            torch.zeros((n_ports, mbox_words), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=mc,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        ttnn.synchronize_device(mesh)
        _MBOX_CACHE[key] = (mesh, mbox)
    return _MBOX_CACHE[key][1]


def _slots(mesh, plan, pages):
    """cb_finished + cb_landing_* backing: one bf16 HEIGHT_SHARDED L1 tensor over the matmul rectangle, allocated
    per call like any intermediate (the mesh allocator gives it the same address on every chip, which the remote
    landing writes need). Its contents never cross a call: finished slots are packed before they are read, landing
    slots are written by a peer only after both chips passed this call's ready fence, so a fresh allocation is
    safe and nothing persistent is ever deallocated inside a call."""
    mm = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            _crs_rect(0, 0, plan.rect_w - 1, plan.gy - 1), (pages * TILE, TILE), ttnn.ShardOrientation.ROW_MAJOR
        ),
    )
    n_cores = plan.rect_w * plan.gy
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([n_cores * pages * TILE, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, mm
    )


# ---------------------------------------------------------------------------------------------------------------
# The mesh program
# ---------------------------------------------------------------------------------------------------------------


def _group_coords(mesh, cluster_axis):
    rows, cols = tuple(mesh.shape)
    if cluster_axis == 1:
        return [[(r, c) for c in range(cols)] for r in range(rows)]
    return [[(r, c) for r in range(rows)] for c in range(cols)]


def _node(mesh, coord):
    return mesh.get_fabric_node_id(ttnn.MeshCoordinate(*coord))


def links_per_hop(mesh, cluster_axis, schedule):
    """Usable links on every hop the schedule uses (both directions; the wrap for a ring)."""
    counts = []
    for grp in _group_coords(mesh, cluster_axis):
        G = len(grp)
        for s in range(G):
            for t in ((s + 1) % G, (s - 1) % G):
                if schedule == LINE and abs(t - s) != 1:
                    continue
                counts.append(len(ttnn.get_forwarding_link_indices(mesh, _node(mesh, grp[s]), _node(mesh, grp[t]))))
    return min(counts) if counts else 0


def _arrival_groups(served, group, L):
    """{(direction, core k): [follower cores]}: a port's served cores in groups of `group` consecutive walk positions;
    the last of each group (the leader) gets the flushed fabric increment and forwards it to the rest. Twin of the port
    sender's `leader` test ((j % group) == group - 1 or the last position)."""
    out = {}
    for (d, l), lst in served.items():
        for g0 in range(0, len(lst), group):
            members = lst[g0 : g0 + group]
            out[(d, members[-1]["k"])] = members[:-1]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Port NoCs: where each link's Ethernet core is (PORT_NOC)
# ---------------------------------------------------------------------------------------------------------------

# Blackhole with NoC translation: Ethernet core i (i-th non-harvested entry of the SoC descriptor's eth list) has
# translated coordinate (20 + i, 25); Tensix columns are compacted around harvested ones (fabric_all_gather example).
_BH_ETH_TRANSLATED_X0 = 20
_SWAP_CACHE = {}


def _soc(mesh):
    import yaml  # host-side only

    root = os.environ.get("TT_METAL_HOME") or str(Path(__file__).resolve().parents[4])
    return yaml.safe_load(open(os.path.join(root, "tt_metal", "soc_descriptors", "blackhole_140_arch.yaml")))


def _chip_maps(mesh, soc, desc, coord):
    """(physical eth list, translated?, translated->physical Tensix x) of the chip at `coord`."""
    node = _node(mesh, coord)
    uid = int(ttnn.cluster.get_chip_unique_id_from_fabric_node_id(mesh, int(node.mesh_id), int(node.chip_id)))
    arch_eth = [tuple(int(v) for v in e.split("-")) for e in soc["eth"]]
    cols = sorted({int(w.split("-")[0]) for w in soc["functional_workers"]})
    for chip, u in desc.get("chip_unique_ids", {}).items():
        if int(u) != uid:
            continue
        h = desc.get("harvesting", {}).get(chip, {})
        emask, tmask = int(h.get("eth_harvesting_mask", 0)), int(h.get("harvest_mask", 0))
        translated = bool(h.get("noc_translation", False))
        live = [x for i, x in enumerate(cols) if not (tmask >> i) & 1]
        t2p = {cols[k]: px for k, px in enumerate(live)} if translated else {}
        return [e for i, e in enumerate(arch_eth) if not (emask >> i) & 1], translated, t2p
    return None, False, {}


def _swapped_ports(mesh, plan, L, cluster_axis, schedule):
    """{(coord, d, l)}: the ports that run reader NoC1 / sender NoC0 (PORT_NOC). Derived on the host once per mesh
    and layout. Carve-out: only on Blackhole with NoC translation (the channel -> Ethernet-core rule below is verified
    there only); anywhere else every port keeps sender NoC1."""
    if _PLAN_OVERRIDES.get("port_noc", PORT_NOC) != "far" or "BLACKHOLE" not in str(mesh.arch()).upper():
        return frozenset()
    key = (id(mesh), plan.gx, plan.gy, L, cluster_axis, schedule, _port_rows())
    if key in _SWAP_CACHE:
        return _SWAP_CACHE[key][1]
    hops = []  # (coord, d, peer, link id, l)
    for grp in _group_coords(mesh, cluster_axis):
        G = len(grp)
        for p, coord in enumerate(grp):
            for d in (FWD, BWD):
                q = p + 1 if d == FWD else p - 1
                if schedule == RING:
                    q %= G
                elif not 0 <= q < G:
                    continue
                ids = ttnn.get_forwarding_link_indices(mesh, _node(mesh, coord), _node(mesh, grp[q]))
                hops += [(coord, d, grp[q], ids[l], l) for l in range(min(L, len(ids)))]
    conns = {}
    for coord, _, peer, link, _ in hops:
        conns.setdefault(coord, []).append((peer, link))
    soc = _soc(mesh)
    # Host only (no device program, no host sync): a connection's first runtime arg is its Ethernet channel, and on
    # Blackhole with NoC translation channel c's router sits at translated (20 + c, 25) -- verified against a device
    # probe of conn.edm_noc_x / edm_noc_y on every connection of the 2x4 LoudBox (Perf 1, transport_link_rate).
    eth = {}
    for coord, lst in conns.items():
        for peer, link in lst:
            args = ttnn.setup_fabric_connection(
                mesh, _node(mesh, coord), _node(mesh, peer), link, ttnn.ProgramDescriptor(), ttnn.CoreCoord(0, 0)
            )
            eth[(coord, peer, link)] = (_BH_ETH_TRANSLATED_X0 + int(args[0]), 25)
    desc = __import__("yaml").safe_load(open(ttnn.cluster.serialize_cluster_descriptor()))
    nx = int(soc["grid"]["x_size"])
    swapped = set()
    for coord, d, peer, link, l in hops:
        eth_list, translated, t2p = _chip_maps(mesh, soc, desc, coord)
        ex, _ = eth[(coord, peer, link)]
        if not translated or eth_list is None:
            continue  # carve-out: the channel rule holds under NoC translation only
        ex = eth_list[ex - _BH_ETH_TRANSLATED_X0][0]
        v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*_port_cell(plan, L, d, l)))
        px = t2p.get(v.x, v.x)
        if (ex - px) % nx < (px - ex) % nx:  # NoC0 (+X) reaches the Ethernet column in fewer hops than NoC1 (-X)
            swapped.add((coord, d, l))
    _SWAP_CACHE[key] = (mesh, frozenset(swapped))
    return _SWAP_CACHE[key][1]


def create_mesh_program_descriptor(
    mesh,
    a,
    w,
    out,
    plan,
    *,
    cluster_axis,
    schedule,
    num_links,
    fidelity,
    payload_bytes,
    math_approx_mode=False,
    dst_full_sync_en=False,
):
    L = num_links
    G = plan.G
    ablate = _ablations()
    async_mcast = bool(_PLAN_OVERRIDES.get("async_mcast", ASYNC_MCAST))
    defines = [(f"MRS_ABLATE_{n.upper()}", "1") for n in ablate] + ([("MRS_ZONES", "1")] if _zones() else [])
    C = plan.C
    NI = G * C
    P = plan.P
    rect_w, gy, half_h = plan.rect_w, plan.gy, plan.half_h
    sx = plan.gx - 1
    if max(plan.lines_m, plan.lines_n) > 16:
        raise ValueError("matmul_reduce_scatter: more than 16 lines per half (the line rotation is a 4-bit field)")
    if 2 * L > gy:
        raise ValueError(f"matmul_reduce_scatter: {2 * L} port cores do not fit the strip of {gy} cells")
    pack = _PLAN_OVERRIDES.get("pack", PACK_PIECES)
    pack = 2 * P <= payload_bytes // BF16_TILE_BYTES if pack == "auto" else bool(pack)
    pkt_tiles = max(1, payload_bytes // BF16_TILE_BYTES if pack else min(payload_bytes // BF16_TILE_BYTES, P))
    d_stage = int(_PLAN_OVERRIDES.get("d_stage", D_STAGE))
    batch = int(_PLAN_OVERRIDES.get("stage_batch", STAGE_BATCH))
    read_depth = int(_PLAN_OVERRIDES.get("port_read_depth", PORT_READ_DEPTH))
    flush_group = max(1, int(_PLAN_OVERRIDES.get("flush_group", ARRIVAL_FLUSH_GROUP)))
    if not (1 <= batch <= 7 and 1 <= read_depth <= 15 and read_depth + batch <= d_stage):
        raise ValueError(f"matmul_reduce_scatter: port pipeline depth {read_depth} + batch {batch} > stage {d_stage}")

    swapped = _swapped_ports(mesh, plan, L, cluster_axis, schedule)
    arr_fwd_sem, arr_bwd_sem, ready_sem = _semaphores(mesh, plan, L)
    arr_fwd_max, arr_bwd_max = _landing_pages_per_dir(G, C, schedule)
    alias = schedule == RING  # a ring core receives one direction only: both landing CBs share one region
    # D_land: landing slots per direction = every arrival of the call (no upstream credits needed)
    D_land = max(1, arr_fwd_max, arr_bwd_max)
    D_land_fwd = D_land_bwd = D_land
    max_served = rect_w * gy  # a port serves at most the whole rectangle (Line, L = 1)
    mbox_words = max_served * (MBOX_STRIDE // 4)
    mbox = _mailbox(mesh, plan, L, mbox_words)
    fin_pages = plan.d_fin * P
    slots = _slots(mesh, plan, fin_pages + D_land_fwd * P + (0 if alias else D_land_bwd * P))
    slots_addr = int(slots.buffer_address())
    fin_bytes = fin_pages * BF16_TILE_BYTES
    land_fwd_off = fin_bytes
    land_bwd_off = fin_bytes if alias else fin_bytes + D_land_fwd * P * BF16_TILE_BYTES
    mbox_addr = int(mbox.buffer_address())

    rect = _crs_rect(0, 0, rect_w - 1, gy - 1)
    virt = lambda c: mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
    groups = _group_coords(mesh, cluster_axis)
    chip_pos = {coord: (gi, p) for gi, grp in enumerate(groups) for p, coord in enumerate(grp)}
    items_by_pos = {p: chip_items(G, p, C, schedule) for p in range(G)}

    # LOAD flags per item index (same on every chip and half: they depend on the chunk / owner grouping only)
    def load_bits(i):
        return (LOAD_A if _loads(plan, "A", i) else 0) | (LOAD_W if _loads(plan, "W", i) else 0)

    def item_words(p):
        def rot_bits(o, ch):
            rm, rn = _piece_rot(plan, o, ch)
            return (rm << 16) | (rn << 20)

        return [
            [o | (ch << 8) | rot_bits(o, ch) | f | load_bits(i) for i, (o, ch, f) in enumerate(items)]
            for items in items_by_pos[p]
        ]

    piece_words = []
    for h in range(HALVES):
        for ch in range(C):
            pr, pc, r0, c0 = plan.pieces[h][ch]
            piece_words += [pr | (pc << 16), r0 | (c0 << 16)]

    # matmul cores: index k (row-major in the rectangle) -> link k % L; (m_idx, n_idx) by orientation
    cores = []
    for y in range(gy):
        for x in range(rect_w):
            h = 0 if y < half_h else 1
            yl = y - h * half_h
            m_idx, n_idx = (yl, x) if plan.orientation == M_ON_Y else (x, yl)
            cores.append(dict(x=x, y=y, h=h, m=m_idx, n=n_idx, k=y * rect_w + x))

    def port_cell(d, l):
        return _port_cell(plan, L, d, l)

    def served_halves(d):
        return (0,) if (schedule == RING and d == FWD) else (1,) if schedule == RING else (0, 1)

    def neighbour(p, d):
        q = p + 1 if d == FWD else p - 1
        if schedule == RING:
            return q % G
        return q if 0 <= q < G else None

    def units(p, d):
        """Items of the served half that leave chip p in direction d: (item index, ch, ordinal downstream)."""
        out_bit, arr_bit = (OUT_FWD, ARR_FWD) if d == FWD else (OUT_BWD, ARR_BWD)
        h = served_halves(d)[0]
        q = neighbour(p, d)
        if q is None:
            return []
        down = arrival_ordinals(items_by_pos[q][h], arr_bit)
        return [(i, ch, down[(o, ch)]) for i, (o, ch, f) in enumerate(items_by_pos[p][h]) if f & out_bit]

    served = {}
    for d in (FWD, BWD):
        for l in range(L):
            served[(d, l)] = [c for c in cores if c["k"] % L == l and c["h"] in served_halves(d)]
    slot_of = {(d, l, c["k"]): j for (d, l), lst in served.items() for j, c in enumerate(lst)}
    followers = _arrival_groups(served, flush_group, L)

    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    a_dtype, w_dtype = a.dtype, w.dtype

    def _mm_cts(plan, fin):
        reader_ct = [
            plan.Kt,
            plan.kb,
            plan.nkb,
            plan.nom_m,
            plan.nom_n,
            plan.lines_m,
            plan.lines_n,
            plan.blk_rows,
            plan.blk_cols,
            plan.Nt,
            int(plan.scatter_rows),
            C,
            NI,
            plan.a_tile_bytes,
            plan.w_tile_bytes,
            plan.a_round_tiles,
            plan.w_round_rows,
            int(async_mcast),
            int(plan.cap_pages("A") < 2 * plan.nom_m * plan.kb),
            int(plan.cap_pages("W") < 2 * plan.kb * plan.nom_n),
            int(
                w.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
                and w.memory_config().buffer_type == ttnn.BufferType.DRAM
            ),
            int(plan.a_mode != STREAM and plan.w_mode == STREAM),  # w_first: the resident family's credits go last
            *a_ct,
            *w_ct,
        ]
        compute_ct = [
            plan.kb,
            plan.nkb,
            plan.nom_m,
            plan.nom_n,
            plan.lines_m,
            plan.lines_n,
            C,
            NI,
            P,
            P,
            plan.sb_limit,
            plan.spill_pages,
            int(fin == "hold"),
            plan.spill_pages,  # cb_hold capacity: P rounded up to a multiple of every subblock size
            int(bool(_PLAN_OVERRIDES.get("l1_acc", PACKER_L1_ACC))),
        ]
        return reader_ct, compute_ct

    writer_ct = [C, NI, P, P, plan.d_fin, plan.lines_m, plan.lines_n, plan.blk_cols, BF16_TILE_BYTES, plan.sb_limit, *o_ct]
    port_reader_ct = [
        C,
        P,
        plan.d_fin,
        pkt_tiles,
        d_stage,
        plan.lines_m,
        plan.lines_n,
        BF16_TILE_BYTES,
        read_depth,
        MBOX_STRIDE,
        flush_group,
        int(pack),
    ]

    a_lines_rows = plan.orientation == M_ON_Y  # A-lines are rows of a half (W-lines its columns), else swapped
    mc_cfg = ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=True)
    placement_name = _PLAN_OVERRIDES.get("sender_placement", SENDER_PLACEMENT)
    sender_placement = getattr(ttnn.McastSenderPlacement, placement_name)

    mesh_desc = ttnn.MeshProgramDescriptor()
    import copy as _copy

    for coord, (gi, p) in chip_pos.items():
        program = ttnn.ProgramDescriptor()
        # per-chip knobs (overlap_first_send): "end" / "mid" override dicts for the Line end / middle chips
        is_end = schedule == LINE and p in (0, G - 1)
        _ov = _PLAN_OVERRIDES.get("end" if is_end else "mid", _end_policy(plan) if is_end else {})
        pc = _copy.copy(plan)
        if "kb" in _ov:
            pc.kb = int(_ov["kb"])
        fin_c = _ov.get("finish", _finish())
        if _ov and _footprint(pc, schedule, fin_c) > plan.budget:
            # carve-out (cannot fit): this chip's smaller K-block adds a spill and cb_hold; past the L1 budget it
            # keeps the plan's K-block and finish
            pc, fin_c = plan, _finish()
        reader_ct, compute_ct = _mm_cts(pc, fin_c)
        key = "|".join(
            str(v)
            for v in (
                "mrs",
                coord,
                schedule,
                L,
                G,
                plan.Mt,
                plan.Kt,
                plan.Nt,
                plan.scatter_rows,
                C,
                plan.orientation,
                pc.kb,
                plan.a_mode,
                plan.w_mode,
                placement_name,
                _port_rows(),
                _PLAN_OVERRIDES.get("line_order", LINE_ORDER),
                _PLAN_OVERRIDES.get("line_rotate", LINE_ROTATE),
                pc.a_round_tiles,
                pc.w_round_rows,
                async_mcast,
                a_dtype,
                w_dtype,
                _fidelity_name(fidelity),
                bool(math_approx_mode),
                plan.full_sync,
                pkt_tiles,
                d_stage,
                batch,
                read_depth,
                flush_group,
                pack,
                out.memory_config().buffer_type,
                slots_addr,  # the per-call slot scratch: a different address is a different landing map
                mbox_addr,
                *ablate,
                _zones(),
                fin_c,
                sorted((d, l) for (c, d, l) in swapped if c == coord),
                _feed_split_mode(),
            )
        )
        program.custom_program_hash = int.from_bytes(hashlib.sha1(key.encode()).digest()[:8], "little") >> 1

        # ---- CBs ----
        cbs = [
            ttnn.CBDescriptor(
                total_size=pc.cap_pages("A") * plan.a_tile_bytes,
                core_ranges=rect,
                format_descriptors=[ttnn.CBFormatDescriptor(CB_ACT, a_dtype, plan.a_tile_bytes)],
            ),
            ttnn.CBDescriptor(
                total_size=pc.cap_pages("W") * plan.w_tile_bytes,
                core_ranges=rect,
                format_descriptors=[ttnn.CBFormatDescriptor(CB_WEIGHT, w_dtype, plan.w_tile_bytes)],
            ),
            ttnn.cb_descriptor_from_sharded_tensor(CB_FINISHED, slots, 0, fin_bytes),
            ttnn.cb_descriptor_from_sharded_tensor(CB_LAND_FWD, slots, land_fwd_off, D_land_fwd * P * BF16_TILE_BYTES),
            ttnn.cb_descriptor_from_sharded_tensor(CB_LAND_BWD, slots, land_bwd_off, D_land_bwd * P * BF16_TILE_BYTES),
            ttnn.CBDescriptor(
                total_size=BF16_TILE_BYTES,
                core_ranges=rect,
                format_descriptors=[ttnn.CBFormatDescriptor(CB_ZERO, ttnn.bfloat16, BF16_TILE_BYTES)],
            ),
        ]
        wmc_rpw = -(-pc.kb // pc.w_round_rows)  # W rounds per window
        wmc_ring = 2 * wmc_rpw + 2  # two windows' rounds + the sentinel are the most ever outstanding
        cbs.append(
            ttnn.CBDescriptor(
                total_size=-(-wmc_ring * 8 // 16) * 16,
                core_ranges=rect,
                format_descriptors=[ttnn.CBFormatDescriptor(CB_WMC_RING, ttnn.bfloat16, -(-wmc_ring * 8 // 16) * 16)],
            )
        )
        if fin_c == "hold":
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=pc.spill_pages * FP32_TILE_BYTES,
                    core_ranges=rect,
                    format_descriptors=[ttnn.CBFormatDescriptor(CB_HOLD, ttnn.float32, FP32_TILE_BYTES)],
                )
            )
        if pc.nkb > 1:
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=pc.spill_pages * FP32_TILE_BYTES,
                    core_ranges=rect,
                    format_descriptors=[ttnn.CBFormatDescriptor(CB_SPILL, ttnn.float32, FP32_TILE_BYTES)],
                )
            )

        # ---- matmul kernels ----
        words = item_words(p)
        common = [
            int(a.buffer_address()),
            int(w.buffer_address()),
            int(out.buffer_address()),
            mbox_addr,
            arr_fwd_sem,
            arr_bwd_sem,
            *piece_words,
            *words[0],
            *words[1],
        ]
        mm_rts = [ttnn.RuntimeArgs() for _ in range(3)]
        for c in cores:
            pf = virt(port_cell(FWD, c["k"] % L))
            pb = virt(port_cell(BWD, c["k"] % L))
            args = [
                c["m"],
                c["n"],
                c["h"],
                pf.x | (pf.y << 16),
                pb.x | (pb.y << 16),
                slot_of.get((FWD, c["k"] % L, c["k"]), 0) * MBOX_STRIDE,
                slot_of.get((BWD, c["k"] % L, c["k"]), 0) * MBOX_STRIDE,
            ]
            f_fwd = [virt((f["x"], f["y"])) for f in followers.get((FWD, c["k"]), [])]
            f_bwd = [virt((f["x"], f["y"])) for f in followers.get((BWD, c["k"]), [])]
            args += [len(f_fwd), len(f_bwd), *[v.x | (v.y << 16) for v in f_fwd + f_bwd]]
            for rt in mm_rts:
                rt[c["x"]][c["y"]] = list(args)
        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp"),
            defines=defines,
            core_ranges=rect,
            compile_time_args=reader_ct,
            runtime_args=mm_rts[0],
            common_runtime_args=common,
            config=ttnn.ReaderConfigDescriptor(),
        )
        compute_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fidelity,
            fp32_dest_acc_en=True,  # a floor: the cross-chip adds run in the matmul's DEST
            math_approx_mode=bool(math_approx_mode),  # no SFPU op in the kernel: accepted, has no effect
            dst_full_sync_en=plan.full_sync,  # plan.sb_limit is sized for this mode
        )
        if pc.nkb > 1 or fin_c == "hold":
            # The fp32 K-block spill is reloaded with copy_tile. Through SrcA it is truncated to TF32 on every
            # reload (a systematic shrink of ~2e-4 per K-block: 0.95x on K = 8448 at kb = 1); unpacked straight to
            # DEST it is lossless. The spill CB is only ever read by that reload, never through SrcA/SrcB.
            # cb_hold (finish=hold) is the same: reloaded straight to DEST only, so the add sees the exact fp32 sum.
            modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
            if pc.nkb > 1:
                modes[CB_SPILL] = ttnn.UnpackToDestMode.UnpackToDestFp32
            if fin_c == "hold":
                modes[CB_HOLD] = ttnn.UnpackToDestMode.UnpackToDestFp32
            compute_cfg.unpack_to_dest_mode = modes
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp"),
            defines=defines,
            core_ranges=rect,
            compile_time_args=compute_ct,
            runtime_args=mm_rts[1],
            common_runtime_args=common,
            config=compute_cfg,
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp"),
            defines=defines,
            core_ranges=rect,
            compile_time_args=writer_ct,
            runtime_args=mm_rts[2],
            common_runtime_args=common,
            config=ttnn.WriterConfigDescriptor(),
        )
        program.semaphores = [
            ttnn.SemaphoreDescriptor(id=s, core_ranges=rect, initial_value=0)
            for s in (SEM_CONSUMED_FWD, SEM_CONSUMED_BWD)
        ]
        # A-lines and W-lines (fixed sender = the first core of each line); W attaches after A
        a_group, a_order = (
            (rect_w, ttnn.McastCoreOrder.RowMajor) if a_lines_rows else (half_h, ttnn.McastCoreOrder.ColumnMajor)
        )
        w_group, w_order = (
            (half_h, ttnn.McastCoreOrder.ColumnMajor) if a_lines_rows else (rect_w, ttnn.McastCoreOrder.RowMajor)
        )
        sender_cfg = ttnn.McastFixedSenderConfig(sender_index=0, placement=sender_placement)
        if not a_lines_rows and _a_halves_match(plan, items_by_pos[p]):
            # both halves need the same A rows: the A-lines are whole rect columns (one sender per column; with
            # Staggered placement column g's sender is cell y = g, the W-line sender of row g)
            a_group = gy
        split_a, split_w = _feed_split(a_group, w_group, pc.kb)
        mc_a = ttnn.Mcast(mesh, mc_cfg, rect, a_group, sender_cfg, a_order)
        # W multicast on NoC1, sent by the writer (BRISC, NoC1) from its polling loop, while the reader (NCRISC,
        # NoC0) only reads W and posts each landed round (Perf 2, w_mcast_brisc_noc1); receivers keep receive() on
        # the reader (acks on NoC0). The host attach checks that every attached kernel on a sender core runs on the
        # multicast NoC: present the reader as a NoC1 kernel while attaching, then restore its config.
        mc_w = ttnn.Mcast(
            mesh, ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake=True), rect, w_group, sender_cfg, w_order
        )
        mc_a.attach(program, "a", [reader], SEM_COUNT)
        per_family = mc_a.next_semaphore_id() - SEM_COUNT  # every family takes as many ids (same handshake config)
        w_first_sem = mc_a.next_semaphore_id()
        if split_a:
            # second A sender half a line away (Staggered: line g's second sender is cell (g + len/2) % len)
            mc_a2 = ttnn.Mcast(
                mesh,
                mc_cfg,
                rect,
                a_group,
                ttnn.McastFixedSenderConfig(sender_index=a_group // 2, placement=sender_placement),
                a_order,
            )
            mc_a2.attach(program, "a2", [reader], w_first_sem)
            w_first_sem = mc_a2.next_semaphore_id()
        sem_ready = w_first_sem + per_family * (2 if split_w else 1)
        sem_freed = sem_ready + 1
        wmc_defs = [
            ("MRS_WMC_RING", str(wmc_ring)),
            ("MRS_WMC_CB", str(CB_WMC_RING)),
            ("MRS_WMC_SEM_READY", str(sem_ready)),
            ("MRS_WMC_SEM_FREED", str(sem_freed)),
            ("MRS_SPLIT_A", "1" if split_a else "0"),
            ("MRS_SPLIT_W", "1" if split_w else "0"),
        ]
        reader.defines = list(reader.defines) + wmc_defs
        writer.defines = list(writer.defines) + wmc_defs
        reader_cfg = reader.config
        reader.config = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
        )
        mc_w.attach(program, "w", [reader, writer], w_first_sem)
        last_w = mc_w
        if split_w:
            mc_w2 = ttnn.Mcast(
                mesh,
                ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake=True),
                rect,
                w_group,
                ttnn.McastFixedSenderConfig(sender_index=w_group // 2, placement=sender_placement),
                w_order,
            )
            mc_w2.attach(program, "w2", [reader, writer], mc_w.next_semaphore_id())
            last_w = mc_w2
        reader.config = reader_cfg
        if last_w.next_semaphore_id() != sem_ready:
            raise RuntimeError(f"W multicast hand-off: semaphore ids {last_w.next_semaphore_id()} != {sem_ready}")
        program.semaphores = list(program.semaphores) + [
            ttnn.SemaphoreDescriptor(id=s, core_ranges=rect, initial_value=0) for s in (sem_ready, sem_freed)
        ]
        kernels = [reader, compute, writer]

        # ---- ports ----
        pr_rt, ps_rt = {}, {}  # cell -> args; one RuntimeArgs per port kernel group (PORT_NOC) below
        port_cells, swapped_cells = [], []
        for d in (FWD, BWD) if "no_xfer" not in ablate else ():
            q = neighbour(p, d)
            if q is None:
                continue
            opp = BWD if d == FWD else FWD
            my_units = units(p, d)
            peer_units = units(q, opp)
            send_ready = len(peer_units) > 0
            if not my_units and not send_ready:
                continue
            land_off = land_fwd_off if d == FWD else land_bwd_off
            assert all(od < D_land for _, _, od in my_units), "an arrival ordinal exceeds the landing slots"
            src_node, dst_node = _node(mesh, coord), _node(mesh, groups[gi][q])
            link_ids = ttnn.get_forwarding_link_indices(mesh, src_node, dst_node)
            for l in range(L):
                cell = port_cell(d, l)
                core = ttnn.CoreCoord(*cell)
                port_cells.append(cell)
                if (coord, d, l) in swapped:
                    swapped_cells.append(cell)
                core_words = []
                for c in served[(d, l)]:
                    v = virt((c["x"], c["y"]))
                    core_words.append(v.x | (v.y << 8) | (c["m"] << 16) | (c["n"] << 21) | (c["h"] << 26))
                unit_words = []
                h_d = served_halves(d)[0]
                for i, ch, od in my_units:
                    rm, rn = _piece_rot(plan, items_by_pos[p][h_d][i][0], ch)
                    unit_words += [i, ch | (rm << 8) | (rn << 12) | (od << 16)]
                pr_rt[cell] = [
                    len(core_words),
                    len(my_units),
                    SEM_CONSUMED_FWD if d == FWD else SEM_CONSUMED_BWD,
                    *core_words,
                    *unit_words,
                ]
                rv = virt(port_cell(opp, l))
                dn = dst_node
                ps_args = [
                    len(core_words),
                    len(my_units),
                    slots_addr + land_off,
                    arr_fwd_sem if d == FWD else arr_bwd_sem,
                    ready_sem,
                    int(send_ready),
                    rv.x,
                    rv.y,
                    int(dn.chip_id),
                    int(dn.mesh_id),
                    *core_words,
                    *unit_words,
                ]
                ps_args += list(ttnn.setup_fabric_connection(mesh, src_node, dst_node, link_ids[l], program, core))
                ps_rt[cell] = ps_args
        if port_cells:
            port_sender_ct = [
                C,
                P,
                D_land,
                pkt_tiles,
                d_stage,
                plan.lines_m,
                plan.lines_n,
                BF16_TILE_BYTES,
                batch,
                flush_group,
                int(pack),
            ]
            port_crs = ttnn.CoreRangeSet(
                [ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in port_cells]
            ).merge(
                ttnn.CoreRangeSet([])
            )  # merged into strip rectangles (DISPATCH-BOUND rule)
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=d_stage * pkt_tiles * BF16_TILE_BYTES,
                    core_ranges=port_crs,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(CB_PORT_STAGE, ttnn.bfloat16, pkt_tiles * BF16_TILE_BYTES)
                    ],
                )
            )
            # PORT_NOC: the swapped ports' kernels are a second group with the NoCs exchanged
            for cells, r_noc, s_noc in (
                ([c for c in port_cells if c not in swapped_cells], ttnn.NOC.NOC_0, ttnn.NOC.NOC_1),
                (swapped_cells, ttnn.NOC.NOC_1, ttnn.NOC.NOC_0),
            ):
                if not cells:
                    continue
                crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cells]).merge(
                    ttnn.CoreRangeSet([])
                )
                prt, srt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for c in cells:
                    prt[c[0]][c[1]] = pr_rt[c]
                    srt[c[0]][c[1]] = ps_rt[c]
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_reader.cpp"),
                        core_ranges=crs,
                        defines=[("MRS_ZONES", "1")] if _zones() else [],
                        compile_time_args=port_reader_ct,
                        runtime_args=prt,
                        common_runtime_args=[slots_addr, mbox_addr, *piece_words],
                        config=ttnn.DataMovementConfigDescriptor(
                            processor=ttnn.DataMovementProcessor.RISCV_1, noc=r_noc
                        ),
                    )
                )
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_sender.cpp"),
                        core_ranges=crs,
                        defines=[("MRS_ZONES", "1")] if _zones() else [],
                        compile_time_args=port_sender_ct,
                        runtime_args=srt,
                        common_runtime_args=list(piece_words),
                        config=ttnn.DataMovementConfigDescriptor(
                            processor=ttnn.DataMovementProcessor.RISCV_0, noc=s_noc
                        ),
                    )
                )
        program.cbs = cbs
        program.kernels = kernels
        r, cc = coord
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, cc), ttnn.MeshCoordinate(r, cc))] = program
    return mesh_desc, [slots, mbox]
