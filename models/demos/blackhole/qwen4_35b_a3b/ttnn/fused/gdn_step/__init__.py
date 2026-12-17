# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_step`` for Qwen4-35B-A3B at TP4: one GDN decode step from the fused projection to the gated output, one
program per layer. Ported from main's qwen38_flash_next ``ttnn/fused/gdn_step`` (origin/main 4ce3c493b43) with the head
counts taken from ``gdn_dims`` (8 value / 4 q-k heads per chip, GQA 2); the compute kernel is unchanged (per-item
body), the reader/writer take the head counts and the derived tile ids by define.

Covers the conv ring slot write, the z/a/b slices, conv + SiLU, the head split, the decay and write gates, both l2
norms, the fp32 delta-rule state update, the read-out, the gated RMSNorm and the sigmoid gate. One core per (lane,
value head) item; the state stays fp32 and is updated in place. The 1-row body runs it at rows = 1 and the
batched-lanes body (``_forward_decode_lanes_fused`` in ttnn/gdn.py) at rows = B, lane u = state slot u and ring row u.
Rounding follows tt/gdn.py (the oracle), not the chain, so the tolerance class is COMPONENT; ``reference_step`` is the
kernel's arithmetic in torch.
"""

from __future__ import annotations

import contextlib
import math
import os

import torch
import torch.nn.functional as F

import ttnn

from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as dims

from .. import program as fp
from ..registry import COMPONENT, FusedKernel, register

NAME = "gdn_step"
# program.kernel_source is rooted at the qwen38 tree; this package's kernels live next to this file
KERNEL_ROOT = "models/demos/blackhole/qwen4_35b_a3b/ttnn/fused"


def kernel_source(file: str) -> str:
    override = os.environ.get(
        "QWEN4_GDN_KERNEL_DIR"
    )  # the sim ladder's deliberately-broken kernel copies (tests/perf/gdn/snapout_mutants.sh); never set in the model
    if override:
        return os.path.join(override, file)
    relative = f"{KERNEL_ROOT}/{NAME}/kernels/{file}"
    if not (fp.REPO_ROOT / relative).is_file():
        raise FileNotFoundError(f"fused kernel source {relative} is absent under {fp.REPO_ROOT}")
    return relative


READER = kernel_source("reader.cpp")
WRITER = kernel_source("writer.cpp")
COMPUTE = kernel_source("compute.cpp")

HEADS = dims.HEADS
QK_HEADS = dims.QK_HEADS
HEAD_DIM = dims.HEAD_DIM
QK_WIDTH = QK_HEADS * HEAD_DIM
VALUE_WIDTH = HEADS * HEAD_DIM
QKV_WIDTH = 2 * QK_WIDTH + VALUE_WIDTH
A_COLUMN = QKV_WIDTH + VALUE_WIDTH
B_COLUMN = A_COLUMN + fp.TILE
PROJECTION_WIDTH = B_COLUMN + fp.TILE
STATE_TILES = 16
# The P3 configuration (QWEN4_GDN_PRESET=p3): every lever of the P3 pass, each still overridable by its own variable.  It needs
# the state allocated head-major and DRAM height-sharded (``state_memory_config``), see RESULT.md "State layout contract".
if os.environ.get("QWEN4_GDN_PRESET") == "p3":
    for _key, _value in {
        "QWEN4_GDN_CONV_BATCH": "1",
        "QWEN4_GDN_SILU_ROWS": "3",
        "QWEN4_GDN_TAPS_ROW": "1",
        "QWEN4_GDN_CONV_AHEAD": "3",
        "QWEN4_GDN_L2_EARLY": "1",
        "QWEN4_GDN_DEPTH_OUT": "3",
        "QWEN4_GDN_STATE_CHUNK": "4096",
        "QWEN4_GDN_STATE_SPLIT_TILES": "4",
        "QWEN4_GDN_OUT_SPLIT_TILES": "4",
    }.items():
        os.environ.setdefault(_key, _value)
# items of state buffered ahead of the compute (read side) and behind it (write side); env-gated, default as main
STATE_IN_WRITER = int(os.environ.get("QWEN4_GDN_STATE_IN_WRITER", "1"))  # the writer RISC prefetches every item's state
DEPTH_IN = int(os.environ.get("QWEN4_GDN_DEPTH_IN", "3" if STATE_IN_WRITER else "1"))
DEPTH_OUT = int(os.environ.get("QWEN4_GDN_DEPTH_OUT", "2"))
SPLIT_TILES = int(os.environ.get("QWEN4_GDN_STATE_SPLIT_TILES", "0"))  # last tiles of each item's state, read on NoC 1
OUT_SPLIT = int(
    os.environ.get("QWEN4_GDN_OUT_SPLIT_TILES", "0")
)  # last tiles of each item's new state, written on NoC 1
EPS = 1.0e-6

BF16, FP32 = ttnn.bfloat16, ttnn.float32
# (index, dtype, pages); indices must match the three kernels
CBS = (
    (0, BF16, 12),
    (1, BF16, 36),
    (2, BF16, 48),
    (3, BF16, 4),
    (4, BF16, 2),
    (5, FP32, 2),
    (6, BF16, 4),
    (8, BF16, 2),
    (9, FP32, 2),
    (10, BF16, 4),
    (11, BF16, 12),
    (12, BF16, 4),
    (13, BF16, 2),
    (14, BF16, 4),
    (15, FP32, 4),
    (16, FP32, 4),
    (17, FP32, 4),
    (18, FP32, 2),
    (19, FP32, 2),
    (22, FP32, 4),
    (23, FP32, 4),
    (26, BF16, 4),
    (27, FP32, 1),
    (29, FP32, 2),
    (30, BF16, 4),
    (31, BF16, 4),
)
CB_SNEW, CB_OUTS = 24, 25
CB_SNEW_B, CB_OUTS_B = 32, 33  # the NoC-1 part of the new state (OUT_SPLIT), aliased like CB_SNEW / CB_OUTS
CB_STATE_B, CB_SMM_B = 20, 21  # the NoC-1 part of the state (SPLIT_TILES), same layout as CB_STATE / CB_SMM
CB_STATE, CB_SMM = 7, 28  # one allocation: copy-only view (exact fp32 unpack) and matmul-operand view
# fp32 CBs consumed only by copy_tile (exact unpack to DST); matmul, reduce and broadcast operands stay Default
FP32_COPY_CBS = (5, 7, 18, 19, 22) + ((CB_STATE_B,) if SPLIT_TILES else ())

DEPTH_IN_ITEMS_ENV = "QWEN4_GDN_DEPTH_IN_ITEMS"


def depth_in_items_enabled() -> bool:
    """Opt-in (default off: it changes the default CB allocation).  ``QWEN4_GDN_DEPTH_IN_ITEMS=1`` sizes the state-in CBs (CB_STATE / CB_SMM and the NoC-1 part) for the busiest
    core's item count instead of the fixed ``DEPTH_IN``: one item per core at B <= 8 (frees 128 KB per core), two at B = 16, three at B = 32 (nothing freed).  Host only: the
    kernels take the page counts from the CB descriptors; the writer still prefetches every item (needs depth >= items, asserted in ``run``).
    """
    return os.environ.get(DEPTH_IN_ITEMS_ENV, "0") == "1"


def state_depth(max_items: int) -> int:
    return max_items if depth_in_items_enabled() else DEPTH_IN


def state_allocs(depth_in: int):
    """The four fp32 state allocations ``[(ids, tiles)]`` (several ids over one allocation = alias views): state in (copy view + matmul view), its NoC-1 part, new state, its NoC-1 part."""
    allocs = [((CB_STATE, CB_SMM), (STATE_TILES - SPLIT_TILES) * depth_in)]
    if SPLIT_TILES:
        allocs.append(((CB_STATE_B, CB_SMM_B), SPLIT_TILES * depth_in))
    allocs.append(((CB_SNEW, CB_OUTS), (STATE_TILES - OUT_SPLIT) * DEPTH_OUT))
    if OUT_SPLIT:
        allocs.append(((CB_SNEW_B, CB_OUTS_B), OUT_SPLIT * DEPTH_OUT))
    return allocs


ROWS_STUB_ENV = "QWEN4_GDN_ROWS_STUB"


def rows_stub() -> int:
    """G-A0 timing stub (default 1 = off, the kernels are compiled exactly as before): ``QWEN4_GDN_ROWS_STUB=R`` (2..8) runs the recurrence of every item R times on the L1-resident state
    (same inputs every time: NOT chained, the numbers are those of one row, the time that of R rows).  Needs one item per core (rows <= 8 at 8 heads) and ``QWEN4_GDN_DEPTH_IN_ITEMS=1`` +
    ``QWEN4_GDN_DEPTH_OUT=1`` (every state CB one item deep, so the extra push / pop cycles wrap the CB pointers exactly); ``run`` refuses anything else.
    """
    n = int(os.environ.get(ROWS_STUB_ENV, "1"))
    if not 1 <= n <= 8:
        raise ValueError(f"{ROWS_STUB_ENV} is the repetition count of the G-A0 stub, 1..8, got {n}")
    return n


CHUNK_ITEMS_ENV = "QWEN4_GDN_CHUNK_ITEMS"


def chunk_items_max() -> int:
    """K-A (D-760, B = 16): items per core the chunked / rows round accepts, default 1 (B <= 13: one (lane, head) item per core; refused otherwise, as before).  ``QWEN4_GDN_CHUNK_ITEMS=2`` lets B = 16 run (128 items on
    the 13 x 8 grid cores: 24 cores carry 2): the compute loop already runs the recurrence per item (front end and gated norm once per core), the state CBs are ``depth_in_items`` deep (2: 768,064 B of the 770,112 B budget).
    """
    n = int(os.environ.get(CHUNK_ITEMS_ENV, "1"))
    if n not in (1, 2):
        raise ValueError(f"{CHUNK_ITEMS_ENV} must be 1 or 2, got {n}")
    return n


def check_rows_stub(stub: int, max_items: int, snap_only: bool = False) -> None:
    """``snap_only`` (G-A0b V1: every repetition hands its state to the writer, so snew and outs advance together): the output CBs may be two items deep."""
    depth_out_ok = DEPTH_OUT == 1 or (snap_only and DEPTH_OUT in (1, 2))
    if stub > 1 and not (max_items <= chunk_items_max() and depth_out_ok and depth_in_items_enabled()):
        raise ValueError(
            f"{ROWS_STUB_ENV}={stub} needs one item per core (got {max_items}), QWEN4_GDN_DEPTH_OUT=1 (got {DEPTH_OUT}) and QWEN4_GDN_DEPTH_IN_ITEMS=1"
        )


ROWS_FULL_ENV = "QWEN4_GDN_ROWS_FULL"
ROWS_REPLAY_ENV = "QWEN4_GDN_ROWS_REPLAY"
FULL_PER_ROW, FULL_REC, FULL_SNAP = 1, 2, 4
REC_PAGE_BYTES = 1088  # one pending record: k row (4 tiles x 2 face halves x 64 B) | u row (512 B) | g (64 B)
REC_PAGE_ELEMS = REC_PAGE_BYTES // 4
CB_RK, CB_RU, CB_REC = (
    35,
    36,
    37,
)  # G-A0b: replay k / u row tiles (reader -> compute, fp32 x 4 each), record out (compute -> writer, fp32 x 9)
REC_TILES = 9
ROWS_CHUNKED_ENV = "QWEN4_GDN_ROWS_CHUNKED_STUB"
# G-A0c census stub CBs (all fp32 tiles; the lifetimes are not pooled here, the real kernel pools them, see KA_DESIGN.md): index -> pages
CHUNK_CBS = (
    (38, 5),  # cm: the lane's masks (strict, incl, one-hot select, identity, ones), reader-built
    (39, 4),  # qs: Q S_0
    (40, 2),  # gq: G = K K^T, QK = Q K^T
    (41, 1),  # ln: ln g of every row / head
    (42, 2),  # vc: the head's ln g / beta columns
    (43, 1),  # cu: cum
    (44, 1),  # cut: cum^T
    (45, 1),  # ec: e^cum
    (46, 1),  # bec: beta e^cum
    (47, 1),  # es: E strict
    (48, 1),  # ei: E inclusive
    (49, 1),  # ml: L
    (50, 1),  # qke: QK x E
    (51, 1),  # n1: I - L
    (52, 1),  # n2: L^2
    (53, 1),  # n3: I + L^2
    (54, 1),  # n4: (I - L)(I + L^2)
    (55, 1),  # n5: I + L^4
    (56, 1),  # iv: (I + L)^-1 (R > 4)
    (57, 4),  # r: beta V - beta e^cum K S_0
    (58, 4),  # u: U
    (59, 3),  # sh: the conv-shift matmul results
)


def rows_chunked() -> int:
    """G-A0c census stub of the chunked / WY form (default 0 = off, the kernels are compiled exactly as before): ``QWEN4_GDN_ROWS_CHUNKED_STUB=1`` runs the R = ``QWEN4_GDN_ROWS_STUB`` rows of every lane as ONE
    round (V2 replay of one record, K S_0 / Q S_0, the grams, the R x R lower-triangular solve as Neumann matmul products, U, o, the V2 record write, one state write) instead of R repetitions; ``2`` = the
    solve on the SFPU (``triangle_solve_tile``).  It implies ``QWEN4_GDN_ROWS_FULL=3`` and ``QWEN4_GDN_ROWS_REPLAY=1`` (the V2 shape: per-row o + records, one replay) and refuses other values.
    """
    n = int(os.environ.get(ROWS_CHUNKED_ENV, "0"))
    if n not in (0, 1, 2):
        raise ValueError(f"{ROWS_CHUNKED_ENV} is 0 (off), 1 (Neumann solve) or 2 (SFPU solve), got {n}")
    return n


REC_STRIDE_ENV = "QWEN4_GDN_REC_STRIDE"
CHUNK_OPT_ENV = (
    "QWEN4_GDN_CHUNK_OPT"  # the real variants of the chunked stub (kernels/compute.cpp: GDN_CHUNK_OPT), 0 .. 127
)
MAX_W = (
    8  # rows per user of the wide round (iface.MAX_W): the page stride of one item's pending records in the wide model
)
CHUNK_REAL_ENV = (
    "QWEN4_GDN_CHUNK_REAL"  # G-A1: the chunked round is the REAL one (kernels: GDN_CHUNK_REAL), see ``chunk_real``
)
CB_GAM, CB_TAB, CB_RU2 = (
    60,
    61,
    62,
)  # G-A1: the replay decay scale tile (writer -> compute), the writer's table / g scratch (one 1 KiB page), the scaled u rows (compute)
TAB_SCRATCH_BYTES = 1024  # 32 lane words (128 B) + up to 8 g segments of 64 B
CHUNK_STUB_ENV = "QWEN4_GDN_CHUNK_STUB"  # 1: the G-A0c census stub (timing only, tokens not the serial path's) instead of the real round: read at import
KERNEL_REAL = (
    os.environ.get(CHUNK_STUB_ENV, "0") != "1"
)  # G-A1: the chunked kernel is the REAL round (conv from the stacked ring, ADV-driven replay, round-row layout j B + u); False = the census stub: ``QWEN4_WIDE_GDN=chunk`` is then a TIMING path (KA_DESIGN.md section 13)


CB_SH = 59  # the census stub's conv-shift matmul results (not allocated by the real round)


TILE_LANES_ENV = "QWEN4_GDN_TILE_LANES"


def tile_lanes() -> int:
    """K7 half-tile layout (D-796, default 0 = off, the kernels are compiled exactly as before): ``QWEN4_GDN_TILE_LANES=TL`` (a divisor of 16) lays B > TL lanes out as B / TL projection / output TILES ("halves", half h =
    lanes h TL .. h TL + TL - 1, row j TL + u of tile h: each half is the 32-row layout of TL lanes).  One item per core, a core touches only its item's half (page shift h tiles, ring rows h TL ..), the stacked ring,
    the state, the records and the commit table keep their lane layouts.  B = 8, W = 8 (64 rows) is TL = 4 on 64 cores.  Real chunked round only (``QWEN4_GDN_CHUNK_REAL=1``).
    """
    n = int(os.environ.get(TILE_LANES_ENV, "0"))
    if n and (16 % n or n > 16):
        raise ValueError(f"{TILE_LANES_ENV} is 0 (off) or a divisor of 16, got {n}")
    return n


def half_lanes(projection_rows: int, tl: int) -> int:
    """The lanes of a half-tile layout projection ``[1, 1, 32 H, W]`` (H halves of TL lanes)."""
    if projection_rows % fp.TILE or projection_rows < fp.TILE:
        raise ValueError(
            f"{TILE_LANES_ENV}={tl}: the projection must be whole 32-row tiles (one per half), got {projection_rows} rows"
        )
    return projection_rows // fp.TILE * tl


def check_chunk_real(width: int, lanes: int, ring_stack, table, rec) -> None:
    """The G-A1 host contract of one real chunked launch: R = ``width`` rows per lane, ``lanes`` lanes (users, a divisor of 16: a user's history rows stay inside one tile face), B * W <= 32; the chunk variant with the
    writer-built chunk inputs; the stacked ring of the same W; the commit table; the records."""
    if not rows_chunked():
        raise ValueError(f"{CHUNK_REAL_ENV}=1 needs {ROWS_CHUNKED_ENV} (the chunked round)")
    if int(os.environ.get(CHUNK_OPT_ENV, "0")) & 3 != 3:
        raise ValueError(f"{CHUNK_REAL_ENV}=1 needs {CHUNK_OPT_ENV} & 3 == 3 (the writer builds the replay inputs)")
    tl = tile_lanes()
    if tl:  # K7: H halves of TL lanes, each half one tile (TL x W <= 32); the ring keeps lane = tile row (<= 32 lanes)
        if not (2 <= width <= MAX_W and lanes % tl == 0 and lanes <= fp.TILE and tl * width <= fp.TILE):
            raise ValueError(
                f"{CHUNK_REAL_ENV}=1 {TILE_LANES_ENV}={tl}: {lanes} lanes must be halves of {tl} lanes, {tl} x {width} rows must fit one tile, 2 <= W <= {MAX_W}"
            )
    elif not (2 <= width <= MAX_W and 1 <= lanes <= 16 and 16 % lanes == 0 and lanes * width <= fp.TILE):
        raise ValueError(
            f"{CHUNK_REAL_ENV}=1: {lanes} lanes x {width} rows must fit one tile, 2 <= W <= {MAX_W}, lanes a divisor of 16"
        )
    if ring_stack is None or table is None or rec is None:
        raise ValueError(f"{CHUNK_REAL_ENV}=1 needs ring_stack, table and rec")
    shape = tuple(ring_stack.shape)
    if (  # the model's stack is allocated for its widest round (W_max + 3 roles); a narrower round (K-F's adaptive widths) uses its first width + 3 roles
        len(shape) != 4
        or shape[:2] != (1, 1)
        or shape[3] != QKV_WIDTH
        or shape[2] % 32
        or not width <= shape[2] // 32 - 3 <= MAX_W
        or ring_stack.dtype != BF16
        or ring_stack.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(
            f"ring_stack must be bf16 tile [1, 1, 32 (W_max + 3), {QKV_WIDTH}] with {width} <= W_max <= {MAX_W}, got {ring_stack.shape} {ring_stack.dtype}"
        )
    if table.dtype != ttnn.uint32 or table.layout != ttnn.ROW_MAJOR_LAYOUT or tuple(table.shape)[-1] < 32:
        raise ValueError(
            f"table must be the uint32 row-major commit table (>= 32 words), got {table.shape} {table.dtype}"
        )


def chunk_real() -> bool:
    """G-A1 (default off, the kernels are compiled exactly as before): ``QWEN4_GDN_CHUNK_REAL=1`` makes the chunked round (``QWEN4_GDN_ROWS_CHUNKED_STUB``) REAL: the projection rows are the trunk's carrier rows ``j B + u``, the
    conv reads its history from (and writes the round's conv inputs to) the stacked ring ``ring_stack`` (``run(ring_stack=...)``), and the replay of the previous round's records is driven by the commit table
    (``run(table=GdnCommitWide.table)``: word ``lane`` = the rows the lane advanced, 0 = none).  Needs the chunk variant ``CHUNK_OPT_ENV`` & 3 == 3 and ``QWEN4_GDN_SILU_ROWS`` unset / 0.
    """
    return os.environ.get(CHUNK_REAL_ENV, "0") == "1"


def rec_stride() -> int:
    """``QWEN4_GDN_REC_STRIDE`` (default 0 = off: the pending records of item i are pages ``i R .. i R + R - 1``, R = ``QWEN4_GDN_ROWS_STUB``, the G-A0b / G-A0c layout, byte-identical kernels).  ``S`` (R <= S <= 8):
    pages ``i S + j``: a round of another width finds the previous round's records at the same pages (the wide model sets 8, see ``chunk_round``).
    """
    n = int(os.environ.get(REC_STRIDE_ENV, "0"))
    if n and not 2 <= n <= MAX_W:
        raise ValueError(f"{REC_STRIDE_ENV} is 0 (off) or the record page stride 2..{MAX_W}, got {n}")
    return n


@contextlib.contextmanager
def chunk_round(
    width: int, opt: int | None = None, solve: int = 1, real: bool | None = None, tile_lanes_: int | None = None
):
    """The environment of ONE ``width``-row chunked launch (``run`` reads it at call time, also inside a trace capture): R = ``width`` rows per lane, the Neumann (``solve`` 1) or SFPU (2) solve, the record page stride 8,
    ``opt`` = the ``CHUNK_OPT_ENV`` bitmask (None: the environment's value).  ``QWEN4_GDN_ROWS_FULL`` / ``_REPLAY`` are implied by the chunked flag and dropped for the call; everything is restored on exit.
    """
    if not 2 <= int(width) <= MAX_W:
        raise ValueError(f"chunk_round: a width of 2..{MAX_W} rows per lane, got {width}")
    if solve not in (1, 2):
        raise ValueError(f"chunk_round: solve is 1 (Neumann) or 2 (SFPU), got {solve}")
    want = {ROWS_STUB_ENV: str(int(width)), ROWS_CHUNKED_ENV: str(solve), REC_STRIDE_ENV: str(MAX_W)}
    if opt is not None:
        want[CHUNK_OPT_ENV] = str(int(opt))
    if real is None:
        real = KERNEL_REAL
    want[CHUNK_REAL_ENV] = "1" if real else "0"
    if tile_lanes_ is not None:  # K7 half-tile layout for this launch (0 = the 32-row layout)
        want[TILE_LANES_ENV] = str(int(tile_lanes_))
    drop = (ROWS_FULL_ENV, ROWS_REPLAY_ENV)
    saved = {k: os.environ.get(k) for k in (*want, *drop)}
    try:
        os.environ.update(want)
        for k in drop:
            os.environ.pop(k, None)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def chunk_l1_bytes(depth_in: int = 1, taps_packed: bool | None = None, real: bool | None = None) -> int:
    """Static CB bytes of one core of the chunked round (G-A0c): the 1-row kernel's CBs (``l1_bytes``) + the replay row tiles (2 x 4 fp32) + the record out CB (9 fp32) + the 22 chunk CBs.  Compare with
    ``gdn_step2.MODEL_L1_BUDGET`` (770,112 B = the L1 the 40-layer model leaves the static CBs): 786,432 B with the plain taps does NOT fit, 693,312 B with the packed taps (``QWEN4_GDN_TAPS_PACKED=1``) does.
    """
    packed = taps_packed_enabled() if taps_packed is None else taps_packed
    real = KERNEL_REAL if real is None else real
    tile = fp.TILE_BYTES[FP32]
    total = l1_bytes(depth_in, 0, packed) + 2 * 4 * tile + REC_TILES * tile + sum(p * tile for _, p in CHUNK_CBS)
    if (
        real
    ):  # G-A1: no conv-shift CB (3 tiles), + the decay scale tile, the scaled u rows (4) and the writer's 1 KiB table scratch
        total += (1 + 4 - 3) * tile + TAB_SCRATCH_BYTES
    return total


def rows_full() -> tuple[int, int]:
    """G-A0b (default (0, 0) = off, the kernels are compiled exactly as before).  ``QWEN4_GDN_ROWS_FULL`` bits (all need ``QWEN4_GDN_ROWS_STUB=R`` >= 2, R rows per lane at projection tile row
    lane * R + j): 1 = per-row work (the reader builds R decay / beta / mask tiles per item from the all-row gate tiles, the writer merges the R o rows and writes the B * R gated rows),
    2 = + the V2 pending record of every row (k_j, u_j, g_j: ``REC_PAGE_BYTES`` to the ``rec`` tensor), 4 = + the V1 snapshot: the state after every row but the last goes to its own
    state-shaped tensor (``snaps``).  ``QWEN4_GDN_ROWS_REPLAY=P`` (0..7, needs bit 1 and the ``rec`` tensor): P V2 replay passes (k^T + the state update pass from a record) before the rows.
    Still timing: every row and every replay pass starts from the same S_0 (not chained)."""
    full, replay = int(os.environ.get(ROWS_FULL_ENV, "0")), int(os.environ.get(ROWS_REPLAY_ENV, "0"))
    if rows_chunked():
        if (full, replay) not in ((0, 0), (3, 1)):
            raise ValueError(
                f"{ROWS_CHUNKED_ENV} implies {ROWS_FULL_ENV}=3 and {ROWS_REPLAY_ENV}=1, got {full}, {replay}"
            )
        return 3, 1
    if not 0 <= full <= 7 or (full & (FULL_REC | FULL_SNAP) and not full & FULL_PER_ROW):
        raise ValueError(
            f"{ROWS_FULL_ENV} is a bitmask 0..7 (1 per-row, 2 records, 4 snapshots; 2 and 4 need 1), got {full}"
        )
    if not 0 <= replay <= 7 or (replay and not full & FULL_PER_ROW):
        raise ValueError(f"{ROWS_REPLAY_ENV} is 0..7 and needs {ROWS_FULL_ENV} bit 1, got {replay}")
    return full, replay


def check_rows_full(
    stub: int,
    full: int,
    replay: int,
    lanes: int,
    projection_rows: int,
    max_items: int,
    rec,
    snaps,
    recurrent,
    stride: int = 0,
    max_rows: int = fp.TILE,
) -> None:
    """The G-A0b host contract: R >= 2, B * R rows in one tile, one item per core, the replay reads records that an earlier round wrote (P < R), the tensors the bits need."""
    if not full:
        return
    if stub < 2:
        raise ValueError(f"{ROWS_FULL_ENV} needs {ROWS_STUB_ENV}=R >= 2")
    if projection_rows != lanes * stub or projection_rows > max_rows:
        raise ValueError(
            f"G-A0b: {lanes} lanes x {stub} rows = {lanes * stub} rows must equal the projection rows {projection_rows} and fit one tile ({fp.TILE})"
        )
    if replay >= stub:
        raise ValueError(
            f"{ROWS_REPLAY_ENV}={replay}: the replay reads the first P records of the previous round, P < R = {stub}"
        )
    if max_items > chunk_items_max():
        raise ValueError(f"G-A0b needs one item per core, got {max_items} ({CHUNK_ITEMS_ENV}=2 allows two: B = 16)")
    if full & FULL_REC or replay:
        if (
            rec is None
            or rec.dtype != FP32
            or tuple(rec.shape)[-1] != REC_PAGE_ELEMS
            or math.prod(tuple(rec.shape)[:-1]) < lanes * HEADS * (stride or stub)
        ):
            raise ValueError(
                f"G-A0b records: a [>= {lanes * HEADS * (stride or stub)}, 1, 1, {REC_PAGE_ELEMS}] fp32 ROW_MAJOR tensor (rec) is required"
            )
        if stride and stride < stub:
            raise ValueError(f"{REC_STRIDE_ENV}={stride} < R = {stub}: the records of one item would overlap")
    if full & FULL_SNAP:
        if snaps is None or len(snaps) != stub - 1:
            raise ValueError(f"G-A0b snapshots: {stub - 1} state-shaped tensors (snaps) are required")
        for snap in snaps:
            check_state_out(recurrent, snap)


EARLY_SIG_ENV = "QWEN4_GDN_EARLY_SIG"
CB_SIGE = 34  # L-C: the early sigmoid(z) tiles (fp32, read exact: unpack-to-dest like CB 22)


def early_sig_tiles() -> int:
    """L-C: ``QWEN4_GDN_EARLY_SIG=N`` (0..4, default 0 = off) computes sigmoid(z) of the first N z tiles at kernel start, while the conv inputs are in flight, into a dedicated
    fp32 CB (N x 4 KiB of L1); the gated norm's tail then has fewer serial stages.  Bit-identical to off (same ops per tile).  Needs the conv-ahead transaction ids (the p3 preset).
    """
    n = int(os.environ.get(EARLY_SIG_ENV, "0"))
    if not 0 <= n <= HEAD_DIM // fp.TILE:
        raise ValueError(f"{EARLY_SIG_ENV} counts z tiles, 0..{HEAD_DIM // fp.TILE}, got {n}")
    if n and not int(os.environ.get("QWEN4_GDN_CONV_AHEAD", "0")):
        raise ValueError(f"{EARLY_SIG_ENV} needs QWEN4_GDN_CONV_AHEAD (the z reads take the next transaction id)")
    return n


TAPS_PACKED_ENV = "QWEN4_GDN_TAPS_PACKED"
CB_TAPS = 2
CONV_TILES = 12  # q, k, v x 4 tiles of one value head's item
TAP_PIECE_BYTES, TAP_FACE_OFFSET = (
    96,
    512,
)  # cb_t page stride (a tile index is only an address stride) / row 0 of face 1 from row 0 of face 0
TAP_IMAGE_PAGES = 54
TAP_IMAGE_BYTES = TAP_IMAGE_PAGES * TAP_PIECE_BYTES  # 5,184 B = 81 x 64 B (DRAM page alignment)


def taps_packed_enabled() -> bool:
    """E1 (opt-in, default off): ``QWEN4_GDN_TAPS_PACKED=1`` reads the conv taps as one packed image per item (``pack_taps``) instead of 96 row reads; cb_t shrinks from 48 x 2 KiB to 54 x 96 B.
    Needs the p3 conv flags (TAPS_ROW=1 and CONV_AHEAD)."""
    if os.environ.get(TAPS_PACKED_ENV, "0") != "1":
        return False
    if os.environ.get("QWEN4_GDN_TAPS_ROW", "0") != "1" or not int(os.environ.get("QWEN4_GDN_CONV_AHEAD", "0")):
        raise ValueError(f"{TAPS_PACKED_ENV} needs QWEN4_GDN_TAPS_ROW=1 and QWEN4_GDN_CONV_AHEAD (the p3 preset)")
    return True


def tap_pages_of(head: int) -> list[int]:
    """The 12 conv tile pages (tile index along the 2048 conv channels) of the item of value head ``head``, in the kernel's order: q tiles, k tiles, v tiles."""
    per = HEAD_DIM // fp.TILE
    qk, k0 = head // (HEADS // QK_HEADS), QK_HEADS * per
    return (
        [qk * per + c for c in range(per)]
        + [k0 + qk * per + c for c in range(per)]
        + [2 * k0 + head * per + c for c in range(per)]
    )


def tap_image(taps: torch.Tensor) -> torch.Tensor:
    """``taps`` [4, QKV_WIDTH] bf16 -> [HEADS, TAP_IMAGE_BYTES // 2] bf16, one row (= one DRAM page) per value head: piece p = 4 t + i (conv tile t of the head, tap i) holds the 32 channels of
    tile page ``tap_pages_of(head)[t]`` with columns 0-15 at byte ``96 p`` and columns 16-31 at ``96 p + 512`` (row 0 of faces 0 and 1 of a 32 x 32 tile), the layout the unpacker reads at tile index p of a
    CB whose page size is 96 B.  The 48 x 2 pieces are disjoint (96 B stride; 512 = 5 x 96 + 32, so the second half of p ends exactly where the first half of p + 5 starts) and end at byte 5,056 < 5,184.
    """
    img = torch.zeros(HEADS, TAP_IMAGE_BYTES // 2, dtype=torch.bfloat16)
    half = fp.TILE // 2
    for head in range(HEADS):
        for t, page in enumerate(tap_pages_of(head)):
            for i in range(4):
                p, row = 4 * t + i, taps[i, fp.TILE * page : fp.TILE * (page + 1)]
                lo, hi = p * TAP_PIECE_BYTES // 2, (p * TAP_PIECE_BYTES + TAP_FACE_OFFSET) // 2
                img[head, lo : lo + half] = row[:half]
                img[head, hi : hi + half] = row[half:]
    return img


def pack_taps(taps):
    """Once at load: the gdn_step-only packed tap tensor from the four original tap tensors (kept for everything else, e.g. the prefill): per device ``[1, 1, HEADS, TAP_IMAGE_BYTES // 2]`` bf16
    ROW_MAJOR, DRAM interleaved, one page of ``TAP_IMAGE_BYTES`` per value head (+ 41,472 B per layer per chip in DRAM, bf16 like the originals).
    """
    mesh = taps[0].device()
    per_tap = [
        [ttnn.to_torch(local).bfloat16().reshape(-1)[:QKV_WIDTH] for local in ttnn.get_device_tensors(t)] for t in taps
    ]
    devices = len(per_tap[0])
    host = torch.stack([tap_image(torch.stack([per_tap[i][d] for i in range(4)])) for d in range(devices)]).reshape(
        devices, 1, HEADS, TAP_IMAGE_BYTES // 2
    )
    return ttnn.from_torch(
        host,
        dtype=BF16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 0)),
    )


_PACKED_TAPS = (
    {}
)  # (the four tap buffer addresses, mesh id) -> the packed tensor: built at the first call (warm-up, before any trace capture) when the caller did not pass one


def packed_taps_for(taps):
    key = (tuple(t.buffer_address() for t in taps), id(taps[0].device()))
    if key not in _PACKED_TAPS:
        _PACKED_TAPS[key] = pack_taps(taps)
    return _PACKED_TAPS[key]


def l1_bytes(depth_in: int, early_sig: int = 0, taps_packed: bool = False) -> int:
    """Static CB bytes of one core (any item count): the CB region ends at ``CB_REGION_START + l1_bytes`` (base a320f0de5e3, p3, DEPTH_OUT 2: 753,664 B, ends at 866,240).  ``taps_packed`` (E1): cb_t is 5,184 B, not 98,304 B."""
    tile = {BF16: 2048, FP32: 4096}
    taps_saved = (tile[BF16] * 4 * CONV_TILES - TAP_IMAGE_BYTES) if taps_packed else 0
    return (
        sum(tile[d] * p for _, d, p in CBS)
        + sum(t * tile[FP32] for _, t in state_allocs(depth_in))
        + early_sig * tile[FP32]
        - taps_saved
    )


CB_REGION_START = (
    112576  # where the static CB region begins in the 40-layer model (= gdn_step2.MODEL_L1_BUDGET's constant)
)


def constant_tiles(mesh, dt_bias, neg_exp_A):
    """Per device ``[1, 2 * HEADS, 32, 32]`` fp32: tiles 0..HEADS-1 = dt_bias[h], HEADS..2*HEADS-1 = neg_exp_A[h], each
    filling a tile.

    Full tiles keep the fp32 constants exact on the SFPU path (a broadcast through the source registers would
    truncate them to 19 bits)."""

    def per_device(tensor):
        return [ttnn.to_torch(local).float().reshape(-1)[:HEADS] for local in ttnn.get_device_tensors(tensor)]

    host = torch.stack(
        [
            torch.cat(
                [
                    dt.view(HEADS, 1, 1).expand(HEADS, fp.TILE, fp.TILE),
                    na.view(HEADS, 1, 1).expand(HEADS, fp.TILE, fp.TILE),
                ]
            )
            for dt, na in zip(per_device(dt_bias), per_device(neg_exp_A))
        ]
    ).contiguous()
    return ttnn.from_torch(
        host,
        dtype=FP32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG
        if os.environ.get("QWEN4_GDN_CONST_MEM") == "l1"
        else ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 0)),
    )


def state_memory_config(rows, mesh):
    """The recurrent state as a head-major [HEADS, rows, 128, 128] fp32 tensor height-sharded over the DRAM banks, one head
    per bank (needs HEADS == the number of banks): each item's 16 tiles (64 KB) are contiguous in one bank, which the
    writer kernel moves in a few large transactions."""

    banks = mesh.dram_grid_size().x
    if banks != HEADS:
        raise ValueError(f"the head-sharded state layout needs {HEADS} DRAM banks, this device has {banks}")
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    spec = ttnn.ShardSpec(grid, [rows * HEAD_DIM, HEAD_DIM], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, spec)


def head_major_work(rows, mesh):
    """One head per core: each head's ``rows`` lanes in ``min(rows, cores // HEADS)`` contiguous groups (13 groups of 2-3
    lanes at 32 lanes on the 110-core grid), cores in linear grid order."""

    grid = mesh.compute_with_storage_grid_size()
    groups = min(rows, grid.x * grid.y // HEADS)
    base, extra = divmod(rows, groups)
    work = []
    rotate = int(os.environ.get("QWEN4_GDN_HEAD_ROTATE", "0"))  # experiment: which core block serves which head
    for position in range(HEADS):
        start = ((position + rotate) % HEADS) * rows  # item index of the head's first lane (head-major order)
        for g in range(groups):
            count = base + (1 if g < extra else 0)
            core = len(work)
            work.append(fp.CoreWork(ttnn.CoreCoord(core // grid.y, core % grid.y), start, count))
            start += count
    return work


def spread_work(rows, mesh, stride=1):
    """``head_major_work`` with the cores of a head spread over the grid: core c (linear grid order) serves head
    (c // stride) % HEADS, the head's groups in the order its cores appear."""

    grid = mesh.compute_with_storage_grid_size()
    groups = min(rows, grid.x * grid.y // HEADS)
    base, extra = divmod(rows, groups)
    seen = [0] * HEADS
    work, start = [], [h * rows for h in range(HEADS)]
    for c in range(groups * HEADS):
        head = (c // stride) % HEADS
        count = base + (1 if seen[head] < extra else 0)
        seen[head] += 1
        work.append(fp.CoreWork(ttnn.CoreCoord(c // grid.y, c % grid.y), start[head], count))
        start[head] += count
    assert seen == [groups] * HEADS, f"spread placement stride {stride} does not give {groups} cores per head: {seen}"
    return work


def bank_placed_work(rows, mesh):
    """``head_major_work`` with the cores of head h chosen near DRAM bank h (the head-sharded state layout keeps head h in
    bank h): the cores closest to the bank's optimal worker core (ttnn's NOC_0 DRAM-bank worker assignment) get the head's
    lanes, the closest ones the larger groups.  Greedy over (core, head) pairs by distance, ``groups`` cores per head.
    """

    grid = mesh.compute_with_storage_grid_size()
    groups = min(rows, grid.x * grid.y // HEADS)
    anchors = mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    cores = [(x, y) for x in range(grid.x) for y in range(grid.y)]
    pairs = sorted(
        (abs(x - anchors[h].x) * 2 + abs(y - anchors[h].y), x, y, h) for (x, y) in cores for h in range(HEADS)
    )
    taken, per_head = set(), {h: [] for h in range(HEADS)}
    for dist, x, y, h in pairs:
        if (x, y) not in taken and len(per_head[h]) < groups:
            taken.add((x, y))
            per_head[h].append((dist, x, y))
    base, extra = divmod(rows, groups)
    work = []
    for head in range(HEADS):
        start = head * rows
        for g, (_, x, y) in enumerate(sorted(per_head[head])):
            count = base + (1 if g < extra else 0)  # the closest cores take the larger groups
            work.append(fp.CoreWork(ttnn.CoreCoord(x, y), start, count))
            start += count
    return work


SNAPOUT_ENV = "QWEN4_GDN_SNAPOUT"
ROWBASE_ENV = "QWEN4_GDN_ROWBASE"


def rowbase_enabled() -> bool:
    """b2-gdn L-B (default OFF): the V2 / V1 two-row mixers run call 2 on the SAME projection with ``in_row_base = B`` (the kernel reads the d rows as lanes 0..B-1) and
    write its gated rows into rows B..2B-1 of the same out tensor (``out_row_base = B``): no ``shift.up`` / ``shift.down`` / ``add`` programs.
    """
    return os.environ.get(ROWBASE_ENV, "0") == "1"


def check_row_bases(rows, in_row_base, out_row_base) -> None:
    for name, base in (("in_row_base", in_row_base), ("out_row_base", out_row_base)):
        if not isinstance(base, int) or base < 0 or rows + base > fp.TILE:
            raise ValueError(
                f"gdn_step {name} must be an int with rows + base <= {fp.TILE} (one tile of lane rows), got {base} at rows {rows}"
            )
    if in_row_base and in_row_base < rows:
        raise ValueError(
            f"gdn_step in_row_base {in_row_base} < rows {rows}: the in-place row shift needs sources (rows >= base) disjoint from the lanes"
        )


def snapout_enabled() -> bool:
    """b2-gdn L-A (default OFF): the V2 / V1 two-row mixers let call 1 write S1 straight into the snapshot tensor and call 2 read it from there and write S2 into the
    state (``recurrent_out``), instead of an in-place call, a state -> snap ``ttnn.copy`` and a second in-place call."""
    return os.environ.get(SNAPOUT_ENV, "0") == "1"


def check_state_out(recurrent, recurrent_out) -> None:
    """``recurrent_out`` must be a different buffer with the SAME layout as ``recurrent`` (one accessor description, two bases): the kernels build the write accessor
    from the read accessor's compile-time args."""
    if recurrent_out.buffer_address() == recurrent.buffer_address():
        raise ValueError(
            "gdn_step recurrent_out must be a different buffer than recurrent (omit it for the in-place update)"
        )
    same = (
        tuple(recurrent_out.shape) == tuple(recurrent.shape)
        and recurrent_out.dtype == recurrent.dtype
        and recurrent_out.layout == recurrent.layout
        and recurrent_out.memory_config() == recurrent.memory_config()
    )
    if not same or fp.accessor_args(recurrent_out) != fp.accessor_args(recurrent):
        raise ValueError(
            "gdn_step recurrent_out must have the shape, dtype, layout and memory config of recurrent: "
            f"{tuple(recurrent_out.shape)} {recurrent_out.memory_config()} vs {tuple(recurrent.shape)} {recurrent.memory_config()}"
        )


def run(
    projected,
    older,
    newest,
    taps,
    constants,
    norm,
    recurrent,
    out,
    rows=None,
    recurrent_out=None,
    in_row_base=None,
    out_row_base=None,
    packed_taps=None,
    rec=None,
    snaps=None,
    ring_stack=None,
    table=None,
):
    """The program on explicit tensors (local shapes, one tile row): ``projected`` [1,1,rows,3136] bf16
    (q 512 | k 512 | v 1024 | z 1024 | a tile | b tile); ``older`` the three older ring slots and ``newest`` the slot
    this token lands in, [1,1,rows,2048] bf16; ``taps`` 4 x [1,1,1,2048] bf16; ``constants`` from ``constant_tiles``;
    ``norm`` [1,1,1,128] bf16; ``recurrent`` [rows,8,128,128] fp32 (updated in place); ``out`` [1,1,rows,1024] bf16
    (any memory layout the TensorAccessor addresses).  ``rows`` (live lanes, default = the logical rows of ``projected``): pass it with a
    full 32-row ``projected`` that cannot be viewed as ``[1,1,rows,W]`` (a sharded projection, QWEN4_GDN_DIRECT).  ``recurrent_out`` (L-A): another state tensor
    of the same layout that receives the NEW state; ``recurrent`` is then only read (not updated in place).  ``in_row_base`` / ``out_row_base`` (L-B; give either or both):
    lane L reads projection tile row L + in_row_base and writes its gated row to out tile row L + out_row_base (default 0); ``out`` keeps every other row.
    ``packed_taps`` (E1, only with ``QWEN4_GDN_TAPS_PACKED=1``): ``pack_taps(taps)`` made once at load; default = built at the first call and cached (do not let that call be inside a trace capture).
    ``rec`` / ``snaps`` (G-A0b, ``QWEN4_GDN_ROWS_FULL`` / ``QWEN4_GDN_ROWS_REPLAY`` only): the V2 record buffer and the V1 snapshot tensors (see ``rows_full``); then ``projected`` / ``out`` / the ring
    tensors have B * R rows (R = ``QWEN4_GDN_ROWS_STUB``, tile row lane * R + j) and the state has B lanes.
    ``ring_stack`` / ``table`` (G-A1, ``QWEN4_GDN_CHUNK_REAL=1`` only, see ``chunk_real``): the stacked ring ``[1, 1, 32 (W + 3), 2048]`` bf16 tile (roles A, B, C = history, read; W_1 .. W_W written) which replaces ``older`` /
    ``newest`` (pass ``older=None, newest=None``), and the commit table of ``GdnCommitWide`` (uint32, DRAM, word ``lane`` = the rows the lane advanced in the previous round); the projection rows are then the carrier rows j B + u.
    """

    tl = tile_lanes()
    stub = rows_stub()
    if rows is None:
        # K7 half-tile layout: the projection is one 32-row tile per half; "rows" below stays the carrier-equivalent B * W the rest of the contract is written in
        rows = half_lanes(projected.shape[-2], tl) * stub if tl else fp.rows_of(projected)
    if tl and not chunk_real():
        raise ValueError(f"{TILE_LANES_ENV}={tl} needs {CHUNK_REAL_ENV}=1")
    full, replay = rows_full()
    projection_rows, width = rows, (stub if full else 1)
    use_rec = bool(full & FULL_REC or replay)
    real = chunk_real()
    if real:  # G-A1: the stacked ring replaces the one-row ring slots
        check_chunk_real(stub, rows // stub if stub else rows, ring_stack, table, rec)
        older, newest = [ring_stack] * 3, ring_stack
    elif ring_stack is not None or table is not None:
        raise ValueError(f"ring_stack / table need {CHUNK_REAL_ENV}=1")
    if full:  # G-A0b: R rows per lane share one lane's state
        if rows % stub:
            raise ValueError(f"G-A0b: {rows} projection rows are not a multiple of R = {stub}")
        rows //= stub
        if in_row_base or out_row_base:
            raise ValueError("G-A0b does not combine with the row bases (L-B)")
    if fp.tile_width_of(projected) != PROJECTION_WIDTH:
        raise ValueError(f"gdn_step projection width must be {PROJECTION_WIDTH}, got {projected.shape[-1]}")
    head_major = tuple(recurrent.shape) == (HEADS, rows, HEAD_DIM, HEAD_DIM)
    if (tuple(recurrent.shape) != (rows, HEADS, HEAD_DIM, HEAD_DIM) and not head_major) or recurrent.dtype != FP32:
        raise ValueError(
            f"gdn_step state must be [{rows}, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] (or head-major [{HEADS}, {rows}, ...]) fp32, "
            f"got {recurrent.shape} {recurrent.dtype}"
        )
    if len(older) != 3 or len(taps) != 4:
        raise ValueError("gdn_step takes three older ring slots and four taps")
    if recurrent_out is not None:
        check_state_out(recurrent, recurrent_out)
    row_bases = in_row_base is not None or out_row_base is not None
    if row_bases:
        in_row_base, out_row_base = in_row_base or 0, out_row_base or 0
        check_row_bases(rows, in_row_base, out_row_base)
    mesh = projected.device()
    # head-major items, one head per core: the conv / l2 norm / k^T of a head are built once per core and shared by its lanes
    items = [(lane, head) for head in range(HEADS) for lane in range(rows)]
    placement = os.environ.get("QWEN4_GDN_PLACEMENT", "")
    work = (
        bank_placed_work(rows, mesh)
        if placement == "bank"
        else spread_work(rows, mesh, int(placement[6:] or 1))
        if placement.startswith("spread")
        else head_major_work(rows, mesh)
    )
    cores = fp.core_set(work)
    depth_in = state_depth(max(w.count for w in work))

    def pairs(w):
        return [value for item in items[w.start : w.start + w.count] for value in item]

    taps_packed = taps_packed_enabled()
    if (
        taps_packed
    ):  # the packed image takes the place of tap 0 (the reader reads the head's image from its page `head`); taps 1..3 stay in the argument chain, unread
        packed_taps = packed_taps_for(taps) if packed_taps is None else packed_taps
        if tuple(packed_taps.shape) != (1, 1, HEADS, TAP_IMAGE_BYTES // 2) or packed_taps.dtype != BF16:
            raise ValueError(
                f"packed taps must be [1, 1, {HEADS}, {TAP_IMAGE_BYTES // 2}] bf16, got {packed_taps.shape} {packed_taps.dtype}"
            )
        taps = [packed_taps, *taps[1:]]
    elif packed_taps is not None:
        raise ValueError(f"packed_taps given but {TAPS_PACKED_ENV} is not 1")
    reader_cta = [rows]
    for tensor in (projected, *older, *taps, constants, norm, recurrent, newest):
        reader_cta.extend(fp.accessor_args(tensor))
    if use_rec:
        reader_cta.extend(fp.accessor_args(rec))
    reader_addrs = [
        projected.buffer_address(),
        *(t.buffer_address() for t in older),
        *(t.buffer_address() for t in taps),
        constants.buffer_address(),
        norm.buffer_address(),
        recurrent.buffer_address(),
        newest.buffer_address(),
    ]
    writer_cta = [rows, *fp.accessor_args(recurrent), *fp.accessor_args(out)]
    if use_rec:
        writer_cta.extend(fp.accessor_args(rec))
    if real:
        writer_cta.extend(fp.accessor_args(table))
    writer_addrs = [recurrent.buffer_address(), out.buffer_address()]
    out_defines, reader_state_out, writer_state_out = [], [], []
    if (
        recurrent_out is not None
    ):  # L-A: reader arg after write_flags, writer arg after the out address (kernels: GDN_STATE_OUT)
        out_defines = [("GDN_STATE_OUT", "1")]
        reader_state_out = writer_state_out = [recurrent_out.buffer_address()]
    reader_row_base, writer_row_base = [], []
    if (
        row_bases
    ):  # L-B: reader arg after the state_out one, writer arg after the state_out one (kernels: GDN_ROW_BASES)
        out_defines.append(("GDN_ROW_BASES", "1"))
        reader_row_base, writer_row_base = [in_row_base], [out_row_base]
    reader_rec = (
        [rec.buffer_address()] if use_rec else []
    )  # G-A0b: after the row base, in the reader and the writer; then the V1 snapshot addresses (both: the reader writes the OUT_SPLIT tail)
    snap_addrs = [s.buffer_address() for s in snaps] if full & FULL_SNAP else []
    writer_rec = reader_rec + ([table.buffer_address()] if real else []) + snap_addrs
    reader_rec = reader_rec + snap_addrs
    # head counts for the reader/writer (value heads, q/k heads); the compute body is per item and needs neither
    defines = [("INP_FLOAT32", "1")]
    head_defines = [("GDN_VALUE_HEADS", str(HEADS)), ("GDN_QK_HEADS", str(QK_HEADS))]
    if recurrent.memory_config().is_sharded():
        # DRAM height-sharded by head (see state_memory_config): each item's 16 tiles are contiguous in one bank
        head_defines.append(("GDN_STATE_CHUNK", os.environ.get("QWEN4_GDN_STATE_CHUNK", "16384")))
    if head_major:
        assert STATE_IN_WRITER, "the head-major state layout needs QWEN4_GDN_STATE_IN_WRITER=1"
        head_defines.append(("GDN_STATE_HEAD_MAJOR", "1"))
    if STATE_IN_WRITER:
        # the writer blocks on the CB space while it prefetches: every item must fit, or it would wait on a state write
        assert (
            max(w.count for w in work) <= depth_in
        ), f"QWEN4_GDN_STATE_IN_WRITER needs DEPTH_IN >= {max(w.count for w in work)}"
        head_defines.append(("GDN_STATE_IN_WRITER", "1"))
    if int(
        os.environ.get("QWEN4_GDN_L2_EARLY", "0")
    ):  # q/k l2 norms before the v conv (reader pushes the scalers early)
        head_defines.append(("GDN_L2_EARLY", "1"))
    if int(os.environ.get("QWEN4_GDN_CONV_AHEAD", "0")):  # reader: N conv input groups in flight (transaction ids)
        head_defines.append(("GDN_CONV_AHEAD", os.environ["QWEN4_GDN_CONV_AHEAD"]))
    if SPLIT_TILES:  # the last SPLIT_TILES tiles of every item's state are read by the reader RISC (NoC 1)
        assert (
            recurrent.memory_config().is_sharded()
        ), "QWEN4_GDN_STATE_SPLIT_TILES needs the chunked (sharded) state layout"
        assert STATE_IN_WRITER and 0 < SPLIT_TILES < STATE_TILES
        head_defines.append(("GDN_STATE_SPLIT_TILES", str(SPLIT_TILES)))
    if OUT_SPLIT:  # the last OUT_SPLIT tiles of every item's new state are written by the reader RISC (NoC 1)
        assert recurrent.memory_config().is_sharded() and 0 < OUT_SPLIT < STATE_TILES
        assert (OUT_SPLIT * fp.TILE_BYTES[FP32]) % int(os.environ.get("QWEN4_GDN_STATE_CHUNK", "16384")) == 0
        head_defines.append(("GDN_OUT_SPLIT_TILES", str(OUT_SPLIT)))
    if int(os.environ.get("QWEN4_GDN_CONV_BATCH", "0")):  # compute: the conv + SiLU in batches of 4 tiles
        defines.append(("GDN_CONV_BATCH", "1"))
        if int(os.environ.get("QWEN4_GDN_CONV_ABL", "0")):  # perf ablation only
            defines.append(("GDN_CONV_ABL", os.environ["QWEN4_GDN_CONV_ABL"]))
    if int(os.environ.get("QWEN4_GDN_CONV_ONE_ROUND", "0")):  # reader: one barrier for all 12 conv input groups
        head_defines.append(("GDN_CONV_ONE_ROUND", "1"))
    if int(os.environ.get("QWEN4_GDN_STATE_WRITE_IN_READER", "0")):  # NCRISC (NoC 1) writes the state back
        head_defines.append(("GDN_STATE_WRITE_IN_READER", "1"))
    if int(os.environ.get("QWEN4_GDN_TAPS_ROW", "0")):  # reader: row 0 of each tap tile only (2 = NaN-fill check)
        head_defines.append(("GDN_TAPS_ROW", os.environ["QWEN4_GDN_TAPS_ROW"]))
    if (
        int(os.environ.get("QWEN4_GDN_SILU_ROWS", "0")) and not real
    ):  # compute: SiLU only on the core's lane rows (G-A1: the lane's rows j B + u are spread over the tile, the whole tile is activated)
        defines.append(("GDN_SILU_ROWS", os.environ["QWEN4_GDN_SILU_ROWS"]))
    if int(
        os.environ.get("QWEN4_GDN_OUTLINE", "0")
    ):  # compute: the TRISC binary shrink, 1 = loop / init helpers, 2 = + CB ops (noinline, bit-identical)
        defines.append(("GDN_OUTLINE", os.environ["QWEN4_GDN_OUTLINE"]))
    if taps_packed:  # reader + compute: cb_t is the 54 x 96 B tap image (E1)
        head_defines.append(("GDN_TAPS_PACKED", "1"))
    if os.environ.get("QWEN4_GDN_TRACE"):  # wall-clock stamps + DPRINT, see kernels/trace.h
        head_defines.append(("GDN_TRACE", "1"))
    if int(os.environ.get("QWEN4_GDN_ABLATE", "0")):  # perf ablation bitmask, see kernels/reader.cpp
        head_defines.append(("GDN_ABLATE", os.environ["QWEN4_GDN_ABLATE"]))
    check_rows_stub(stub, max(w.count for w in work), snap_only=bool(full & FULL_SNAP) and not replay)
    check_rows_full(
        stub,
        full,
        replay,
        rows,
        projection_rows,
        max(w.count for w in work),
        rec,
        snaps,
        recurrent,
        rec_stride(),
        max_rows=fp.TILE * (rows // tl if tl else 1),
    )
    if tl and max(w.count for w in work) != 1:
        raise ValueError(
            f"{TILE_LANES_ENV}={tl}: one item per core (a core reads one half's tile), got {max(w.count for w in work)}"
        )
    if stub > 1:  # G-A0 timing stub: the compute kernel only reads it (G-A0b: the reader and writer too)
        head_defines.append(("GDN_ROWS_STUB", str(stub)))
    if rows_chunked():
        head_defines.append(("GDN_ROWS_CHUNKED", str(rows_chunked())))
        for env, define in (("QWEN4_GDN_CHUNK_ABL", "GDN_CHUNK_ABL"), (CHUNK_OPT_ENV, "GDN_CHUNK_OPT")):
            if int(
                os.environ.get(env, "0")
            ):  # ABL: perf ablation only (garbage results); OPT: real variants, see compute.cpp
                head_defines.append((define, os.environ[env]))
    if real:
        head_defines.append(("GDN_CHUNK_REAL", "1"))
        if tl:
            head_defines.append(("GDN_TILE_LANES", str(tl)))
    if full:
        head_defines.append(("GDN_ROWS_FULL", str(full)))
    if replay:
        head_defines.append(("GDN_ROWS_REPLAY", str(replay)))
    if use_rec:
        head_defines.append(("GDN_ROWS_REC", "1"))
        if rec_stride():
            head_defines.append(("GDN_REC_STRIDE", str(rec_stride())))
    if full & FULL_SNAP:
        head_defines.append(("GDN_ROWS_SNAP", "1"))
    cbs = [
        fp.cb_descriptor(index, dtype, TAP_PIECE_BYTES, TAP_IMAGE_PAGES, cores)
        if taps_packed and index == CB_TAPS
        else fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores)
        for index, dtype, pages in CBS
    ]
    if replay:  # G-A0b V2 read side: the record's k / u row tiles
        cbs += [
            fp.cb_descriptor(CB_RK, FP32, fp.TILE_BYTES[FP32], 4, cores),
            fp.cb_descriptor(CB_RU, FP32, fp.TILE_BYTES[FP32], 4, cores),
        ]
    if full & FULL_REC:  # G-A0b V2 record out: k rows, u rows, g tile
        cbs.append(fp.cb_descriptor(CB_REC, FP32, fp.TILE_BYTES[FP32], REC_TILES, cores))
    if rows_chunked():  # G-A0c: the chunked round's tiles
        cbs += [
            fp.cb_descriptor(index, FP32, fp.TILE_BYTES[FP32], pages, cores)
            for index, pages in CHUNK_CBS
            if not (real and index == CB_SH)  # G-A1: no conv shift matmuls
        ]
    if real:  # G-A1: the replay's decay scale tile, its scaled u rows, the writer's table / g scratch
        cbs += [
            fp.cb_descriptor(CB_GAM, FP32, fp.TILE_BYTES[FP32], 1, cores),
            fp.cb_descriptor(CB_RU2, FP32, fp.TILE_BYTES[FP32], 4, cores),
            fp.cb_descriptor(CB_TAB, ttnn.uint32, TAB_SCRATCH_BYTES, 1, cores),
        ]
    early_sig = early_sig_tiles()
    if early_sig:  # L-C: kernels read GDN_EARLY_SIG (reader: z first; compute: sigmoid at start into CB_SIGE)
        head_defines.append(("GDN_EARLY_SIG", str(early_sig)))
        cbs.append(fp.cb_descriptor(CB_SIGE, FP32, fp.TILE_BYTES[FP32], early_sig, cores))
    # the state read by the reader: copy_tile consumes it exact (CB_STATE), the k read-out matmul sees the same tiles (CB_SMM); the new state is read back by the compute
    # (CB_SNEW) and drained by the writer (CB_OUTS): one allocation each, and the same for the tiles of the NoC-1 splits
    for ids, tiles in state_allocs(depth_in):
        cbs.append(
            ttnn.CBDescriptor(
                total_size=tiles * fp.TILE_BYTES[FP32],
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=FP32, page_size=fp.TILE_BYTES[FP32])
                    for i in ids
                ],
            )
        )

    head_cores = (
        {}
    )  # the cores that share the ring writes: one head (K7 half-tile layout: one head AND one half, a core writes its own half's rows)
    for w in work:
        head_cores.setdefault((items[w.start][1], items[w.start][0] // tl if tl else 0), []).append(w)

    def write_flags(w):
        lane, head = items[w.start]
        if (
            real
        ):  # G-A1: every core of the head writes its share of the round's W_j rows (bits 8 ..), tile kinds as below
            group = head_cores[(head, lane // tl if tl else 0)]
            rank, n = group.index(w), len(group)
            kinds = 1 | (2 if head % (HEADS // QK_HEADS) == 0 else 0)
            return kinds | sum(1 << (8 + m) for m in range(stub) if m % n == rank)
        return 0 if lane else 1 | (2 if head % (HEADS // QK_HEADS) == 0 else 0)

    reader_defines = [*head_defines, *out_defines]
    # F1: reader only (the writer and compute keep their defines and binaries); fill_words stores 16 words per pass, bit-identical
    if int(os.environ.get("QWEN4_GDN_FILL_UNROLL", "0")):
        reader_defines.append(("GDN_FILL_UNROLL", "1"))
    reader = fp.reader_kernel(
        READER,
        cores,
        reader_cta,
        [
            (
                w.core,
                [*reader_addrs, w.count, write_flags(w), *reader_state_out, *reader_row_base, *reader_rec, *pairs(w)],
            )
            for w in work
        ],
        defines=reader_defines,
    )
    writer = fp.writer_kernel(
        WRITER,
        cores,
        writer_cta,
        [(w.core, [*writer_addrs, *writer_state_out, *writer_row_base, *writer_rec, w.count, *pairs(w)]) for w in work],
        defines=[*defines, *head_defines, *out_defines],
    )
    compute = fp.compute_kernel(
        COMPUTE,
        cores,
        [],
        # (the SiLU rows of a core's lanes: G-A0b spreads each lane over its R tile rows)
        [
            (w.core, [w.count, items[w.start][0] * width, items[w.start + w.count - 1][0] * width + width - 1])
            for w in work
        ],
        defines=[*defines, *head_defines[2:]],
        fidelity=getattr(ttnn.MathFidelity, os.environ.get("QWEN4_GDN_FIDELITY", "HiFi4")),
        fp32_dest=True,
        unpack_to_dest_fp32=FP32_COPY_CBS + ((CB_SIGE,) if early_sig else ()) + ((CB_RU, CB_GAM) if real else ()),
        opt_level=os.environ.get("QWEN4_GDN_OPT") or None,  # bench knob (b2-gdn WP1): default = the JIT default (O3)
    )
    io = [
        projected,
        *(older[:1] if real else older),  # G-A1: the one stacked ring
        *taps,
        constants,
        norm,
        recurrent,
        *([] if real else [newest]),
        *([recurrent_out] if recurrent_out is not None else []),
        *([rec] if use_rec else []),
        *([table] if real else []),
        *(snaps if full & FULL_SNAP else []),
    ]
    fp.run_program([*io, out], fp.program_descriptor([reader, writer, compute], cbs))
    return out


def _constants(gdn):
    tiles = getattr(gdn, "_fused_gdn_step_constants", None)
    if tiles is None:
        tiles = constant_tiles(gdn.mesh_device, gdn.weights.dt_bias, gdn.weights.neg_exp_A)
        gdn._fused_gdn_step_constants = tiles
    return tiles


def gdn_step(gdn, projected, window, state):
    """The fused step at the chain site: ``projected`` from ``_project`` (one row) or ``_project_lanes_unsplit`` (B
    lane rows), ``window`` the conv ring (oldest first, the last slot receives this token), ``state`` the layer's GDN
    state at the same rows; returns the gated output in the out-projection's activation layout and updates
    ``state.recurrent`` and the newest slot in place."""

    rows = fp.rows_of(projected)
    out = fp.allocate(
        (1, 1, rows, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, gdn.mesh_device, gdn.out_proj_act_memory_config
    )
    run(
        projected, window[:3], window[3], gdn.weights.conv_taps, _constants(gdn), gdn.weights.norm, state.recurrent, out
    )
    ttnn.deallocate(projected)
    return out


def admits(gdn, projected, window, state) -> bool:
    """The fused step's input contract for one call, as ``run`` asserts it: ``projected`` one row tile of the
    projection width, four ring slots, and the fp32 recurrent state with one lane per row. Host fakes whose padded
    shape is their logical shape fail it and take the composed chain (``registry.resolve_admitted``)."""

    if not (fp.is_row_tile(projected) and fp.is_tile_width(projected, PROJECTION_WIDTH)):
        return False
    try:
        slots = len(window)
    except TypeError:
        return False
    recurrent = getattr(state, "recurrent", None)
    return (
        slots == 4
        and recurrent is not None
        and tuple(recurrent.shape)
        in ((projected.shape[-2], HEADS, HEAD_DIM, HEAD_DIM), (HEADS, projected.shape[-2], HEAD_DIM, HEAD_DIM))
        and recurrent.dtype == FP32
    )


def gdn_step_composed(gdn, projected, window, state):
    """The chain from the projection to the gated output (ttnn/gdn.py)."""

    z, a, b = gdn._split_projection(projected, window[3])
    conv = gdn._causal_conv_decode(window)
    q, k, v, beta, log_decay, producers = gdn._make_recurrent_inputs(conv, a, b)
    return gdn._gate(gdn._recurrent_decode(q, k, v, beta, log_decay, producers, state), z)


def reference_step(projected, older, taps, dt_bias, neg_exp_A, norm, state):
    """tt/gdn.py's arithmetic per lane on host tensors: ``projected`` [rows, 3136] bf16, ``older`` 3 x [rows, 2048]
    bf16 (oldest first), ``taps`` 4 x [2048] bf16, ``dt_bias`` / ``neg_exp_A`` [8] fp32, ``norm`` [128] bf16,
    ``state`` [rows, 8, 128, 128] fp32.  Returns (new_state fp32, gated [rows, 1024] bf16, conv [rows, 2048] bf16,
    o [rows, 8, 128] bf16, beta [rows, 8] bf16, decay [rows, 8] fp32)."""

    from models.demos.blackhole.qwen4_35b_a3b.reference import gated_delta_recurrent

    rows = projected.shape[0]
    window = [*older, projected[:, :QKV_WIDTH]]
    conv = sum(w.float() * t.float() for w, t in zip(window, taps)).to(torch.bfloat16)
    conv = F.silu(conv)
    q = conv[:, :QK_WIDTH].reshape(rows, 1, QK_HEADS, HEAD_DIM).repeat_interleave(HEADS // QK_HEADS, dim=2)
    k = (
        conv[:, QK_WIDTH : 2 * QK_WIDTH]
        .reshape(rows, 1, QK_HEADS, HEAD_DIM)
        .repeat_interleave(HEADS // QK_HEADS, dim=2)
    )
    v = conv[:, 2 * QK_WIDTH :].reshape(rows, 1, HEADS, HEAD_DIM)
    z = projected[:, QKV_WIDTH:A_COLUMN].reshape(rows, 1, HEADS, HEAD_DIM)
    a = projected[:, A_COLUMN : A_COLUMN + HEADS].reshape(rows, 1, HEADS)
    b = projected[:, B_COLUMN : B_COLUMN + HEADS].reshape(rows, 1, HEADS)
    beta = b.sigmoid()
    log_decay = neg_exp_A.float() * F.softplus(a.float() + dt_bias.float())
    output, new_state = gated_delta_recurrent(q, k, v, log_decay, beta, state, l2_normalize_qk=True)
    normalized = output.float() * torch.rsqrt(output.float().square().mean(dim=-1, keepdim=True) + EPS)
    normalized = norm * normalized.to(output.dtype)
    gated = (normalized * torch.sigmoid(z.float())).to(output.dtype)
    return (
        new_state,
        gated.reshape(rows, VALUE_WIDTH),
        conv,
        output.reshape(rows, HEADS, HEAD_DIM),
        beta[:, 0],
        log_decay[:, 0].exp(),
    )


register(
    FusedKernel(
        name=NAME,
        replaces="GDN decode programs 4-52: ring-slot slice, z/a/b slices, conv + SiLU, head split, gates, l2 norms, "
        "fp32 delta-rule update, read-out, gated RMSNorm, sigmoid gate (49 programs per layer); the same programs of "
        "the batched-lanes body on B rows (one item per (lane, value head))",
        tolerance=COMPONENT,
        fused=gdn_step,
        composed=gdn_step_composed,
        admits=admits,
        component_proof="the fused step's state and gated output against the CPU oracle on real inputs",
        # the audit capture holds no GDN recurrent state; checked by the real-input step probe against the oracle
        gate=None,
    )
)
