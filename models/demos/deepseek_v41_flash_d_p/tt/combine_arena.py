# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""DSV41_RFP2_ARENA_BYTES: pin the MoE combine's arena (CombineConfig.arena_bytes) instead of sizing it from the
largest free L1 block (LFB) at P's build. Pure Python (no ttnn): the C++ sizing rules the boot checks and the CPU tests
use.

What the value is: the combine's own bytes a bank (CombineConfig.arena_bytes, routed_experts_combine.cpp:122 / :127).
The L1 tensor the block allocates every call is that plus 320 64 B rows - the y writers' words (192 rows, 12,288 B,
combine_host.hpp kWriterWordsRows) and the kernels' args blocks (128 rows, 8,192 B, kArgsRows):
spec_bytes = arena_bytes + 20,480 (routed_experts_combine.cpp:202). So DSV41_RFP2_ARENA_BYTES=1277952 allocates
1,298,432 B a bank.

Unset (or 0): CombineConfig() as today - auto, combine_host.cpp exchange_arena_bytes:
  arena_bytes = (floor((LFB - reserve) / 64 / 32) * 32 - 320) * 64,  reserve = align64(static CBs) + 12,288 + 3,072.
"""

from __future__ import annotations

import math
import os

FLAG = "DSV41_RFP2_ARENA_BYTES"

ROW = 64  # B: the arena's rows (the spec is [rows, 32] bf16 TILE, height sharded)
WRITER_WORDS_ROWS = 192  # combine_host.hpp kWriterWordsRows
ARGS_ROWS = 128  # combine_host.hpp kArgsRows
TAIL_ROWS = WRITER_WORDS_ROWS + ARGS_ROWS  # the 320 rows past the combine's bytes
TAIL_BYTES = TAIL_ROWS * ROW  # 20,480
ALIGN = 32 * ROW  # 2048: the auto rule's 32-row floor; a pin must keep the spec's rows a whole tile height
KTILE = 2048  # bf16 tile bytes
KTAB_CB = 256 * 10 + 128  # kTabCbBytes
NUM_HEADERS, HEADER_STRIDE = 8, 128  # kNumHeaders, kHeaderStride
MISC_BYTES = 4 * 512  # combine_formats kMiscBytes
RELAY_DESC_BYTES = 32  # combine_formats kRelayDescBytes
TOP_DEPTH = 3  # combine_choice_key ranks landing depth first, up to 3 slots a source chip
LOCAL_MIN = 2  # the accumulators' local ring: the planner's floor (combine_program.cpp TT_FATAL)


def align64(v: int) -> int:
    return (int(v) + 63) // 64 * 64


def exchange_reserve(static_cb_bytes: int = 0) -> int:
    """combine_host.cpp exchange_arena_reserve: what stays below the arena (static CBs, writer words, 2048 + 1024)."""
    return align64(static_cb_bytes) + WRITER_WORDS_ROWS * ROW + 2048 + 1024


def auto_arena_bytes(lfb: int, static_cb_bytes: int = 0) -> int:
    """The combine's arena_bytes the C++ plans from the largest free L1 block (exchange_arena_bytes)."""
    rows = (int(lfb) - exchange_reserve(static_cb_bytes)) // ROW // 32 * 32 - TAIL_ROWS
    if rows <= 0:
        raise ValueError(
            f"no L1 left for the combine's arena (LFB {lfb} B, reserve {exchange_reserve(static_cb_bytes)} B)"
        )
    return rows * ROW


def spec_bytes(arena_bytes: int) -> int:
    """The L1 bytes a bank the block allocates for a combine arena of arena_bytes (routed_experts_combine.cpp:202)."""
    return (int(arena_bytes) // ROW + TAIL_ROWS) * ROW


def row_slot(W: int) -> tuple:
    """(row_bytes, row_tiles, slot_bytes) of a W-wide bf16 row (combine_host.cpp row_slot): a landing slot holds the row
    and its 32 B trailer, 64 B aligned."""
    row_bytes = 2 * int(W)
    return row_bytes, (row_bytes + KTILE - 1) // KTILE, align64(align64(row_bytes) + 32)


def state_bytes(N: int, A: int, relay1d: bool = True) -> int:
    """combine_host.cpp state_layout(N, A, 0, relay1d).rings_offset: the state block below the landing pool."""
    ap = (A + 3) // 4 * 4
    region = align64(4 * N * ap)
    row_headers = 6 * region + 512 + MISC_BYTES
    return align64(
        row_headers + N * NUM_HEADERS * HEADER_STRIDE + NUM_HEADERS * (4 * ap + (RELAY_DESC_BYTES if relay1d else 0))
    )


def acc_cb_bytes(S: int, A: int, row_tiles: int, rows: int = 2, tab: int = KTAB_CB) -> int:
    """combine_host.cpp acc_cb_bytes: an accumulator's CBs; its fp32 sums hold ceil(S / A) home rows."""
    mtpa = (S + A - 1) // A
    return (
        align64(tab)
        + align64(rows * row_tiles * KTILE)
        + align64(rows * 32)
        + align64(mtpa * row_tiles * 4096)
        + align64(2 * row_tiles * KTILE)
        + align64(rows * KTILE)
    )


def plan(N: int, S: int, W: int, A: int, arena: int, depth: int = 8, relay1d: bool = True) -> dict:
    """The combine's accumulator-core plan at an arena (ports apart, rings in the accumulators' L1 - the mode P plans:
    "A 24 D 3", accumulators_on_ports false): combine_auto's pick over the local-ring reserve {8, 2} and the injection
    ring {64, 32, 16, 8} (combine_l1_layout, ranked as combine_choice_key), then the program's landing pool and local
    ring (combine_program.cpp, with the relay1d state block). None: no plan fits. S: home tokens a chip (chunk / N)."""
    _, row_tiles, slot = row_slot(W)
    cb = acc_cb_bytes(S, A, row_tiles)
    best = None
    for reserve in (8, 2):
        for inj in (64, 32, 16, 8):
            fit = (arena - state_bytes(N, A, False) - cb - reserve * slot) // slot
            landing = min(depth * (N - 1), fit)
            if landing < N - 1 or landing >= 4096:
                continue
            local = min(16, (arena - (align64(state_bytes(N, A, False) + landing * slot) + cb)) // slot)
            if local < LOCAL_MIN or align64(state_bytes(N, A, False) + inj * slot) + KTAB_CB > arena:
                continue
            d = landing // (N - 1)
            key = (min(d, TOP_DEPTH), min(inj, 64), d, reserve, landing)
            if best is None or key > best[0]:
                best = (key, reserve, inj)
    if best is None:
        return None
    _, reserve, inj = best
    st = state_bytes(N, A, relay1d)
    landing = min(depth * (N - 1), (arena - st - cb - reserve * slot) // slot)
    local = min(16, (arena - (align64(st + landing * slot) + cb)) // slot)
    if landing < N - 1 or local < LOCAL_MIN:
        return None
    return dict(
        reserve=reserve,
        injection=inj,
        landing=landing,
        D=landing // (N - 1),
        local=local,
        slots=landing + local,
        fp32_rows=(S + A - 1) // A,
        slot_bytes=slot,
    )


def row_need(N: int, S: int, W: int, A: int, depth: int = TOP_DEPTH, relay1d: bool = True) -> dict:
    """The worst-case routed rows an accumulator core (one L1 bank) must hold for a chunk of N * S tokens: its fp32 sums
    of ceil(S / A) home rows (plus the CBs), depth landing slots for each of the N - 1 source chips (the planner's top-
    ranked depth, 3) and the local ring's floor of 2 slots - and the smallest pin (a 2048 B multiple) that holds them.
    """
    _, row_tiles, slot = row_slot(W)
    landing = depth * (N - 1)
    need = align64(state_bytes(N, A, relay1d) + landing * slot) + acc_cb_bytes(S, A, row_tiles) + LOCAL_MIN * slot
    return dict(
        fp32_rows=(S + A - 1) // A,
        landing_slots=landing,
        local_slots=LOCAL_MIN,
        slot_bytes=slot,
        bytes=need,
        pin_min=math.ceil(need / ALIGN) * ALIGN,
    )


def pin_from_env(environ=None):
    """The pinned arena_bytes, or None (unset, empty or 0: auto, today's behavior). A value that is not a positive
    multiple of 2048 raises (the arena's rows must stay whole tile heights, as auto's 32-row floor keeps them)."""
    raw = (os.environ if environ is None else environ).get(FLAG, "").strip()
    if raw in ("", "0"):
        return None
    try:
        v = int(raw.replace("_", ""))
    except ValueError:
        raise ValueError(f"{FLAG}={raw!r}: bytes a bank of the combine's arena (CombineConfig.arena_bytes), an integer")
    if v <= 0 or v % ALIGN:
        raise ValueError(
            f"{FLAG}={raw}: must be a positive multiple of {ALIGN} B (32 rows of 64 B: the arena spec's rows stay whole "
            f"tile heights, as the auto rule's 32-row floor keeps them); e.g. {max(1, v // ALIGN) * ALIGN}"
        )
    return v


def check_pin(pin: int, *, lfb: int, static_cb_bytes: int, N: int, chunk: int, W: int, A: int, splits: int = 1) -> dict:
    """The boot checks of a pin at one chunk's block build. Raises ValueError naming the flag, LFB, the auto plan and
    the pin when (a) the pin is above what auto plans from this LFB (its spec would not fit where auto's does - an L1
    OOM at the first call), or (b) it cannot hold the chunk's worst-case routed rows (row_need) in one call. Returns the
    numbers (for the boot log)."""
    auto = auto_arena_bytes(lfb, static_cb_bytes)
    S = chunk // N
    need = row_need(N, S, W, A)
    head = (
        f"{FLAG}={pin} (combine {pin} B + {TAIL_BYTES} B = spec {spec_bytes(pin)} B a bank) at chunk {chunk}: LFB {lfb} B, "
        f"static CBs {static_cb_bytes} B, auto would plan combine {auto} B (spec {spec_bytes(auto)} B)"
    )
    if pin > auto:
        raise ValueError(
            f"{head}: the pin is {pin - auto} B above the auto plan - its arena does not fit this LFB (an L1 OOM at the "
            f"first MoE call). Lower {FLAG} to <= {auto}, or unset it."
        )
    if splits != 1 or pin < need["pin_min"]:
        raise ValueError(
            f"{head}: the pin cannot hold the chunk's worst-case routed rows in one call - needs >= {need['pin_min']} B "
            f"({need['fp32_rows']} fp32 home rows per accumulator, {need['landing_slots']} landing slots = "
            f"{TOP_DEPTH} x {N - 1} source chips, {need['local_slots']} local-ring slots, {need['slot_bytes']} B a slot; "
            f"A {A}, {S} home tokens a chip), block splits {splits}. Raise {FLAG}, or unset it."
        )
    return dict(auto=auto, need=need, margin=pin - need["bytes"])
