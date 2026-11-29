# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The acceptance walk of a decode pass with verify blocks as the ROOT does it in the IN program (HY4_DM_WALK;
kernels/embed_hub.cpp HY4_IN_WALK is this function word for word), and the host's copy of it (the check of the
device's every pass). No ttnn: plain ints.

The WALK PAGE (128 B of the root's DRAM, 32 uint32):
    0 ..  7   the tokens the rows were fed in the pass before
    8 .. 15   their positions (IDLE_FROM and above: the row idled)
   16 .. 23   the wiring, written by the host with the tables: row r = first row of its block | its index in the
              block << 8 | the block's rows << 16  (rows of a block are consecutive; 0 rows: the row is not bound)
   24 .. 31   the LAST position the row's request may run (its first decode position + max_new - 1)
The READ PACK's four id pages (16 words each; words 0 .. 7 the rows): HEAD's ids, the fill's, the two draft steps'.
The FORCED page (16 words): bit 31 set = the host wrote this row's token (and its position into the walk page's
word 8 + r): a host-written row is today's row.

``walk`` returns the tokens and positions the NEXT pass feeds (and the page's words 0 .. 15 after it)."""

IDLE = 0xFFFFFFFF
IDLE_FROM = 1 << 27
FORCED = 1 << 31
ROWS = 8


def wiring_word(first: int, index: int, rows: int) -> int:
    return int(first) | int(index) << 8 | int(rows) << 16


def walk(page, ids, fill, step1, step2, forced):
    """page: the walk page's 32 words; ids / fill / step1 / step2: the read pack's pages (>= 8 words each); forced:
    the forced page (>= 8 words). Returns (tokens[8], positions[8])."""
    fed, pos, wiring, last = page[0:8], page[8:16], page[16:24], page[24:32]
    tokens, positions = [0] * ROWS, [IDLE] * ROWS
    for r in range(ROWS):
        if forced[r] & FORCED:  # the host's row: its token, and the position it wrote
            tokens[r], positions[r] = forced[r] & 0x7FFFFFFF, pos[r]
            if positions[r] >= IDLE_FROM:
                tokens[r], positions[r] = 0, IDLE
            continue
        first, index, rows = wiring[r] & 0xFF, (wiring[r] >> 8) & 0xFF, (wiring[r] >> 16) & 0xFF
        if rows == 0 or pos[first] >= IDLE_FROM:  # not bound, or its block idled
            continue
        a = 0
        while a + 1 < rows and pos[first + a + 1] < IDLE_FROM and fed[first + a + 1] == ids[first + a]:
            a += 1
        q = pos[first] + a + 1 + index
        if q > last[first]:
            continue
        positions[r] = q
        tokens[r] = ids[first + a] if index == 0 else (fill, step1, step2)[index - 1][first + a]
    return tokens, positions
