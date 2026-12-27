// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes select: from every device's scores and local top 512 of up to 16 rows (B lanes x R) to the lanes' unions of
// selected blocks, over lane_ccl's hubs, landing cores and counters (one packet per device and landing core a call).
// - pack cores (PACKERS a row): the row's candidates as words (score key << 16) | local block, best first, to the row's
//   link's hub and the row's landing core (LAND_ROWS neighbouring rows of a lane have the same one). The key is the
//   bf16 score's bits + 1 (scores are sums of relus, so their bits order them) and 0 with block 0xFFFF for the top-k's
//   missing entries.
// - hubs: the lists of landing core g's rows to it on the peers. All eight landing cores get a packet: their counts
// step together.
// - landing core g: how many of each row's best 512 come from each device's list; these entries go to the lane's cores.
// - union cores (4 x SHARES / 2 a lane): each RISC takes one device's blocks of one residue (union.cpp has the output).
// Every core tells the first hub that it runs this program; the pack cores write into others only after its go.
#pragma once
#include <cstdint>

constexpr uint32_t CB_LAND = 0, CB_IN = 1, CB_WORDS = 2, CB_MARKS = 3, CB_ENTRIES = 5;  // MARKS, ENTRIES: one a RISC
constexpr uint32_t SEM_GO = 0, SEM_PIECES = 1, SEM_READ = 2, SEM_ROW = 3;               // SEM_ROW + j: row j is here
constexpr uint32_t TAKE = 512, LIST_BYTES = TAKE * 4, DEVICES = 4, LIST_HEADER = 16;
constexpr uint32_t LAND_ROWS = SELECT_LAND_ROWS;             // define: 1, or 2 for more than 8 rows
constexpr uint32_t PACKERS = 4, PIECE = TAKE / PACKERS / 2;  // the entries a pack core's RISC takes
constexpr uint32_t ROW_BYTES = 64 + DEVICES * LIST_BYTES;    // a row in CB_LAND of a union core: the counts, the lists

// How many of a row's best TAKE entries come from each device's best-first list (its first so many).  With `left` to
// take and 4 step - 3 <= left, the `step` next entries of the list whose step-th next one is the largest are among
// them; only the key of the list that moved on is read again.
FORCE_INLINE void taken_of(const uint32_t* const (&lists)[DEVICES], uint32_t (&taken)[DEVICES]) {
    uint32_t left = TAKE;
    for (uint32_t d = 0; d < DEVICES; ++d) {
        taken[d] = 0;
    }
    for (uint32_t step = TAKE / 8; step != 0; step /= 2) {
        // 0: past the list's end; a block's key is not less than 0, and a missing one is never taken before a list's
        // end
        const auto key_at = [&](uint32_t d) -> uint32_t {
            const uint32_t last = taken[d] + step - 1;
            return last < TAKE ? (lists[d][last] >> 16) + 1 : 0;
        };
        uint32_t key[DEVICES] = {key_at(0), key_at(1), key_at(2), key_at(3)};
        while (left != 0 && 4 * step - 3 <= left) {
            const uint32_t a = key[1] > key[0] ? 1 : 0, b = key[3] > key[2] ? 3 : 2, best = key[b] > key[a] ? b : a;
            if (key[best] == 0) {
                break;  // no list has `step` more
            }
            taken[best] += step;
            left -= step;
            key[best] = key_at(best);
        }
    }
}
