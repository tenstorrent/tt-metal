// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// E1 (perf_experiments/b_bank_run_reads): bank-run column permutation of a block.
//
// An interleaved DRAM tensor of tile pages puts page p in bank p % NB at in-bank offset p / NB, so the pages
// p, p + NB, p + 2 NB, ... sit at CONSECUTIVE addresses of one bank. A block of `w` columns starting at column c0 of
// one tile row is then NB (or fewer) contiguous per-bank runs instead of w tiles. GM_BANK_PERM lays a block's
// columns into its L1 slots in run order, so one NoC transfer moves a whole run (B K rows, the bias row, output rows):
//   1  in-block: slot order = run g = 0 .. NB-1 (columns c0 + g, c0 + g + NB, ...), each run's columns in order.
//      Valid for any N (the run is contiguous within one tile row whatever N is).
//   2  bank-major columns: the block's "columns" c0 .. c0 + w - 1 are VIRTUAL indices q of the bank-major order
//      (q -> column (q % P) * NB + q / P, P = N / NB, needs N % NB == 0); a run is a maximal range of q on one bank.
// Matmul is indifferent to a column permutation inside the block (compute maps B slot n -> output slot n), so only
// the operand / bias reads and the output writes see it: every one of them walks the same runs.
// Off (0): the identity, every caller keeps its plain per-tile loop.

#include <cstdint>

#ifndef GM_BANK_PERM
#define GM_BANK_PERM 0
#endif
#ifndef GM_PERM_NB
#define GM_PERM_NB 8
#endif
#ifndef GM_PERM_P
#define GM_PERM_P 1
#endif
#ifndef GM_PERM_B_RUNS
#define GM_PERM_B_RUNS 1
#endif
#ifndef GM_PERM_OUT_RUNS
#define GM_PERM_OUT_RUNS 1
#endif
// Bank stagger of the run visit order (mode 1): 0 = run 0 first on every row; 1 = output rows start on bank
// (trow + col0 / cols) % NB, B K rows on bank (k + col0 / cols) % NB -- otherwise every core of the grid starts its
// row on the same one or two banks (col0 is a multiple of the block width) and walks the banks in lockstep.
#ifndef GM_PERM_ROT
#define GM_PERM_ROT 1
#endif
#ifndef GM_PERM_ROW_RUNS
#define GM_PERM_ROW_RUNS 1
#endif

namespace bank_perm {

constexpr uint32_t mode = GM_BANK_PERM;
constexpr bool on = mode != 0;
constexpr uint32_t NB = GM_PERM_NB;
constexpr uint32_t P = GM_PERM_P;

// Runs of the block (c0, w): fn(slot, column, len) -- `len` slots from `slot` hold columns column + t * NB.
// `first` (mode 1): the run the visit starts at (wrapping), so concurrent writers start on different banks.
template <typename Fn>
FORCE_INLINE void for_runs(uint32_t c0, uint32_t w, uint32_t first, Fn fn) {
    if constexpr (mode == 1) {
        const uint32_t q = w / NB;
        const uint32_t r = w % NB;
        const uint32_t ng = w < NB ? w : NB;
        uint32_t g = ng ? first % ng : 0;
        for (uint32_t i = 0; i < ng; ++i) {
            fn(g * q + (g < r ? g : r), c0 + g, q + (g < r ? 1 : 0));
            g = g + 1 == ng ? 0 : g + 1;
        }
    } else if constexpr (mode == 2) {
        uint32_t s = 0;
        while (s < w) {
            const uint32_t v = c0 + s;
            const uint32_t bank = v / P;
            const uint32_t i = v - bank * P;
            const uint32_t len = (P - i) < (w - s) ? (P - i) : (w - s);
            fn(s, i * NB + bank, len);
            s += len;
        }
    }
}

// The run (mode 1) whose bank is `bank`, for a block whose run 0 starts at page `page0` (wrapped into the runs).
FORCE_INLINE uint32_t run_on_bank(uint32_t page0, uint32_t w, uint32_t bank) {
    if constexpr (mode != 1 || GM_PERM_ROT == 0) {
        return 0;
    } else {
        const uint32_t ng = w < NB ? w : NB;
        const uint32_t g = (bank % NB + NB - page0 % NB) % NB;
        return ng ? g % ng : 0;
    }
}

}  // namespace bank_perm
