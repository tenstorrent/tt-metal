// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Perf 2 (P2E1, perf_experiments/b_bank_runs_paced): bank-run column permutation of a block.
//
// An interleaved DRAM tensor of tile pages puts page p in bank p % NB at in-bank offset p / NB, so the pages
// p, p + NB, p + 2 NB, ... sit at CONSECUTIVE addresses of one bank. A block of `w` columns starting at column c0 of
// one tile row is then NB (or fewer) contiguous per-bank runs instead of w tiles. GM_BANK_PERM lays a block's
// columns into its L1 slots in run order, so one NoC read moves a whole run (B K rows, the bias row) -- the B column
// line's injector was issue-bound at one read per 576 B bfp4 tile (Qwen3.8 gate_up M = 512: 141.0 -> 125.1 us).
//   3  whole runs, the block's first run rotated by line (GM_PERM_LROT, host-modeled) so the column lines'
//      chunked-finish output drains do not all start on one bank. Slot <-> column tables, block_n <= TAB_MAX.
//   1  the same runs unrotated, from run 0 (host fallback when block_n > TAB_MAX); K row k starts its reads at run
//      (k + c0 / w) % NB (GM_PERM_ROT) so the line injectors do not walk the banks in lockstep.
// Matmul is indifferent to a column permutation inside the block (compute maps B slot n -> output slot n, whatever
// the subblock widths -- mixed-width or chunked), so only the B / bias reads and the output writes see it. The output
// is still written one tile per write, in natural column order (bank-run output writes measured slower).
// Off (0): the identity, every caller keeps its plain per-tile loop.

#include <cstdint>

#ifndef GM_BANK_PERM
#define GM_BANK_PERM 0
#endif
#ifndef GM_PERM_NB
#define GM_PERM_NB 8
#endif
// Bank stagger of the run visit order (mode 1): B K row k starts at run (k + c0 / w) % NB so the line injectors do
// not walk the banks in lockstep.
#ifndef GM_PERM_ROT
#define GM_PERM_ROT 1
#endif
// Mode 3 piece length: the in-block runs cut into pieces of <= GM_PERM_PIECE tiles, laid level-major (piece 0 of
// every run, then piece 1 of every run, ...): a short slot range (a compute chunk) then spans several banks.
#ifndef GM_PERM_PIECE
#define GM_PERM_PIECE 2
#endif
#ifndef GM_PERM_LROT
#define GM_PERM_LROT 0
#endif
#ifndef GM_PERM_BN
#define GM_PERM_BN 1
#endif
#ifndef GM_PERM_OWNS_NAT
#define GM_PERM_OWNS_NAT 1
#endif

namespace bank_perm {

constexpr uint32_t mode = GM_BANK_PERM;
constexpr bool on = mode != 0;
constexpr uint32_t NB = GM_PERM_NB;

// Mode 3 layout of the block (c0, w): fn(slot, block-relative column, len), level-major pieces of <= GM_PERM_PIECE
// tiles, the runs of each level visited from run `rho` (GM_PERM_LROT: rho puts the block's first run on bank
// (c0 / GM_PERM_BN) % NB, so concurrent lines -- whose c0 differ by a block -- start their slot order, and hence
// their chunked-finish output drain, on different banks instead of all on bank c0 % NB).
template <typename Fn>
FORCE_INLINE void for_layout(uint32_t c0, uint32_t w, Fn fn) {
    constexpr uint32_t L = GM_PERM_PIECE;
    const uint32_t q = w / NB;
    const uint32_t r = w % NB;
    const uint32_t ng = w < NB ? w : NB;
    const uint32_t maxlen = q + (r ? 1 : 0);
    uint32_t rho = 0;
    if constexpr (GM_PERM_LROT != 0) {
        rho = ((c0 / GM_PERM_BN) * GM_PERM_LROT + NB * 64 - c0 % NB) % NB;  // first run's bank = (j * LROT) % NB
        if (ng != NB && ng != 0) {
            rho = rho % ng;
        }
    }
    uint32_t s = 0;
    for (uint32_t p0 = 0; p0 < maxlen; p0 += L) {
        uint32_t g = rho;
        for (uint32_t h = 0; h < ng; ++h) {
            const uint32_t len = q + (g < r ? 1 : 0);
            if (p0 < len) {
                const uint32_t n = len - p0 < L ? len - p0 : L;
                fn(s, g + p0 * NB, n);
                s += n;
            }
            g = g + 1 == ng ? 0 : g + 1;
        }
    }
}

// Runs of the block (c0, w): fn(slot, column, len) -- `len` slots from `slot` hold columns column + t * NB.
// `first` (mode 1): the run the visit starts at (wrapping).
template <typename Fn>
FORCE_INLINE void for_runs(uint32_t c0, uint32_t w, uint32_t first, Fn fn) {
    if constexpr (mode == 1) {
        const uint32_t q = w / NB;
        const uint32_t r = w % NB;
        const uint32_t ng = w < NB ? w : NB;
        uint32_t g = ng == NB ? first % NB : (ng ? first % ng : 0);
        for (uint32_t i = 0; i < ng; ++i) {
            fn(g * q + (g < r ? g : r), c0 + g, q + (g < r ? 1 : 0));
            g = g + 1 == ng ? 0 : g + 1;
        }
    } else if constexpr (mode == 3) {
        (void)first;
        for_layout(c0, w, [&](uint32_t slot, uint32_t col, uint32_t len) { fn(slot, c0 + col, len); });
    }
}

// Mode 3: slot <-> column tables of the last block seen (rebuilt when (c0, w) changes; one block at a time).
constexpr uint32_t TAB_MAX = 64;
inline uint16_t tab_col[TAB_MAX];   // slot -> block-relative column
inline uint16_t tab_slot[TAB_MAX];  // block-relative column -> slot
inline uint32_t tab_c0 = 0xFFFFFFFFu;
inline uint32_t tab_w = 0xFFFFFFFFu;
FORCE_INLINE void tab_build(uint32_t c0, uint32_t w) {
    if (c0 == tab_c0 && w == tab_w) {
        return;
    }
    tab_c0 = c0;
    tab_w = w;
    for_layout(c0, w, [&](uint32_t slot, uint32_t col, uint32_t len) {
        for (uint32_t t = 0; t < len; ++t) {
            tab_col[slot + t] = col + t * NB;
            tab_slot[col + t * NB] = slot + t;
        }
    });
}

// Division-free walk over the columns of consecutive slots (slot0, slot0 + 1, ...) of the block (c0, w): the
// output writers call it per tile, and the baby RISC-Vs have no hardware divide.
struct Cursor {
    uint32_t col;  // column of the current slot
    uint32_t c0, q, r, g, i, len;
    FORCE_INLINE Cursor(uint32_t c0_, uint32_t w, uint32_t slot0) {
        if constexpr (mode == 3) {
            tab_build(c0_, w);
            c0 = c0_;
            i = slot0;
            col = c0 + tab_col[i];
        } else if constexpr (mode == 1) {
            c0 = c0_;
            q = w / NB;
            r = w % NB;
            g = 0;
            len = q + (r ? 1 : 0);
            uint32_t start = 0;
            while (len != 0 && start + len <= slot0) {
                start += len;
                ++g;
                len = q + (g < r ? 1 : 0);
            }
            i = slot0 - start;
            col = c0 + g + i * NB;
        } else {
            col = c0_ + slot0;  // off
        }
    }
    FORCE_INLINE void next() {
        if constexpr (mode == 3) {
            ++i;
            col = c0 + tab_col[i < TAB_MAX ? i : 0];
        } else if constexpr (mode == 1) {
            if (++i == len) {
                i = 0;
                ++g;
                len = q + (g < r ? 1 : 0);
                col = c0 + g;
            } else {
                col += NB;
            }
        } else {
            ++col;
        }
    }
};

// Per output tile of row-block (c0, w), in write order: fn(slot, column). Mode 1 / order 0: natural column order
// (consecutive writes rotate over the banks, as the op's plain loop); else slot order.
template <typename Fn>
FORCE_INLINE void for_out_tiles(uint32_t c0, uint32_t w, Fn fn) {
    if constexpr (mode == 3) {
        tab_build(c0, w);
        for (uint32_t o = 0; o < w; ++o) {
            fn(tab_slot[o], c0 + o);
        }
    } else if constexpr (mode == 1) {
        const uint32_t q = w / NB;
        const uint32_t r = w % NB;
        uint32_t g = 0, i = 0;
        for (uint32_t o = 0; o < w; ++o) {
            fn(g * q + (g < r ? g : r) + i, c0 + o);
            if (++g == NB) {
                g = 0;
                ++i;
            }
        }
    } else {
        Cursor cur(c0, w, 0);
        for (uint32_t s = 0; s < w; ++s, cur.next()) {
            fn(s, cur.col);
        }
    }
}

// The run a B K row starts at: (k + blk) % NB, `blk` = a per-block constant (block_salt, computed once per block).
FORCE_INLINE uint32_t block_salt(uint32_t c0, uint32_t w) {
    if constexpr (mode != 1 || GM_PERM_ROT == 0) {
        return 0;
    } else {
        return w ? c0 / w : 0;
    }
}
FORCE_INLINE uint32_t first_run(uint32_t k, uint32_t salt) {
    if constexpr (mode != 1 || GM_PERM_ROT == 0) {
        return 0;
    } else {
        return (k + salt) % NB;  // NB is a compile-time constant
    }
}

// One B / bias K row of a block in run order: reads(l1 slot base, page of the row's column 0).
template <typename Acc>
FORCE_INLINE void read_row_runs(
    const Acc& acc, uint32_t row_page, uint32_t c0, uint32_t w, uint32_t first, uint32_t l1, uint32_t tile_bytes) {
    for_runs(c0, w, first, [&](uint32_t slot, uint32_t col, uint32_t len) {
        noc_async_read(acc.get_noc_addr(row_page + col), l1 + slot * tile_bytes, len * tile_bytes);
    });
}

}  // namespace bank_perm
