// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The routing weights of a row's picks, for the router cores that finish a row themselves (router_writer.cpp
// ROUTER_ROWS): the arithmetic of hub_router.cpp step 3, statement for statement, so that a row finished here has
// the bits the hub would have given it.

#pragma once

#include <stdint.h>

#include "moe_dm.hpp"

namespace hy4moe {

// q30 (moe_dm.hpp) with one fast path: sign 0 and exponent 120..127 (a sigmoid score in [2^-7, 1)) is exactly
// q30's m << (e - 120); every other bit pattern goes through q30 itself. The same int32 for every input.
FORCE_INLINE int32_t q30_fast(uint32_t b) {
    if ((b - 0x3C000000u) < 0x04000000u) {
        return static_cast<int32_t>(((b & 0x7FFFFFu) | 0x800000u) << (((b >> 23) & 0xFFu) - 120u));
    }
    return q30(b);
}

// value v * 2^-frac -> BF16 bits, round to nearest (hub_router.cpp to_bf16)
inline uint16_t pick_to_bf16(uint64_t v, int32_t frac) {
    if (v == 0) {
        return 0;
    }
    int32_t msb = 63 - __builtin_clzll(v);
    const int32_t shift = msb - 7;
    uint32_t m =
        shift > 0 ? static_cast<uint32_t>((v + (1ull << (shift - 1))) >> shift) : static_cast<uint32_t>(v << -shift);
    if (m >= 0x100) {
        m >>= 1;
        msb += 1;
    }
    return static_cast<uint16_t>(((127 + msb - frac) << 7) | (m & 0x7F));
}

// weights[j] = score[j] / sum(scores) * scale as BF16 bits: Q24 scores, the quotient by long division in 32 bits
// (Q23). scores: the picks' Q30 scores.
template <uint32_t K>
inline void pick_weights(const int32_t* sq, uint32_t scale_q16, uint16_t* out) {
    uint32_t sum = 0;
    uint32_t v[K];
    for (uint32_t j = 0; j < K; ++j) {
        v[j] = static_cast<uint32_t>(sq[j]) >> 6;
        if (v[j] > 0xFFFFFF) {
            v[j] = 0xFFFFFF;
        }
        sum += v[j];
    }
    // The long division above yields q = floor(v * 2^23 / sum) (v <= sum < 2^27, v < 2^24). The same q from one
    // reciprocal a row: M = floor(2^47 / sum) by long division in 32 bits (digits 2^31 / sum, then 5, 5, 5, 1 bits),
    // the estimate (v * M) >> 24 is q or q - 1 (its error is below v / 2^24 < 1), and one remainder test
    // (r = v 2^23 - est sum in [0, 2 sum) < 2^28: exact modulo 2^32) fixes it. Bit for bit the long division's q.
    uint64_t M = 0;
    if (sum > 0) {
        const uint32_t q1 = 0x80000000u / sum;
        uint32_t rem = 0x80000000u - q1 * sum;
        M = q1;
        for (uint32_t step = 0; step < 3; ++step) {
            rem <<= 5;
            const uint32_t d = rem / sum;
            M = (M << 5) | d;
            rem -= d * sum;
        }
        rem <<= 1;
        const uint32_t d = rem / sum;
        M = (M << 1) | d;
    }
    for (uint32_t j = 0; j < K; ++j) {
        uint32_t q = 0;
        if (sum > 0) {
            q = static_cast<uint32_t>((static_cast<uint64_t>(v[j]) * M) >> 24);
            const uint32_t r = (v[j] << 23) - q * sum;
            if (r >= sum) {
                ++q;
            }
        }
        out[j] = pick_to_bf16(static_cast<uint64_t>(q) * scale_q16, 39);
    }
}

// A column's K best experts of rows [r0, r1), by score + bias (Q30): best first, ties to the lower id, into the
// rows' send slots of the row buffer, each with its tag set (router_writer.cpp ROUTER_ROWS). `tile`: this core's FP32
// score tile ([ROWS, 32]: face 0 rows, then face 1 rows); `bias`: its 32 experts' Q30 biases. No NoC access: either
// data-movement RISC of the core can run it (ROUTER_CUT2: the BRISC takes the lower half of the rows, the NCRISC,
// idle once the weights are in, the upper half).
template <uint32_t K>
inline void cut_rows(
    const uint32_t* tile, const int32_t* bias, uint32_t column, uint32_t rowbuf, uint32_t r0, uint32_t r1);

// The row buffer of a router core (HY4_ROWBUF, a host-zeroed L1 tensor at the same address on every core):
//   0     ROWS receive slots of ROW_SLOT bytes: slot c = column c's K candidates of THIS core's row, then a tag word
//         the sender sets to 1 with a second write and this core clears once it has merged
//   +     ROWS send slots: this core's candidates of row r for the core of row r (the same layout, tag 1)
//   +     48 bytes: this core's row result [K ids | K weights] uint16 on its way to the hub's picks buffer
constexpr uint32_t ROW_LIST_BYTES = 96;  // K (8) candidates of 12 bytes
constexpr uint32_t ROW_SLOT = 112;       // the list and 16 bytes for the tag: a multiple of 16
constexpr uint32_t ROW_RECV = 0;
#if ROWS == 16
// 16 token rows (program.py rows=16, ROUTER_SCAN only): still 8 router cores, one per tile column of the router's
// weight; core c finishes rows c and c + 8. The row buffer keeps its 8 receive slots (their tag words: one per
// column) and 8 send slots (the first two: the NCRISC's half lists of the core's two rows), and stages two row
// results (64 bytes each).
constexpr uint32_t ROUTER_COLS = 8;
constexpr uint32_t ROWS_PER_CORE = ROWS / ROUTER_COLS;
constexpr uint32_t ROW_SEND = ROUTER_COLS * ROW_SLOT;
constexpr uint32_t ROW_PICKS = 2 * ROUTER_COLS * ROW_SLOT;
constexpr uint32_t ROWBUF_BYTES = ROW_PICKS + 64 * ROWS_PER_CORE;
#else
constexpr uint32_t ROW_SEND = ROWS * ROW_SLOT;
constexpr uint32_t ROW_PICKS = 2 * ROWS * ROW_SLOT;
constexpr uint32_t ROWBUF_BYTES = ROW_PICKS + 64;
#endif

constexpr uint32_t SEM_CUT_GO = 5;    // BRISC -> NCRISC of a router core: the score tile's address (0xFFFFFFFF: none)
constexpr uint32_t SEM_CUT_DONE = 6;  // NCRISC -> BRISC: its rows' lists are in the send slots

template <uint32_t K>
inline void cut_rows(
    const uint32_t* tile, const int32_t* bias, uint32_t column, uint32_t rowbuf, uint32_t r0, uint32_t r1) {
    for (uint32_t r = r0; r < r1; ++r) {
        const uint32_t slot = rowbuf + ROW_SEND + r * ROW_SLOT;
        Candidate* best = reinterpret_cast<Candidate*>(slot);
        for (uint32_t j = 0; j < K; ++j) {
            best[j].key = INT32_MIN;
            best[j].score = 0;
            best[j].id = 0;
        }
        for (uint32_t face = 0; face < 2; ++face) {
            const uint32_t* w = tile + (face * ROWS + r) * 16;
            const int32_t* bf = bias + face * 16;
            const uint32_t e0 = column * 32 + face * 16;
            for (uint32_t j = 0; j < 16; ++j) {
                const int32_t s = q30_fast(w[j]);
                insert_candidate<K>(best, s + bf[j], s, e0 + j);
            }
        }
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot + ROW_LIST_BYTES)[0] = 1;  // the tag
    }
}

// (program.py router_scan) What a router core holds for the scan. In a circular buffer of the router cores alone
// (HY4_SCAN_CB: program-allocated, so one address on all of them; data only, read after its tag): the 8 columns' FP32
// score tiles (slot c written by router core c; a core's own slot is not used: its tile is in its output buffer)
// and behind them the selection bias of all 256 experts (read from the hub at every launch). In the row buffer (a
// host-zeroed tensor): the tags, in the tag words of its receive slots (tag c set by core c behind its tile and
// cleared by the reader; a core's own tag word is the source of its tag writes, at the destination's offset in
// the 16-byte word), and the half list the NCRISC hands the BRISC, in the first send slot.
constexpr uint32_t SCAN_TILES = 0;
constexpr uint32_t SCAN_TILE_BYTES = ROW_TILE_BYTES_F32;
constexpr uint32_t SCAN_BIAS = 8 * SCAN_TILE_BYTES;
constexpr uint32_t SCAN_BYTES = SCAN_BIAS + 1024;
constexpr uint32_t scan_tag(uint32_t rowbuf, uint32_t c) { return rowbuf + ROW_RECV + c * ROW_SLOT + ROW_LIST_BYTES; }
constexpr uint32_t scan_half(uint32_t rowbuf) { return rowbuf + ROW_SEND; }

// Column c's 32 experts of row `row` into `best` (K entries, best first, ties to the lower id: columns are scanned
// in ascending order). `tile`: the column's FP32 score tile; `bias`: all experts' Q30 biases; `tag`: the word the
// column's core sets behind its tile (waited for, bounded, and cleared), or null for this core's own tile. False
// when the tag did not come: the slot is scanned as it is.
template <uint32_t K>
inline bool scan_column(
    Candidate* best,
    uint32_t c,
    uint32_t row,
    const uint32_t* tile,
    const int32_t* bias,
    volatile tt_l1_ptr uint32_t* tag) {
    bool ok = true;
    if (tag != nullptr) {
        ok = wait_ge(tag, 1);
        invalidate_l1_cache();
    }
    for (uint32_t face = 0; face < 2; ++face) {
        const uint32_t* w = tile + (face * ROWS + row) * 16;
        const uint32_t e0 = c * 32 + face * 16;
        const int32_t* bf = bias + e0;
        for (uint32_t j = 0; j < 16; ++j) {
            const int32_t sc = q30_fast(w[j]);
            insert_candidate<K>(best, sc + bf[j], sc, e0 + j);
        }
    }
    if (tag != nullptr) {
        tag[0] = 0;  // seen: cleared for the next launch
    }
    return ok;
}

}  // namespace hy4moe
