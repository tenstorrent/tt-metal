// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Decode program: CB indices, sync words, small helpers (tt/decode.py builds the matching descriptors).
// Defines from the host: ROWS (tile height), NV (valid rows), LAYERS, CHIP, and per kernel its own.
#pragma once
#include <cstdint>

namespace d {
constexpr uint32_t STREAMS = 26, HC = 8, HT = 208, FC = 6, FT = 156;  // hidden / FFN tile columns per stream, totals
constexpr uint32_t TB16 = ROWS * 64, TB32 = ROWS * 128;               // bytes of a ROWS x 32 tile in bf16 / fp32
// CBs
constexpr uint32_t LAND = 0;   // [2 generations][4 chips][8 tiles] bf16: the partials of an all-reduce, never popped
constexpr uint32_t INV = 1;    // 2 x fp32 tile, column 0 = 1 / rms per row
constexpr uint32_t ACT_H = 2;  // 208 x bf16: hidden activations of all streams
constexpr uint32_t ACT_F = 3;  // 156 x bf16: gated FFN activations
constexpr uint32_t HUBIN = 4;  // hubs: [2 generations][13 producers][8 tiles] bf16
constexpr uint32_t X = 5;      // residual, 8 x fp32
constexpr uint32_t Y = 6;      // all-reduced output before its norm, 8 x fp32
constexpr uint32_t G = 7;      // gate, up: 12 x fp32
constexpr uint32_t W = 8;      // 1 + w of the post norm, 8 x fp32 (row 0)
constexpr uint32_t S = 9;      // row sums of squares, fp32, to the root
constexpr uint32_t ACC = 10;   // half of S inside the compute kernel
constexpr uint32_t T_H = 11, T_F = 12, T_PART = 13, T_LAND = 14;  // tokens
constexpr uint32_t SUM = 15;                                      // root: 2 x fp32 tile, one column per stream
constexpr uint32_t T_SUM = 16, INV_OUT = 17;                      // root
constexpr uint32_t RING = 18, WA = 19, WM = 20;
constexpr uint32_t COL = 21;  // hubs: the collector's copy of the slices, 208 x bf16
// sync words (16 B each) in a persistent L1 tensor at the same address on every core; all counters only grow
constexpr uint32_t F_ACT = 0;     // + stream: slices handed to the collector
constexpr uint32_t F_INV = 26;    // 1 / rms multicasts
constexpr uint32_t F_COL = 27;    // slices the collector has multicast
constexpr uint32_t F_LAND = 28;   // + chip: partials landed from that chip
constexpr uint32_t F_READY = 32;  // hubs: launches the peers have started
constexpr uint32_t F_PROD = 33;   // + producer: partials handed to the hub
constexpr uint32_t P_STATE = 48;  // counters kept across launches, 8 words per RISC: BRISC 48.., NCRISC 56..
constexpr uint32_t MARKS = 1024;  // byte offset of the timestamps: 3 RISC groups x 64 words
constexpr uint32_t EMPTY = 0xFFFFFFFF;

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
FORCE_INLINE volatile tt_l1_ptr uint32_t* word(uint32_t base, uint32_t i) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 16 * i);
}
FORCE_INLINE void wait_ge(volatile tt_l1_ptr uint32_t* p, uint32_t v) {
    do {
        invalidate_l1_cache();
    } while (static_cast<int32_t>(*p - v) < 0);
}
#if defined(COMPILE_FOR_BRISC)
constexpr uint32_t MARK0 = 0, STATE = P_STATE;
#else
constexpr uint32_t MARK0 = 64, STATE = P_STATE + 8;
#endif
FORCE_INLINE void mark(uint32_t base, uint32_t i) {
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + MARKS)[MARK0 + i] = static_cast<uint32_t>(get_timestamp());
}
#endif
}  // namespace d
