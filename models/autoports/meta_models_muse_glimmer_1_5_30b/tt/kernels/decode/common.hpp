// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Decode program: CB indices, sync words, small helpers (tt/decode.py builds the matching descriptors).
// Defines from the host: ROWS (tile height = user rows), NV (users), LAYERS, CHIP, HALVES (1 attention, 2 FFN, 3 both),
// GLOBAL_LO / HI (bit per layer: full attention), SYNC / POS (L1 tensors on every core), O_* (offsets of the buffers other
// cores write to from CB LAND, the first CB of every core; the host derives them from the allocation order, check() compares).
#pragma once
#include <cstdint>

namespace d {
constexpr uint32_t STREAMS = 26, HC = 8, HT = 208, FC = 6, FT = 156;  // hidden / FFN tile columns per stream, totals
constexpr uint32_t TB16 = ROWS * 64, TB32 = ROWS * 128;               // bytes of a ROWS x 32 tile in bf16 / fp32
constexpr bool TWO = ROWS > 16;  // 32 rows: tiles of four faces, and every prep core serves rows u and u + 16
constexpr uint32_t FR = TWO ? 16 : ROWS, PLACES = TWO ? 32 : 16;  // rows of a face; places per field of POS
// byte offset of row u's half h (16 columns) in a tile of e-byte numbers
constexpr uint32_t in_tile(uint32_t u, uint32_t h, uint32_t e) { return (TWO ? (u / 16 * 2 + h) * 16 + u % 16 : h * ROWS + u) * 16 * e; }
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
constexpr uint32_t RING = 18, WA = 19, WM = 20, WH = 25;
constexpr uint32_t COL = 21;  // hubs: the collector's copy of the slices, 208 x bf16
constexpr uint32_t ACT_O = 22;  // 32 x bf16: gated attention output (this chip's 8 heads)
constexpr uint32_t QKV = 23;    // streams 0-23: 3 x fp32, columns of q | g | k | v
// every core: per user 5 x 8-row bf16 tiles: q heads x 4, then the new K, V row (16 exponents, 16 x 16 B)
constexpr uint32_t Q = 24;
constexpr uint32_t LOGITS = 26;  // up to 64 x fp32 where ACT_F was: raw logits (before the softcap) of the step
constexpr uint32_t EMB = 27, SCL = 28;  // embedding rows, 8 x bf16, and their 1 / rms, fp32 column 0
constexpr uint32_t EROW = 29;           // one user's 256 embedding values, and one page of scales
// prep cores (one per user, or users u and u + 16: P_IN, P_ROPE, P_G, P_R2, P_S2 twice), 16-row tiles
constexpr uint32_t P_IN = 30;    // 12 x fp32: q heads (rows 0-7) + k (row 8) x 4, g x 4, v (row 0) x 4
constexpr uint32_t P_ROPE = 31;  // cos, cos, sin, sin of the user's position
constexpr uint32_t P_TAB = 32;   // cos A x 2, sin A x 2, cos B x 2, sin B x 2 (position = 1024 A + B)
constexpr uint32_t P_NRM = 33, P_SCALE = 34, P_Q = 35, P_KV = 36, P_G = 37, P_INVX = 38;
constexpr uint32_t P_R2 = 39;    // [its rows][8 groups] V sums in strips (reduce.hpp), fp32 tiles of 32 x 32
constexpr uint32_t P_S2 = 44;    // their exp sums, a strip each: one tile
constexpr uint32_t P_OUT = 40, T_PIN = 41, T_R2 = 42;
// SDPA cores, tiles of 8 rows (a row per head), EACC of 16
constexpr uint32_t KRING = 45, KV = 46;  // KV blocks: 64-B units / bfp8 tiles
constexpr uint32_t E = 47;               // exp(scores), bf16
constexpr uint32_t EACC = 48, R_OUT = 49, T_Q = 51, T_R1 = 52, R1_OUT = 53;
constexpr uint32_t R1 = 54;  // leaders: [NV / 8][8 members] V sums in strips (reduce.hpp), fp32 tiles of 32 x 32; R_OUT and R1_OUT: V sums, exp sums
constexpr uint32_t R1_S = 50;  // leaders: [NV / 8] tiles of 8 strips of exp sums
// a unit's rows as one tile (joint()), in buffers of the prep cores' numbers
constexpr uint32_t QU = 35;     // [SHARE] bf16 of 32 rows, 4 for every 4 rows: q; row v of the 4: rows 8 v .. 8 v + 7
constexpr uint32_t EU = 40;     // exp(scores), bf16, where E is
constexpr uint32_t EACCU = 39;  // [9] for every 4 rows, fp32: V sums x 4, dims 0-15 and dims 16-31 apart, and exp sums; in ACT_H with 16 rows
constexpr uint32_t T_TAIL = 56;  // the new row is in the tail block
constexpr uint32_t PT = 55;  // this core's page-table entries: [NV][PT_W]; 32 rows: then [NV][16] of the sliding-window layers
constexpr uint32_t TAP = 43;     // stream cores: [5][8 tiles] bf16: the residual after the drafter's target layers (TAPS)
// which of the drafter's inputs the residual after layer l is, -1: none
// TAPS 2: they go to DRAM instead (stream_n.cpp)
inline int32_t tap_of(uint32_t l) { return !TAPS ? -1 : l == 1 ? 0 : l == 13 ? 1 : l == 25 ? 2 : l == 37 ? 3 : l == 49 ? 4 : -1; }
// The gate and up matmuls are summed in three fixed parts of the K range (tiles of 4 K x 6 columns to a group): OWN groups on
// the stream core, HA and HB on its two helpers, SDPA cores that read those weights while the DRAM waits for the attention
// (HELP; without it the stream core computes the three parts itself, so that every batch size gives the same bits).
constexpr uint32_t HRING = 57, HW = 58;  // helpers: their weights, 64-B units / tiles
constexpr uint32_t HP = 59;              // helpers: 12 x fp32, partial gate and up columns
constexpr uint32_t GH = 60, T_GH = 61;   // stream cores: the partial sums of parts HA and HB, [2][12] x fp32
constexpr uint32_t T_AH = 62;            // helpers: the FFN's activations have landed
constexpr uint32_t KGRP = 52, OWN = KGRP - HA - HB, WIDE = 16;  // groups of gate (up); slices from WIDE on go to every core
constexpr uint32_t T16 = 1024, T32 = 2048;  // bytes of a 16-row tile
constexpr uint32_t H16 = 512;               // bytes of an 8-row tile
constexpr uint32_t VSUMS = 4096, STRIP = 512;  // bytes of a member's V sums and exp sums (reduce.hpp)
constexpr uint32_t SDPA = 64, BLOCK = 128, WINDOW = 2048, KVB = 34816;  // SDPA cores, tokens and bytes of a KV block

struct Range {  // KV blocks lo..hi that a token at pos attends to in this layer
    uint32_t lo, hi;
};
inline bool is_global(uint32_t layer) { return (layer < 32 ? GLOBAL_LO >> layer : GLOBAL_HI >> (layer - 32)) & 1; }
inline Range reach(bool global, uint32_t pos) { return {global || pos < WINDOW ? 0 : (pos - WINDOW + 1) / BLOCK, pos / BLOCK}; }
inline Range range(uint32_t layer, uint32_t pos) { return reach(is_global(layer), pos); }
// Core P plays logical core (P - 4 u) % 64 for user u, so users at the same position load different cores; blocks and the order
// of the sums go by the logical core (logical() below). 32 rows: (P - turn) % 64.
// logical SDPA core c: its first block of the range and how many it has (every 64th)
inline uint32_t first_block(Range r, uint32_t c) { return r.lo + ((c - r.lo) & (SDPA - 1)); }
inline uint32_t n_blocks(Range r, uint32_t c) {
    const uint32_t j = first_block(r, c);
    return j > r.hi ? 0 : (r.hi - j) / SDPA + 1;
}
// Every RISC that uses positions or tokens calls await_inputs first: they land once per launch (collector_n.cpp).
#if defined(COMPILE_FOR_BRISC)
constexpr uint32_t RISC = 0;
#elif defined(COMPILE_FOR_NCRISC)
constexpr uint32_t RISC = 1;
#else
constexpr uint32_t RISC = 2 + COMPILE_FOR_TRISC;
#endif
inline void await_inputs() {
    asm volatile("fence");  // the L1 data cache outlives a launch
    volatile uint32_t* seen = reinterpret_cast<volatile uint32_t*>(SYNC + 16 * (154 + RISC));
    const uint32_t n = *seen + 1;
    *seen = n;
    while (static_cast<int32_t>(*reinterpret_cast<volatile uint32_t*>(SYNC + 16 * 153) - n) < 0) {
        asm volatile("fence");
    }
    asm volatile("fence");
}
// -1: an idle row; it computes at position 0 and writes no KV
inline bool idle(uint32_t u) { return reinterpret_cast<volatile int32_t*>(POS)[u] < 0; }
inline uint32_t position(uint32_t u) { return idle(u) ? 0 : reinterpret_cast<volatile uint32_t*>(POS)[u]; }
inline uint32_t token_of(uint32_t u) { return reinterpret_cast<volatile uint32_t*>(POS)[PLACES + u]; }
// GROUPS (speculation): rows that are consecutive tokens of one request, sharing its KV blocks. leader(u): the first row of u's
// group; every row attends to the K, V rows of the group's rows up to itself. A group is shorter than a block, so its new rows lie
// in the row's last block and, across a boundary, in the one before.
inline uint32_t leader(uint32_t u) { return GROUPS ? reinterpret_cast<volatile uint32_t*>(POS)[2 * PLACES + u] : u; }
// core C holds the block before the last, and it has new rows
inline bool straddles(Range r, uint32_t u, uint32_t C) {
    return GROUPS && r.hi && (r.hi - 1) % SDPA == C && position(leader(u)) / BLOCK < r.hi;
}
// In a full-attention layer with a block or more for every SDPA core the rows of a group share the reads by SHARE rows: they have
// their first row's core order, a block is read once and each of them attends to it before it goes. (With fewer blocks the rows' own
// orders spread the work better.) JOINT (attend_unit.hpp): UNIT (4) of them are multiplied as one tile, the same bits; the compute is then
// faster than the reads of every 4 rows, so 8 share them, and in the other layers 4. Row by row they share by UNIT rows: the reads hide
// behind the compute.
// Idle rows, at the end of a group, stay alone. The rows u .. unit_end(global, u) - 1 are served together.
// 32 rows: in the other layers too, by 2 rows: that halves the reads, which 32 rows of their own order would wait for. The units' blocks
// lie end to end over the cores, so that no core has more than its share.
#ifndef JOINT
#define JOINT 0
#endif
constexpr uint32_t UNIT = 4;
#if JOINT
constexpr uint32_t SHARE = JOINT;
#else
constexpr uint32_t SHARE = UNIT;
#endif
inline bool deep(bool global, uint32_t u) { return global && position(leader(u)) / BLOCK >= SDPA; }
inline bool shares(bool global, uint32_t u) { return GROUPS && !idle(u) && (TWO || JOINT || deep(global, u)); }
// so many rows, counted from the group's first one
inline uint32_t unit_of(bool global, uint32_t u) { return deep(global, u) ? SHARE : TWO ? 2 : UNIT; }
inline uint32_t unit_end(bool global, uint32_t u) {
    uint32_t e = u + 1;
    if (shares(global, u)) {
        const uint32_t unit = unit_of(global, u);
        while (e < NV && leader(e) == leader(u) && (e - leader(u)) % unit && !idle(e)) {
            ++e;
        }
    }
    return e;
}
inline bool joint(bool global, uint32_t u, uint32_t e) { return JOINT && e - u > 1; }
// the blocks of the rows u .. e - 1 of a unit (the window of the first may begin a block earlier)
inline Range span(bool global, uint32_t u, uint32_t e) {
    const Range r = reach(global, position(e - 1));
    return {TWO || JOINT ? reach(global, position(u)).lo : r.lo, r.hi};
}
inline uint8_t turn[2][NV];  // 32 rows, by kind of layer: the core that is logical core 0 for the row
inline void place() {  // after await_inputs, before logical
    for (uint32_t k = 0; TWO && k < 2; ++k) {
        for (uint32_t u = 0, e, at = 0; u < NV; u = e) {
            e = unit_end(k, u);
            const Range r = span(k, u, e);
            for (uint32_t i = u; i < e; ++i) {
                turn[k][i] = (at - r.lo) & (SDPA - 1);
            }
            at += r.hi - r.lo + 1;
        }
    }
}
inline uint32_t logical(uint32_t P, bool global, uint32_t u) {
    return (P - (TWO ? turn[global][u] : 4 * (shares(global, u) ? u - (u - leader(u)) % unit_of(global, u) : u))) & (SDPA - 1);
}
#if defined(PT_W)
// where in PT the entry of row u's block j is
inline uint32_t entry(bool global, uint32_t u, uint32_t j) { return !TWO || global ? u * PT_W + j / SDPA : NV * PT_W + 16 * u + j / SDPA % 16; }
#endif
inline bool last_of_group(uint32_t u) { return !GROUPS || u + 1 == NV || leader(u + 1) != leader(u) || idle(u + 1); }
// sync words (16 B each) in a persistent L1 tensor at the same address on every core; all counters only grow
constexpr uint32_t F_ACT = 0;     // + stream: slices handed to the collector
constexpr uint32_t F_INV = 26;    // 1 / rms multicasts
constexpr uint32_t F_COL = 27;    // slices the collector has multicast
constexpr uint32_t F_LAND = 28;   // + chip: partials landed from that chip
constexpr uint32_t F_READY = 32;  // hubs: launches the peers have started
constexpr uint32_t F_PROD = 33;   // + producer: partials handed to the hub
constexpr uint32_t F_BAD = 46;    // an address of the host's differs from the CB's
constexpr uint32_t F_BASE = 47;   // stream cores: address of CB LAND
constexpr uint32_t F_QK = 64;     // prep: + stream: q, k, v, g columns delivered
constexpr uint32_t F_Q = TWO ? 162 : 96;      // + user: queries multicast
constexpr uint32_t F_R1 = TWO ? 194 : 112;    // reduce leaders: + 8 * (user / 8) + member
constexpr uint32_t F_R2 = 128;    // prep: + 8 * (user / 16) + group
constexpr uint32_t F_OUT = TWO ? 96 : 136;   // collector: + user: attention rows delivered
constexpr uint32_t F_COLO = 152;  // attention rows multicast
constexpr uint32_t F_POS = 153;   // launches whose positions and tokens have landed
constexpr uint32_t F_GH = 160;    // stream cores: + part: partial sums delivered
constexpr uint32_t F_SEEN = 154;  // + RISC: launches this RISC has started
constexpr uint32_t P_STATE = 48;  // counters kept across launches, 8 words per RISC: BRISC 48.., NCRISC 56..
constexpr uint32_t MARKS = 4096;  // byte offset of the timestamps: 3 RISC groups x 64 words
constexpr uint32_t EMPTY = 0xFFFFFFFF;
// 32 rows: some buffers lie in others whose data are used up by then (decode.py, _cbs): the first tile of R1 and R1_S in ACT_H's place
// (behind Q), of GH behind LAND; byte offset of EROW behind GH
constexpr uint32_t R1_AT = TWO ? 20 : 0, S1_AT = TWO ? 52 : 0, GH_AT = TWO ? 32 : 0, EROW_AT = TWO ? 224 * 1024 : 0;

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
#define A_LAND get_write_ptr(d::LAND)
#define A_INV (A_LAND + O_INV)
#define A_Q (A_LAND + O_Q)
#define A_ACT_H (A_LAND + O_ACT_H)
#define A_ACT_F (A_LAND + O_ACT_F)
#define A_ACT_O (A_LAND + O_ACT_O)
#define A_HUBIN (A_LAND + O_HUBIN)
#define A_COL (A_LAND + O_COL)
#define A_P_IN (A_LAND + O_P_IN)
#define A_P_R2 (A_LAND + O_P_R2)
#define A_P_S2 (A_LAND + O_P_S2)
#define A_R1 (A_LAND + O_R1)
#define A_R1_S (A_LAND + O_R1_S)
#define A_GH (A_LAND + O_GH)
FORCE_INLINE void check(uint32_t cb, uint32_t addr) {
    if (get_write_ptr(cb) != addr) {
        *word(SYNC, F_BAD) = 0x1000 + cb;
    }
}
#if defined(MARKL)  // tests: only the marks of layer MARKL, and mark 63 when the next one starts
static bool marking = false;
// the step: words 40 its start, 41 the first layer's, 42 the end of the last, 43 the kernel's, 44 time in full-attention layers
FORCE_INLINE void stamp(uint32_t i, uint32_t l = 0) {
    volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SYNC + MARKS) + MARK0;
    static uint32_t before;
    const uint32_t now = static_cast<uint32_t>(get_timestamp());
    if (i == 40) {
        m[44] = 0;
    } else if (i == 42 && l && is_global(l - 1)) {
        m[44] = m[44] + now - before;
    }
    before = now;
    if (i != 42 || l == LAYERS) {
        m[i] = now;
    }
    if (i == 42 && !l) {
        m[41] = now;
    }
}
FORCE_INLINE void mark_layer(uint32_t l) {
    marking = l == MARKL;
    if (l == MARKL + 1) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SYNC + MARKS)[MARK0 + 63] = static_cast<uint32_t>(get_timestamp());
    }
}
#else
FORCE_INLINE void stamp(uint32_t, uint32_t = 0) {}
FORCE_INLINE void mark_layer(uint32_t) {}
constexpr bool marking = true;
#endif
FORCE_INLINE void mark(uint32_t base, uint32_t i) {
    if (!marking) {
        return;
    }
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + MARKS)[MARK0 + i] = static_cast<uint32_t>(get_timestamp());
}
#endif
}  // namespace d
