// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — the host-built piece table, decoded the same way by every matmul-core kernel.
//
// The words are compiled in (define MRS_TABLE) where every chip has the same table, as on a ring: the host sends the
// common args on every call, once per rectangle of a kernel group. Otherwise (a line) they are common runtime args,
// from a kernel-specific base T0:
//   T0 + 2p     piece p word 0: owner (positions after this chip, modulo the group) | chunk_m << 8 | chunk_n << 16 |
//   act << 24 | fill << 26 | rot << 27
//                 act: 0 = send East, 1 = send West, 2 = store (owner piece); fill = first piece of its
//                 shared-operand region (the resident K-prefix is multicast there, re-credited later); rot
//                 (balanced_blocks) = the core column that takes the piece's first +1 column (column remainder
//                 rotated over the call: core i_c takes part (i_c - rot) mod n_col of the piece's balanced split)
//   T0 + 2p + 1 piece p word 1: n_arr | stream0 << 2 | stream1 << 3 | thr0 << 8 | thr1 << 20
//                 (arrival i lands once sem_landed[stream_i][link] >= thr_i)
//   T0 + 2 NP   chunk rows: chunks_m words (block-relative r0 | nr << 16), then chunk cols (c0 | nc << 16)

#pragma once

#include <cstdint>

namespace mrs {

constexpr uint32_t ACT_STORE = 2;

struct Piece {
    uint32_t o, cm, cn, act, fill, n_arr, d0, d1, thr0, thr1, rot;
};

struct Range {
    uint32_t off, n;
};

#ifdef MRS_TABLE
constexpr uint32_t TABLE_WORDS[] = {MRS_TABLE};
constexpr uint32_t table_base(uint32_t) { return 0; }
inline uint32_t table_word(uint32_t idx) { return TABLE_WORDS[idx]; }
#else
constexpr uint32_t table_base(uint32_t common_arg) { return common_arg; }
inline uint32_t table_word(uint32_t idx) { return get_common_arg_val<uint32_t>(idx); }
#endif

// Rotations that differ per chip (define MRS_ROT): one word per piece, 5 bits for each chip position. A kernel calls
// set_chip(common arg slot of the chip's position) before it reads a piece.
#ifdef MRS_ROT
constexpr uint32_t ROT_WORDS[] = {MRS_ROT};
inline uint32_t rot_shift = 0;
inline void set_chip(uint32_t common_arg) { rot_shift = 5 * get_common_arg_val<uint32_t>(common_arg); }
inline uint32_t piece_rot(uint32_t, uint32_t p) { return (ROT_WORDS[p] >> rot_shift) & 0x1F; }
#else
inline void set_chip(uint32_t) {}
inline uint32_t piece_rot(uint32_t w0, uint32_t) { return (w0 >> 27) & 0x1F; }
#endif

inline Piece read_piece(uint32_t t0, uint32_t p) {
    const uint32_t w0 = table_word(t0 + 2 * p);
    const uint32_t w1 = table_word(t0 + 2 * p + 1);
    return Piece{
        w0 & 0xFF,
        (w0 >> 8) & 0xFF,
        (w0 >> 16) & 0xFF,
        (w0 >> 24) & 0x3,
        (w0 >> 26) & 0x1,
        w1 & 0x3,
        (w1 >> 2) & 0x1,
        (w1 >> 3) & 0x1,
        (w1 >> 8) & 0xFFF,
        (w1 >> 20) & 0xFFF,
        piece_rot(w0, p)};
}

// part i of n tiles cut into k balanced parts
inline Range split(uint32_t n, uint32_t k, uint32_t i) {
    const uint32_t base = n / k, rem = n % k;
    return Range{i * base + (i < rem ? i : rem), base + (i < rem ? 1u : 0u)};
}

inline Range chunk_entry(uint32_t idx) {
    const uint32_t w = table_word(idx);
    return Range{w & 0xFFFF, w >> 16};
}

// This core's sub-block of piece pc (block-relative rows / cols, valid extents).
struct CoreBlock {
    uint32_t row0, vm, col0, vn;
    // s1fix remainder fold (host plan fold): this grid column's remainder column (block-relative), at window / slot
    // column vn, and this core's rows of it (core-relative)
    uint32_t rem_col = 0;
    uint32_t rem_r0 = 0, rem_nr = 0;
    bool has_rem = false;
};

// s1fix remainder fold (ported from one-bucket all's block_of<true>, rem_first / rem_skip off): the piece's nc columns
// over n_col grid columns are q = nc / n_col MAIN columns per grid column (vn = q on every core) and e = nc % n_col
// REMAINDER columns; remainder column j goes to the grid columns of group j (split(n_col, e, j)), grid column i_c at
// position pos in its group computes the remainder tiles of its own rows split(vm, group size, pos). The remainder
// column sits at window / slot column vn (< CN), so the window, the slot and the transport keep their shapes.
// No rotation (the host clears bal with the fold).
template <bool fold = false>
inline CoreBlock core_block(
    uint32_t t0,
    uint32_t np,
    uint32_t chunks_m,
    const Piece& pc,
    uint32_t n_row,
    uint32_t n_col,
    uint32_t i_r,
    uint32_t i_c) {
    const Range cr = chunk_entry(t0 + 2 * np + pc.cm);
    const Range cc = chunk_entry(t0 + 2 * np + chunks_m + pc.cn);
    const Range sr = split(cr.n, n_row, i_r);
    if constexpr (fold) {
        const uint32_t q = cc.n / n_col, e = cc.n % n_col;
        CoreBlock b{cr.off + sr.off, sr.n, cc.off + i_c * q, q};
        if (e != 0) {
            uint32_t j = 0;
            Range g = split(n_col, e, 0);
            while (i_c >= g.off + g.n) {
                ++j;
                g = split(n_col, e, j);
            }
            const Range rr = split(sr.n, g.n, i_c - g.off);
            b.has_rem = true;
            b.rem_col = cc.off + n_col * q + j;
            b.rem_r0 = rr.off;
            b.rem_nr = rr.n;
        }
        return b;
    }
    // balanced_blocks: the column remainder starts at core column pc.rot (a permutation of the balanced parts)
    const uint32_t v = i_c + n_col - pc.rot;
    const Range sc = split(cc.n, n_col, v >= n_col ? v - n_col : v);
    return CoreBlock{cr.off + sr.off, sr.n, cc.off + sc.off, sc.n};
}

// fold: valid prefix of the slot (row stride CN): main tiles and the remainder tiles at column vn
inline uint32_t fold_span(const CoreBlock& b, uint32_t CN) {
    uint32_t s = (b.vm - 1) * CN + b.vn;
    if (b.rem_nr != 0) {
        const uint32_t r = (b.rem_r0 + b.rem_nr - 1) * CN + b.vn + 1;
        s = r > s ? r : s;
    }
    return s;
}

// Whether K-block b of the shared operand is one of its nkb_res resident blocks. Prefix (spread false): the first
// nkb_res. Spread (packed4_feed): the nkb_res resident blocks spaced evenly over the nkb (b resident when
// floor((b + 1) r / n) > floor(b r / n)), so the streamed (re-read + multicast) windows of a piece are spread over the
// whole K loop instead of crowding its tail: the row sender then has nkb / (nkb - nkb_res) matmul windows of time per
// streamed window. The K order of the matmul is unchanged (bit-identical); only where each K-block's bytes live moves.
constexpr bool res_block(uint32_t b, uint32_t nkb, uint32_t nkb_res, bool spread) {
    return spread ? ((b + 1) * nkb_res / nkb != b * nkb_res / nkb) : b < nkb_res;
}

}  // namespace mrs
