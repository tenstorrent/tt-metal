// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — the host-built piece table, decoded the same way by every matmul-core kernel.
//
// Common runtime args, from a kernel-specific base T0:
//   T0 + 2p     piece p word 0: owner | chunk_m << 8 | chunk_n << 16 | act << 24 | fill << 26
//                 act: 0 = send East, 1 = send West, 2 = store (owner piece); fill = first piece of its
//                 shared-operand region (the resident K-prefix is multicast there, re-credited later)
//   T0 + 2p + 1 piece p word 1: n_arr | stream0 << 2 | stream1 << 3 | thr0 << 8 | thr1 << 20
//                 (arrival i lands once sem_landed[stream_i][link] >= thr_i)
//   T0 + 2 NP   chunk rows: chunks_m words (block-relative r0 | nr << 16), then chunk cols (c0 | nc << 16)

#pragma once

#include <cstdint>

namespace mrs {

constexpr uint32_t ACT_STORE = 2;

struct Piece {
    uint32_t o, cm, cn, act, fill, n_arr, d0, d1, thr0, thr1;
};

struct Range {
    uint32_t off, n;
};

inline Piece read_piece(uint32_t t0, uint32_t p) {
    const uint32_t w0 = get_common_arg_val<uint32_t>(t0 + 2 * p);
    const uint32_t w1 = get_common_arg_val<uint32_t>(t0 + 2 * p + 1);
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
        (w1 >> 20) & 0xFFF};
}

// part i of n tiles cut into k balanced parts
inline Range split(uint32_t n, uint32_t k, uint32_t i) {
    const uint32_t base = n / k, rem = n % k;
    return Range{i * base + (i < rem ? i : rem), base + (i < rem ? 1u : 0u)};
}

inline Range chunk_entry(uint32_t idx) {
    const uint32_t w = get_common_arg_val<uint32_t>(idx);
    return Range{w & 0xFFFF, w >> 16};
}

// This core's sub-block of piece pc (block-relative rows / cols, valid extents).
//
// Remainder fold (host plan "fold", scatter -1 only; perf_experiments/remainder_split): the piece's nc columns over the
// n_col grid columns are cut into a MAIN part of q = nc / n_col columns per grid column (vn = q on every core, never
// q + 1) and e = nc % n_col REMAINDER columns. Remainder column j goes to the grid columns of group j (split(n_col, e,
// j)); grid column i_c at position pos in its group computes the remainder tiles of its own A rows
// split(vm, group size, pos). The remainder column sits in the W window's column q (the column that was padding or
// the (q+1)-th column of the old split), so the window, the slot (CM x CN, row stride CN), the transport and the
// landing keep their shapes: the slot holds main tiles at (r, 0..q-1) and remainder tiles at (r, q) for
// r in [rem_r0, rem_r0 + rem_nr). Per core vm * q + rem_nr tiles instead of CM x CN (focus case: 44 + 1 vs 48).
// Remainder DRAM spread (host plan "rem_alt" / "rem_skip", perf_experiments/ystack_halves; only the W reads and the
// owner stores move, never a tile's K order or slot position): rem_first puts the remainder columns at the START of
// the piece's columns (main columns shifted by e), so the two halves' remainder columns sit in different DRAM banks
// (W tile column c is bank c mod 8 when Nt is a multiple of 8) instead of every grid column of both halves re-reading
// one bank; rem_skip clears has_rem (the reader skips the remainder column) on a grid column none of whose cores
// computes a remainder tile (the column's largest row count, split(cr.n, n_row, 0), gets none).
struct CoreBlock {
    uint32_t row0, vm, col0, vn;
    uint32_t rem_col;         // block-relative column of this grid column's remainder column (has_rem)
    uint32_t rem_r0, rem_nr;  // this core's remainder rows (core-relative), possibly none
    bool has_rem;             // this grid column's W window carries a remainder column at window column vn
};

template <bool fold>
inline CoreBlock block_of(
    Range cr,
    Range cc,
    uint32_t n_row,
    uint32_t n_col,
    uint32_t i_r,
    uint32_t i_c,
    bool rem_first = false,
    bool rem_skip = false) {
    const Range sr = split(cr.n, n_row, i_r);
    if constexpr (!fold) {
        const Range sc = split(cc.n, n_col, i_c);
        return CoreBlock{cr.off + sr.off, sr.n, cc.off + sc.off, sc.n, 0, 0, 0, false};
    } else {
        const uint32_t q = cc.n / n_col, e = cc.n % n_col;
        CoreBlock b{cr.off + sr.off, sr.n, cc.off + (rem_first ? e : 0) + i_c * q, q, 0, 0, 0, false};
        if (e != 0) {
            uint32_t j = 0;
            Range g = split(n_col, e, 0);
            while (i_c >= g.off + g.n) {
                ++j;
                g = split(n_col, e, j);
            }
            const Range rr = split(sr.n, g.n, i_c - g.off);
            b.has_rem = !rem_skip || split(split(cr.n, n_row, 0).n, g.n, i_c - g.off).n != 0;
            b.rem_col = cc.off + (rem_first ? 0 : n_col * q) + j;
            b.rem_r0 = rr.off;
            b.rem_nr = rr.n;
        }
        return b;
    }
}

// valid prefix of the slot (row stride CN): main tiles and, with the fold, remainder tiles at column vn
inline uint32_t span_of(const CoreBlock& b, uint32_t CN) {
    uint32_t s = (b.vm - 1) * CN + b.vn;
    if (b.rem_nr != 0) {
        const uint32_t r = (b.rem_r0 + b.rem_nr - 1) * CN + b.vn + 1;
        s = r > s ? r : s;
    }
    return s;
}

template <bool fold = false>
inline CoreBlock core_block(
    uint32_t t0,
    uint32_t np,
    uint32_t chunks_m,
    const Piece& pc,
    uint32_t n_row,
    uint32_t n_col,
    uint32_t i_r,
    uint32_t i_c,
    bool rem_first = false,
    bool rem_skip = false) {
    const Range cr = chunk_entry(t0 + 2 * np + pc.cm);
    const Range cc = chunk_entry(t0 + 2 * np + chunks_m + pc.cn);
    return block_of<fold>(cr, cc, n_row, n_col, i_r, i_c, rem_first, rem_skip);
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
