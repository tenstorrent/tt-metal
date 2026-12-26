// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows_attend's vector math on fp32 dest.  A vector register holds four tile rows x eight columns of one parity.

#pragma once

#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "sfpi.h"

#include "attend.h"

namespace ckernel::sfpu {

using sfpi::dst_reg;
using sfpi::vFloat;

constexpr int DT = 32;  // vector registers of a dest tile

// The first vector of tile rows 4 G .. 4 G + 3; + 1 the odd columns, + 8 the right face.
constexpr int row_group(int G) { return G < 4 ? 2 * G : 16 + 2 * (G - 4); }

template <int N, int I = 0, typename F>
sfpi_inline void repeat(F&& f) {
    if constexpr (I < N) {
        f.template operator()<I>();
        repeat<N, I + 1>(f);
    }
}

template <typename F>
sfpi_inline void columns(F&& f) {
    f.template operator()<0>();
    f.template operator()<1>();
    f.template operator()<8>();
    f.template operator()<9>();
}

// Tile rows 4 G ..: the largest score of each row over the first N tiles, in every lane of one spare vector of tile 0
// (attend.h peak_element).
template <int G, int N>
__attribute__((noinline)) void part_peak() {
    constexpr int AT = row_group(G);
    vFloat best = sfpi::max(vFloat(dst_reg[AT]), vFloat(dst_reg[AT + 1]));
    best = sfpi::max(best, vFloat(dst_reg[AT + 8]));
    best = sfpi::max(best, vFloat(dst_reg[AT + 9]));
    repeat<N - 1>([&]<int I>() __attribute__((always_inline)) {
        columns([&]<int C>()
                    __attribute__((always_inline)) { best = sfpi::max(best, vFloat(dst_reg[(I + 1) * DT + AT + C])); });
    });
    vFloat lanes = best;
    repeat<7>([&]<int I>() __attribute__((always_inline)) {
        lanes = sfpi::subvec_shflror1(lanes);
        best = sfpi::max(best, lanes);
    });
    dst_reg[row_group(6 + ((G >> 1) & 1)) + (G >> 2) * 8 + (G & 1)] = best;
}

template <int N>
inline void part_peaks() {
    repeat<6>([]<int G>() __attribute__((always_inline)) { part_peak<G, N>(); });
}

// Column 0 of rows 4 G .. of tile T, whose other columns are zero, in every lane.
template <int T, int G>
sfpi_inline vFloat row_values() {
    vFloat lanes = dst_reg[T * DT + row_group(G)];
    vFloat all = lanes;
    repeat<7>([&]<int I>() __attribute__((always_inline)) {
        lanes = sfpi::subvec_shflror1(lanes);
        all = all + lanes;
    });
    return all;
}

// Tiles 0 .. N - 1 = exp((tile - tile 3's column 0) x SCORE_SCALE), rows 0..23, rounded to bf16.
template <int G, int N>
__attribute__((noinline)) void part_weights_group() {
    vFloat peak = row_values<3, G>();
    repeat<N>([&]<int I>() __attribute__((always_inline)) {
        columns([&]<int C>() __attribute__((always_inline)) {
            constexpr int AT = I * DT + row_group(G) + C;
            dst_reg[AT] = _sfpu_exp_21f_bf16_<false>(
                dst_reg[AT] - peak, EXP_21F_ONE_LN2 * attend::SCORE_SCALE, EXP_21F_C0, EXP_21F_C1, EXP_21F_C2);
        });
    });
}

template <int N>
inline void part_weights() {
    repeat<6>([]<int G>() __attribute__((always_inline)) { part_weights_group<G, N>(); });
}

// The largest value (or the sum) of every column of tiles 0..2's first 4 GROUPS rows, as folded_element.
template <int C, int GROUPS, bool SUM>
__attribute__((noinline)) void hub_fold_columns() {
    vFloat all = dst_reg[C];
    repeat<GROUPS - 1>([&]<int I>() __attribute__((always_inline)) {
        vFloat rows = dst_reg[((I + 1) / 8) * DT + row_group((I + 1) % 8) + C];
        if constexpr (SUM) {
            all = all + rows;
        } else {
            all = sfpi::max(all, rows);
        }
    });
    dst_reg[C] = all;
}

template <int GROUPS, bool SUM>
inline void hub_fold() {
    columns([]<int C>() __attribute__((always_inline)) { hub_fold_columns<C, GROUPS, SUM>(); });
    vFloat a = dst_reg[0], b = dst_reg[1], c = dst_reg[8], d = dst_reg[9];
    vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    if constexpr (SUM) {
        a = a + b;
        c = c + d;
        a = a + c;
    } else {
        a = sfpi::max(a, b);
        c = sfpi::max(c, d);
        a = sfpi::max(a, c);
    }
    dst_reg[0] = a;
}

// Tile 0 = tile 0 x tile 1's column 0 x tile 2, rows 0..23.
inline void merge_gate() {
    repeat<6>([]<int G>() __attribute__((always_inline)) {
        vFloat scale = row_values<1, G>();
        columns([&]<int C>() __attribute__((always_inline)) {
            constexpr int AT = row_group(G) + C;
            dst_reg[AT] = dst_reg[AT] * scale * dst_reg[2 * DT + AT];
        });
    });
}

}  // namespace ckernel::sfpu
#endif
