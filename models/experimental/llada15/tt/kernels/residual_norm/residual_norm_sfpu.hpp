// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// SFPU side of residual_norm. All tiles are FP32 in DST. A tile is 32 vectors of 4 lines x 8 columns: vectors 2g and
// 2g + 1 hold the even and odd columns of four lines of a left face, vectors 2g + 8 and 2g + 9 those of the right face.
//
// One vector holds a value for each of a tile's 32 rows: that of row 4c + j is in line j, column c.
#pragma once

#include "api/compute/common.h"
#include "layout.hpp"

// Adding: residuals, updates, sums of squares.
constexpr uint32_t ADD_BATCH = 3;
constexpr uint32_t DST_UPDATE = ADD_BATCH, DST_SQUARES = 2 * ADD_BATCH;
// Inverting: a tile per chip, then the result.
constexpr uint32_t DST_INVERSE = residual_norm::CHIPS;
// Scaling: residuals, inverses, weights.
constexpr uint32_t SCALE_BATCH = 4;
constexpr uint32_t DST_SCALE_INVERSE = SCALE_BATCH, DST_WEIGHT = SCALE_BATCH + 1;

#ifdef TRISC_MATH
#include <utility>

#include "ckernel_sfpu_sqrt.h"
#include "experimental/llk_sfpu/ckernel_sfpu_row_common.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel::sfpu {

constexpr int vec(uint32_t tile) { return static_cast<int>(tile) * 32; }
constexpr int across(int i) { return i / 2 * 8 + i % 2; }       // the four vectors of four lines
constexpr int lines(int g) { return g / 4 * 16 + g % 4 * 2; }  // the first vector of lines 4g to 4g + 3

sfpi_inline sfpi::vFloat at(int vector) { return sfpi::dst_reg[vector]; }

// vConstTileId is twice the lane, so its low bits are twice the lane's column.
sfpi_inline sfpi::vInt twice_column() { return sfpi::vConstTileId & 15; }

template <int TILES, bool FIRST, int G>
sfpi_inline void add_and_square() {
    sfpi::vFloat squares = 0.0f;
#pragma GCC unroll 12
    for (int i = 0; i < 4 * TILES; ++i) {
        const int v = vec(i / 4) + lines(G) + across(i % 4);
        const sfpi::vFloat x = at(v) + at(vec(DST_UPDATE) + v);
        sfpi::dst_reg[v] = x;
        squares = x * x + squares;
    }
    squares = row_common::subvec_sum(squares);
    if constexpr (!FIRST) {
        squares += at(vec(DST_SQUARES));
    }
    v_if(twice_column() == 2 * G) { sfpi::dst_reg[vec(DST_SQUARES)] = squares; }
    v_endif;
}

template <int TILES, bool FIRST, int... Gs>
sfpi_inline void add_and_square_all(std::integer_sequence<int, Gs...>) {
    (add_and_square<TILES, FIRST, Gs>(), ...);
}

// residual += update, and the squares of the sums added up over the rows.
template <int TILES, bool FIRST>
inline void residual_norm_add() {
    add_and_square_all<TILES, FIRST>(std::make_integer_sequence<int, 8>{});
}

// The sums of squares, one vector, to line 0 of the two upper faces: lines j to vector j.
inline void residual_norm_stick() {
    sfpi::vFloat a = at(vec(DST_SQUARES)), b = 0.0f, c = 0.0f, d = 0.0f;
    sfpi::vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    sfpi::dst_reg[vec(DST_SQUARES)] = a;
    sfpi::dst_reg[vec(DST_SQUARES) + 1] = b;
    sfpi::dst_reg[vec(DST_SQUARES) + 8] = c;
    sfpi::dst_reg[vec(DST_SQUARES) + 9] = d;
}

sfpi_inline sfpi::vFloat over_chips(int v) {
    sfpi::vFloat sum = at(v) + at(vec(1) + v);
    sum += at(vec(2) + v);
    sum += at(vec(3) + v);
    return sum;
}

// FACTOR_BITS, EPSILON_BITS: FP32. ``pairs``: which vectors hold this tile row, see layout.hpp.
template <uint32_t FACTOR_BITS, uint32_t EPSILON_BITS>
inline void residual_norm_invert(const uint32_t pairs) {
#pragma GCC unroll 0
    for (uint32_t i = 0; i < pairs; ++i) {
        sfpi::dst_reg += 2;
    }
    {
        // Line k of vector j is core k's part of the rows 4c + j.
        sfpi::vFloat a = over_chips(0), b = over_chips(1), c = over_chips(2), d = over_chips(3);
        sfpi::vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
        math::reset_counters(p_setrwc::SET_D);  // back to tile 0
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        a += b;
        c += d;
        a += c;
        a = a * __builtin_bit_cast(float, FACTOR_BITS) + __builtin_bit_cast(float, EPSILON_BITS);
        sfpi::dst_reg[vec(0)] = a;
    }
    sfpi::dst_reg[vec(0)] = _calculate_sqrt_body_</*APPROXIMATE=*/false, /*RECIPROCAL=*/true, /*FAST_APPROX=*/true>(at(0));
}

inline void residual_norm_sqrt_constants() { sqrt_init</*APPROXIMATION_MODE=*/false>(); }

template <int G>
sfpi_inline void spread() {
    sfpi::vFloat v = at(0);
    v_if(twice_column() != 2 * G) { v = 0.0f; }
    v_endif;
    sfpi::dst_reg[vec(DST_INVERSE) + lines(G)] = row_common::subvec_sum(v);
}

template <int... Gs>
sfpi_inline void spread_all(std::integer_sequence<int, Gs...>) {
    (spread<Gs>(), ...);
}

// The value of each row to all columns of the first vector of its four lines.
inline void residual_norm_spread() { spread_all(std::make_integer_sequence<int, 8>{}); }

// Lines 4 BATCH + t of the weight tile hold the weights of tile t of the batch: to one vector per tile, with the four
// vectors across the tile in its lines.
template <int BATCH>
inline void residual_norm_weights() {
    constexpr int V = vec(DST_WEIGHT) + 2 * BATCH;
    sfpi::vFloat a = at(V), b = at(V + 1), c = at(V + 8), d = at(V + 9);
    sfpi::vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    sfpi::dst_reg[vec(DST_WEIGHT) + 16] = a;
    sfpi::dst_reg[vec(DST_WEIGHT) + 17] = b;
    sfpi::dst_reg[vec(DST_WEIGHT) + 18] = c;
    sfpi::dst_reg[vec(DST_WEIGHT) + 19] = d;
}

// ROUND: to BFLOAT16, for the packer cuts the bits off.
template <bool ROUND>
sfpi_inline void scale(int v, sfpi::vFloat inverse, sfpi::vFloat weight) {
    sfpi::vFloat x = at(v) * inverse;
    x = x * weight;
    if constexpr (ROUND) {
        x = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
    }
    sfpi::dst_reg[v] = x;
}

template <int T, bool ROUND>
inline void residual_norm_scale() {
    sfpi::vFloat a = at(vec(DST_WEIGHT) + 16 + T), b = a, c = a, d = a;
    {
        sfpi::vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);  // vector i: the weights of the columns of across(i), in all lines
    }
#pragma GCC unroll 8
    for (int g = 0; g < 8; ++g) {
        const sfpi::vFloat inverse = at(vec(DST_SCALE_INVERSE) + lines(g));
        scale<ROUND>(vec(T) + lines(g), inverse, a);
        scale<ROUND>(vec(T) + lines(g) + 1, inverse, b);
        scale<ROUND>(vec(T) + lines(g) + 8, inverse, c);
        scale<ROUND>(vec(T) + lines(g) + 9, inverse, d);
    }
}

}  // namespace ckernel::sfpu
#endif

#define NORM_SFPU(FN, ...)                       \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(      \
        DST_SYNC_MODE, DST_ACCUM_MODE, FN, 0, VectorMode::RC_custom, ##__VA_ARGS__)))
#define NORM_SFPU_T(FN, TEMPLATE_ARGS, ...)      \
    MATH((SFPU_UNARY_CALL(                       \
        DST_SYNC_MODE, DST_ACCUM_MODE, FN, TEMPLATE_ARGS, 0, VectorMode::RC_custom, ##__VA_ARGS__)))
