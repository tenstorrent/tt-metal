// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// SFPU side of attention: RoPE, and the softmax around the two matmuls. All tiles are FP32 in DST. A tile is 32
// vectors: vectors 2g and 2g + 1 hold the even and odd columns of four lines of a left face, vectors 2g + 8 and 2g + 9
// those of the right face next to it.
#pragma once

#include "api/compute/common.h"
#include "layout.hpp"

// Tiles of DST. RoPE: two halves of q, two of k, cos, sin.
constexpr uint32_t DST_COS = 4, DST_SIN = 5;
// Softmax: scores [QUERY_ROWS][KEY_CHUNK], then the mask of the chunk's keys, then the statistics of the rows: for each
// four lines, vector 0 is the peak of query tile row 0, vector 1 its sum, vectors 8 and 9 those of query tile row 1.
constexpr uint32_t DST_MASK = attention::QUERY_ROWS * attention::KEY_CHUNK, DST_STATS = DST_MASK + 1;
// Output: a tile row of the head, then the statistics.
constexpr uint32_t DST_OUT_STATS = attention::HEAD_TILES;

#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "experimental/llk_sfpu/ckernel_sfpu_row_common.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel::sfpu {

constexpr int vec(uint32_t tile) { return static_cast<int>(tile) * 32; }
constexpr int across(int i) { return i / 2 * 8 + i % 2; }  // the four vectors of four lines

sfpi_inline sfpi::vFloat at(int vector) { return sfpi::dst_reg[vector]; }

sfpi_inline void skip_right_face() {
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        sfpi::dst_reg += 2;  // the step is a 4-bit immediate
    }
}

template <typename F>
sfpi_inline void for_each_four_lines(F&& f) {
#pragma GCC unroll 0
    for (int face_pair = 0; face_pair < 2; ++face_pair) {
#pragma GCC unroll 0
        for (int g = 0; g < 4; ++g) {
            f();
            sfpi::dst_reg += 2;
        }
        skip_right_face();
    }
}

template <uint32_t TILE>
sfpi_inline void rotate_pair() {
    const sfpi::vFloat a = at(vec(TILE)), b = at(vec(TILE + 1));
    const sfpi::vFloat c = at(vec(DST_COS)), s = at(vec(DST_SIN));
    sfpi::dst_reg[vec(TILE)] = a * c - b * s;
    sfpi::dst_reg[vec(TILE + 1)] = b * c + a * s;
}

inline void attention_rotate() {
#pragma GCC unroll 4
    for (int i = 0; i < 32; ++i) {
        rotate_pair<0>();
        rotate_pair<2>();
        sfpi::dst_reg++;
    }
}

// SCALE_BITS: the FP32 factor from scores to exponents of 2.
template <uint32_t SCALE_BITS>
inline void attention_constants() {
    sfpi::vConstFloatPrgm0 = __builtin_bit_cast(float, SCALE_BITS);
    sfpi::vConstFloatPrgm1 = EXP_21F_C1;
    sfpi::vConstFloatPrgm2 = EXP_21F_C2;
}

inline void attention_clear() {
    for_each_four_lines([] {
        sfpi::dst_reg[vec(DST_STATS)] = -3.0e38f;
        sfpi::dst_reg[vec(DST_STATS) + 8] = -3.0e38f;
    });
}

template <bool MASKED>
sfpi_inline void hide_and_raise(int v, sfpi::vFloat& m, sfpi::vFloat& peak) {
    sfpi::vFloat x = at(v);
    if constexpr (MASKED) {
        x += m;
        sfpi::dst_reg[v] = x;
    }
    peak = sfpi::max(peak, x);
}

// Hide the masked keys of column C of the chunk, and raise the peaks to its scores. Lines 4C to 4C + 3 of the mask tile
// hold what to add to that column.
template <uint32_t C, bool MASKED>
inline void attention_peaks() {
    constexpr int V = vec(DST_MASK) + 2 * C;
    sfpi::vFloat m0 = at(V), m1 = at(V + 1), m2 = at(V + 8), m3 = at(V + 9);
#pragma GCC unroll 0
    for (int face_pair = 0; face_pair < 2; ++face_pair) {
#pragma GCC unroll 0
        for (int g = 0; g < 4; ++g) {
#pragma GCC unroll 2
            for (int r = 0; r < 2; ++r) {
                const int score = vec(r * attention::KEY_CHUNK + C);
                sfpi::vFloat peak = at(vec(DST_STATS) + 8 * r);
                hide_and_raise<MASKED>(score, m0, peak);
                hide_and_raise<MASKED>(score + 1, m1, peak);
                hide_and_raise<MASKED>(score + 8, m2, peak);
                hide_and_raise<MASKED>(score + 9, m3, peak);
                sfpi::dst_reg[vec(DST_STATS) + 8 * r] = peak;
            }
            sfpi::dst_reg += 2;
        }
        skip_right_face();
    }
}

// After the last chunk: the peak of the whole row in every lane, and sums of 0. The peak of a row with every key masked
// is raised, so that all its weights become 0.
inline void attention_row_peaks() {
    for_each_four_lines([] {
#pragma GCC unroll 2
        for (int r = 0; r < 2; ++r) {
            const sfpi::vFloat peak = row_common::subvec_max(at(vec(DST_STATS) + 8 * r));
            sfpi::dst_reg[vec(DST_STATS) + 8 * r] = sfpi::max(peak, sfpi::vFloat(-1.0e30f));
            sfpi::dst_reg[vec(DST_STATS) + 8 * r + 1] = 0.0f;
        }
    });
}

// Scores of query tile row R to exp((score - peak) * scale), and their sums. The algorithm is _sfpu_exp_21f_bf16_'s,
// which is exact to 2^-21; the matmul that follows reads 11 bits.
template <uint32_t R>
inline void attention_weights() {
    for_each_four_lines([] {
        sfpi::vFloat offset = 127.0f - at(vec(DST_STATS) + 8 * R) * sfpi::vConstFloatPrgm0;
        sfpi::vFloat c0 = EXP_21F_C0;
        sfpi::vFloat sum = at(vec(DST_STATS) + 8 * R + 1);
#pragma GCC unroll 12
        for (uint32_t i = 0; i < 4 * attention::KEY_CHUNK; ++i) {
            const int v = vec(R * attention::KEY_CHUNK + i / 4) + across(i % 4);
            sfpi::vFloat z = at(v) * sfpi::vConstFloatPrgm0 + offset;
            z = sfpi::max(z, sfpi::vFloat(0.0f));
            const sfpi::vFloat bits = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(z));
            const sfpi::vInt exponent = sfpi::exexp(bits, sfpi::ExponentMode::Biased);
            const sfpi::vMag fraction = sfpi::exman(bits);
            sfpi::vFloat f = sfpi::convert<sfpi::vFloat>(fraction, sfpi::RoundMode::Nearest);
            f = (f * sfpi::vConstFloatPrgm2 + sfpi::vConstFloatPrgm1) * f + c0;
            f = sfpi::setexp(f, exponent);
            sfpi::dst_reg[v] = f;
            sum += f;
        }
        sfpi::dst_reg[vec(DST_STATS) + 8 * R + 1] = sum;
    });
}

// The output tile row in DST divided by the sums of query tile row R.
template <uint32_t R>
inline void attention_normalize() {
    for_each_four_lines([] {
        sfpi::vFloat total = row_common::subvec_sum(at(vec(DST_OUT_STATS) + 8 * R + 1));
        total = sfpi::max(total, sfpi::vFloat(1.0e-30f));  // at least 1 unless every key is masked
        sfpi::vFloat y = sfpi::approx_recip(total);
        y = y * (2.0f - total * y);
        y = y * (1.0f - total * y) + y;
#pragma GCC unroll 16
        for (uint32_t i = 0; i < 4 * attention::HEAD_TILES; ++i) {
            const int v = vec(i / 4) + across(i % 4);
            sfpi::dst_reg[v] = at(v) * y;
        }
    });
}

}  // namespace ckernel::sfpu
#endif

#define ATTENTION_SFPU(FN) \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, FN, 0, VectorMode::RC_custom)))
#define ATTENTION_SFPU_T(FN, ...) \
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, (__VA_ARGS__), 0, VectorMode::RC_custom)))
