// SPDX-License-Identifier: Apache-2.0
// SFPU passes of the fused wide residual (resid_common.h), fp32 DEST (full sync: 8 tiles), whole 32x32 tiles.
//   pass1<WRITE, NR>: DEST 0..2 = X_s, 3 = u -> [X_s <- X_s ret_s + u wr_s in 0..2]; a_q -> 4 + q; a_q^2 -> 6 + q
//   sum<N>: DEST 0 <- DEST 0 + ... + DEST N-1 (elementwise, fixed order)
//   row_bcast_sum: DEST 0 <- every element replaced by the sum of its row (32 columns), SFPU-only fp32
//   stats: DEST 0..G-1 = the group's partial row sums -> rsqrt(sum / D + eps) in 0
// The FPU (matmul with a ones tile) was not used for the row sums: its accumulation lost ~2^-12 per row (sum of
// squares biased low by ~1.7e-4, per-row std 3e-4, independent of the operand's mantissa bits; RESIDUAL.md).
//   pass2: DEST 0 = a, 1 = rs, 2 = gamma -> bf16_rne(a * rs * gamma) in 0
#pragma once

#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace rks {

constexpr uint32_t T = 32;  // DEST tile stride in sfpi rows

FORCE_INLINE sfpi::vFloat bits(uint32_t b) { return sfpi::vFloat(ckernel::sfpu::Converter::as_float(b)); }

// nearest bf16, ties to even (the packer's fp32 -> bf16 conversion is then exact)
FORCE_INLINE sfpi::vFloat round_bf16(sfpi::vFloat v) {
    sfpi::vInt u = sfpi::as<sfpi::vInt>(v);
    sfpi::vInt lsb = (u >> 16) & 1;
    u = u + lsb;
    u = u + 0x7FFF;
    u = u & sfpi::vInt(0xFFFF0000u);
    return sfpi::as<sfpi::vFloat>(u);
}

// pass 1, one SFPU call per output so the coefficients stay in registers for the whole face:
// write<S>: (base tile S) X_S <- X_S ret + u wr, u at tile 3
template <uint32_t S>
inline void write_face(uint32_t ret, uint32_t wr) {
    const sfpi::vFloat r = bits(ret);
    const sfpi::vFloat w = bits(wr);
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0] * r;
        sfpi::dst_reg[0] = sfpi::dst_reg[(3 - S) * T] * w + x;
        sfpi::dst_reg++;
    }
}

// read<Q>: (base tile 0) a = c0 X_0 + c1 X_1 + c2 X_2 -> tile 4 + Q, a^2 -> tile 6 + Q
template <uint32_t Q>
inline void read_face(uint32_t c0, uint32_t c1, uint32_t c2) {
    const sfpi::vFloat k0 = bits(c0);
    const sfpi::vFloat k1 = bits(c1);
    const sfpi::vFloat k2 = bits(c2);
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat a = sfpi::dst_reg[0] * k0;
        a = sfpi::dst_reg[1 * T] * k1 + a;
        a = sfpi::dst_reg[2 * T] * k2 + a;
        sfpi::dst_reg[(4 + Q) * T] = a;
        sfpi::dst_reg[(6 + Q) * T] = a * a;
        sfpi::dst_reg++;
    }
}

template <uint32_t N>
inline void sum_face() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat s = sfpi::dst_reg[0];
#pragma GCC unroll 8
        for (uint32_t i = 1; i < N; ++i) {
            s = s + sfpi::dst_reg[i * T];
        }
        sfpi::dst_reg[0] = s;
        sfpi::dst_reg++;
    }
}

// One SFPLOAD covers 4 tile rows x 8 columns (dst_reg[2j]: rows 4j..4j+3 of a face, even columns; dst_reg[2j+1]:
// the odd columns); SFPSHFT2 SUBVEC_SHFLROR1 rotates the 8 lanes of each row. Per 4-row group: add the 4 loads of
// the face pair (32 columns), butterfly over the 8 lanes (rotate 4, 2, 1), store the row total to all 4 places.
FORCE_INLINE sfpi::vFloat ror(sfpi::vFloat v) { return sfpi::subvec_shflror1(v); }
template <uint32_t F0>  // sfpi index of the group's even-column load in the left face (face pair: +8 right face)
FORCE_INLINE void row_group() {
    sfpi::vFloat v = sfpi::dst_reg[F0];
    v = v + sfpi::dst_reg[F0 + 1];
    sfpi::vFloat w = sfpi::dst_reg[F0 + 8];
    w = w + sfpi::dst_reg[F0 + 9];
    v = v + w;
    v = v + ror(ror(ror(ror(v))));
    v = v + ror(ror(v));
    v = v + ror(v);
    sfpi::dst_reg[F0] = v;
    sfpi::dst_reg[F0 + 1] = v;
    sfpi::dst_reg[F0 + 8] = v;
    sfpi::dst_reg[F0 + 9] = v;
}
inline void row_bcast_sum_tile() {
    row_group<0>();
    row_group<2>();
    row_group<4>();
    row_group<6>();
    row_group<16>();
    row_group<18>();
    row_group<20>();
    row_group<22>();
}

template <uint32_t G>
inline void stats_face(uint32_t inv_n, uint32_t eps) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat s = sfpi::dst_reg[0];
#pragma GCC unroll 8
        for (uint32_t i = 1; i < G; ++i) {
            s = s + sfpi::dst_reg[i * T];
        }
        sfpi::vFloat v = s * bits(inv_n) + bits(eps);
        // rsqrt: bit-trick seed, three Newton steps (fp32-accurate; identical on every core of the group)
        sfpi::vInt i = sfpi::as<sfpi::vInt>(v);
        i = sfpi::vInt(0x5f3759df) - (i >> 1);
        sfpi::vFloat y = sfpi::as<sfpi::vFloat>(i);
        sfpi::vFloat hv = v * 0.5f;
        y = y * (1.5f - hv * y * y);
        y = y * (1.5f - hv * y * y);
        y = y * (1.5f - hv * y * y);
        sfpi::dst_reg[0] = y;
        sfpi::dst_reg++;
    }
}

inline void pass2_face() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat h = sfpi::dst_reg[0] * sfpi::dst_reg[1 * T];
        h = h * sfpi::dst_reg[2 * T];
        sfpi::dst_reg[0] = round_bf16(h);
        sfpi::dst_reg++;
    }
}

inline void init() { ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {}); }

template <bool WRITE, uint32_t NR>
inline void pass1(const rk::Coef& k) {
    if constexpr (WRITE) {
        _llk_math_eltwise_unary_sfpu_params_(write_face<0>, 0, VectorMode::RC, k.ret[0], k.wr[0]);
        _llk_math_eltwise_unary_sfpu_params_(write_face<1>, 1, VectorMode::RC, k.ret[1], k.wr[1]);
        _llk_math_eltwise_unary_sfpu_params_(write_face<2>, 2, VectorMode::RC, k.ret[2], k.wr[2]);
    }
    if constexpr (NR >= 1) {
        _llk_math_eltwise_unary_sfpu_params_(read_face<0>, 0, VectorMode::RC, k.c[0][0], k.c[0][1], k.c[0][2]);
    }
    if constexpr (NR >= 2) {
        _llk_math_eltwise_unary_sfpu_params_(read_face<1>, 0, VectorMode::RC, k.c[1][0], k.c[1][1], k.c[1][2]);
    }
}
template <uint32_t N>
inline void sum() {
    _llk_math_eltwise_unary_sfpu_params_(sum_face<N>, 0, VectorMode::RC);
}
inline void row_bcast_sum() { _llk_math_eltwise_unary_sfpu_params_(row_bcast_sum_tile, 0, VectorMode::RC_custom); }
template <uint32_t G>
inline void stats(uint32_t inv_n, uint32_t eps) {
    _llk_math_eltwise_unary_sfpu_params_(stats_face<G>, 0, VectorMode::RC, inv_n, eps);
}
inline void pass2() { _llk_math_eltwise_unary_sfpu_params_(pass2_face, 0, VectorMode::RC); }

}  // namespace rks
