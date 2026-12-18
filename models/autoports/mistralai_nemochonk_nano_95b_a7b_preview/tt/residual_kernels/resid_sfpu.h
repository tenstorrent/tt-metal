// SPDX-License-Identifier: Apache-2.0
// SFPU passes of the fused wide residual (resid_common.h), fp32 DEST (full sync: 8 tiles), whole 32x32 tiles.
//   pass1<WRITE, NR>: DEST 0..2 = X_s, 3 = u -> [X_s <- X_s ret_s + u wr_s in 0..2]; a_q -> 4 + q; tf32(a_q^2) -> 6 + q
//   stats: DEST 0..G-1 = the group's partial row sums -> rsqrt(sum / D + eps) in 0
//   pass2: DEST 0 = a, 1 = rs, 2 = gamma -> bf16_rne(a * rs * gamma) in 0
#pragma once

#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace rks {

constexpr uint32_t T = 32;  // DEST tile stride in sfpi rows

FORCE_INLINE sfpi::vFloat bits(uint32_t b) { return sfpi::vFloat(ckernel::sfpu::Converter::as_float(b)); }

// nearest value with SQB explicit mantissa bits (ties away): the matmul operand of the row sums of squares. The
// unpacker truncates fp32 to tf32 (SQB <= 10 makes that exact); SQB < 10 is a precision sweep (RESIDUAL.md)
template <uint32_t SQB>
FORCE_INLINE sfpi::vFloat round_mant(sfpi::vFloat v) {
    sfpi::vInt u = sfpi::as<sfpi::vInt>(v);
    u = u + (int)(1u << (22 - SQB));
    u = u & sfpi::vInt(~((1u << (23 - SQB)) - 1u));
    return sfpi::as<sfpi::vFloat>(u);
}

// nearest bf16, ties to even (the packer's fp32 -> bf16 conversion is then exact)
FORCE_INLINE sfpi::vFloat round_bf16(sfpi::vFloat v) {
    sfpi::vInt u = sfpi::as<sfpi::vInt>(v);
    sfpi::vInt lsb = (u >> 16) & 1;
    u = u + lsb;
    u = u + 0x7FFF;
    u = u & sfpi::vInt(0xFFFF0000u);
    return sfpi::as<sfpi::vFloat>(u);
}

template <bool WRITE, uint32_t NR>
inline void pass1_face(const rk::Coef* k) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        if constexpr (WRITE) {
            sfpi::vFloat u = sfpi::dst_reg[3 * T];
            sfpi::dst_reg[0 * T] = sfpi::dst_reg[0 * T] * bits(k->ret[0]) + u * bits(k->wr[0]);
            sfpi::dst_reg[1 * T] = sfpi::dst_reg[1 * T] * bits(k->ret[1]) + u * bits(k->wr[1]);
            sfpi::dst_reg[2 * T] = sfpi::dst_reg[2 * T] * bits(k->ret[2]) + u * bits(k->wr[2]);
        }
#pragma GCC unroll 2
        for (uint32_t q = 0; q < NR; ++q) {
            sfpi::vFloat a = sfpi::dst_reg[0 * T] * bits(k->c[q][0]);
            a = a + sfpi::dst_reg[1 * T] * bits(k->c[q][1]);
            a = a + sfpi::dst_reg[2 * T] * bits(k->c[q][2]);
            sfpi::dst_reg[(4 + q) * T] = a;
            sfpi::dst_reg[(6 + q) * T] = round_mant<rk::SQB>(a * a);
        }
        sfpi::dst_reg++;
    }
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
    _llk_math_eltwise_unary_sfpu_params_(pass1_face<WRITE, NR>, 0, VectorMode::RC, &k);
}
template <uint32_t G>
inline void stats(uint32_t inv_n, uint32_t eps) {
    _llk_math_eltwise_unary_sfpu_params_(stats_face<G>, 0, VectorMode::RC, inv_n, eps);
}
inline void pass2() { _llk_math_eltwise_unary_sfpu_params_(pass2_face, 0, VectorMode::RC); }

}  // namespace rks
