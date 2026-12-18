// SPDX-License-Identifier: Apache-2.0
// fp32 SFPU passes of the HUB (wide residual), one pass over whole 32x32 DEST tiles (full-sync DEST, 8 fp32 tiles).
//
// write_read: DEST 0..3 = the 4 chips' partial updates z_c, 4..6 = residual streams X_s, ->
//     u = sum_c z_c;  X_s <- alpha_s X_s + beta_s u  (DEST 4..6);  a = sum_s c_s X_s (DEST 7);  a^2 (DEST 0)
// write:      DEST 0..3 = z_c, 4..6 = X_s -> X_s <- alpha_s X_s + beta_s sum_c z_c (DEST 4..6)
// read:       DEST 0..2 = X_s -> a = sum_s c_s X_s (DEST 3); a^2 (DEST 4)
// scale2:     DEST 0 = a, 1 = rs (row-sum based rsqrt), 2 = gamma -> DEST 0 = a * rs * gamma, rounded for LoFi
// rms:        DEST 0 = sum of squares -> rsqrt(sum * inv_n + eps)
#pragma once

#include "ckernel_sfpu_rsqrt.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpu_round.h"

namespace ncf_sfpu {

constexpr uint32_t T = 32;  // DEST tile stride in sfpi rows

FORCE_INLINE sfpi::vFloat bits(uint32_t b) { return sfpi::vFloat(ckernel::sfpu::Converter::as_float(b)); }

struct Coeffs {
    uint32_t alpha[3], beta[3], c[3];
};

inline void write_read_face(const Coeffs* k) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat u = sfpi::dst_reg[0 * T];
        u = u + sfpi::dst_reg[1 * T];
        u = u + sfpi::dst_reg[2 * T];
        u = u + sfpi::dst_reg[3 * T];
        sfpi::vFloat x0 = sfpi::dst_reg[4 * T] * bits(k->alpha[0]) + u * bits(k->beta[0]);
        sfpi::vFloat x1 = sfpi::dst_reg[5 * T] * bits(k->alpha[1]) + u * bits(k->beta[1]);
        sfpi::vFloat x2 = sfpi::dst_reg[6 * T] * bits(k->alpha[2]) + u * bits(k->beta[2]);
        sfpi::dst_reg[4 * T] = x0;
        sfpi::dst_reg[5 * T] = x1;
        sfpi::dst_reg[6 * T] = x2;
        sfpi::vFloat a = x0 * bits(k->c[0]) + x1 * bits(k->c[1]);
        a = a + x2 * bits(k->c[2]);
        sfpi::dst_reg[7 * T] = a;
        sfpi::dst_reg[0 * T] = round_tf32(a * a);  // the stats matmul unpacks TF32
        sfpi::dst_reg++;
    }
}

inline void write_face(const Coeffs* k) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat u = sfpi::dst_reg[0 * T];
        u = u + sfpi::dst_reg[1 * T];
        u = u + sfpi::dst_reg[2 * T];
        u = u + sfpi::dst_reg[3 * T];
        sfpi::dst_reg[4 * T] = sfpi::dst_reg[4 * T] * bits(k->alpha[0]) + u * bits(k->beta[0]);
        sfpi::dst_reg[5 * T] = sfpi::dst_reg[5 * T] * bits(k->alpha[1]) + u * bits(k->beta[1]);
        sfpi::dst_reg[6 * T] = sfpi::dst_reg[6 * T] * bits(k->alpha[2]) + u * bits(k->beta[2]);
        sfpi::dst_reg++;
    }
}

inline void read_face(const Coeffs* k) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x0 = sfpi::dst_reg[0 * T];
        sfpi::vFloat x1 = sfpi::dst_reg[1 * T];
        sfpi::vFloat a = x0 * bits(k->c[0]) + x1 * bits(k->c[1]);
        a = a + sfpi::dst_reg[2 * T] * bits(k->c[2]);
        sfpi::dst_reg[3 * T] = a;
        sfpi::dst_reg[4 * T] = round_tf32(a * a);
        sfpi::dst_reg++;
    }
}

inline void scale2_face() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat r = sfpi::dst_reg[1 * T];
        sfpi::vFloat g = sfpi::dst_reg[2 * T];
        sfpi::dst_reg[0] = round_srcb(a * r * g);  // feeds matvecs at LoFi (sfpu_round.h)
        sfpi::dst_reg++;
    }
}

inline void rms_face(uint32_t inv_n, uint32_t eps) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0] * bits(inv_n) + bits(eps);
        sfpi::vFloat y = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(v);
        // one Newton step: the library rsqrt measured a +5e-4 bias in the norm's gain
        y = y * (1.5f - 0.5f * v * y * y);
        sfpi::dst_reg[0] = y;
        sfpi::dst_reg++;
    }
}

inline void hub_sfpu_init() { ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {}); }
// rms() needs the rsqrt constants (vConstIntPrgm0..): call right before it, after any other SFPU init.
inline void rms_init() { ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::rsqrt>(ckernel::sfpu::rsqrt_init<false>); }

inline void write_read(const Coeffs& k) { _llk_math_eltwise_unary_sfpu_params_(write_read_face, 0, VectorMode::RC, &k); }
inline void write(const Coeffs& k) { _llk_math_eltwise_unary_sfpu_params_(write_face, 0, VectorMode::RC, &k); }
inline void read(const Coeffs& k) { _llk_math_eltwise_unary_sfpu_params_(read_face, 0, VectorMode::RC, &k); }
inline void scale2() { _llk_math_eltwise_unary_sfpu_params_(scale2_face, 0, VectorMode::RC); }
inline void rms(uint32_t inv_n, uint32_t eps) {
    _llk_math_eltwise_unary_sfpu_params_(rms_face, 0, VectorMode::RC, inv_n, eps);
}

}  // namespace ncf_sfpu
