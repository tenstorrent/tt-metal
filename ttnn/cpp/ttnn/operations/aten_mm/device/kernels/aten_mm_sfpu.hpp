// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// aten_mm's epilogue gelu, run by the packer thread on the output's fp32 DEST tiles before their single rounding to
// bfloat16: a polynomial body by default (aten_mm_gelu_poly, below); with ATEN_MM_GELU_POLY=0 aten_unary's bfloat16
// body (aten_unary_sfpu.hpp, aten_unary_gelu_bf16):
//   gelu(x) = relu(x) - |x| Phi(-|x|),  Phi(-z) = exp(-z^2 / 2) h(z),  h(z) = erfcx(z / sqrt 2) / 2
// h is a cubic in t = 1 / (1 + A z) (A = 0.400390625; t by SFPARECIP and one Newton step, its sign folded into the
// coefficients: s = -t), 1.1e-3 relative; exp(-z^2 / 2) is the 21f exp of the LLK's piecewise gelu tail. z is clamped
// to 6 (gelu(6) is 6 in bfloat16). H = exp(.) h is snapped to torch's 2^-25 grid. x <= -5.5625 (torch's gelu is 0 from
// there down) gives x * 0. Within 1 bfloat16 ULP of torch's erf form for x > -4.4, at fewer SFPU instructions per row
// than the LLK's bfloat16 piecewise CDF (calculate_gelu<false, false>), which the pack-thread SFPU's cost follows: it
// does not overlap the matmul. No rounding here: the packer rounds DEST to bfloat16 (nearest even).
//
// Raw sfpi (helper bypassed: compute_kernel_lib::apply_activation_from_pack reaches only the LLK's bodies through
// KernelActivation; this body is aten_unary's, which lives in that op's kernels).

#include "api/compute/common_globals.h"
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "ckernel_sfpu_gelu.h"  // sfpi, _float_to_int32_for_exp_21f_, PolynomialEvaluator
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {

constexpr float ATEN_MM_GELU_A = 0.400390625f;    // bfloat16-exact
constexpr uint32_t ATEN_MM_GELU_K0 = 0xBBD0C7D5;  // -h's cubic in s = -t: K0 + K1 s + K2 s^2 + K3 s^3
constexpr uint32_t ATEN_MM_GELU_K1 = 0x3DF23B86;
constexpr uint32_t ATEN_MM_GELU_K2 = 0xBE6DE98B;
constexpr float ATEN_MM_GELU_K3 = 0.1435546875f;  // bfloat16-exact
constexpr float ATEN_MM_GELU_SAT = -5.5625f;      // bfloat16-exact: torch's gelu is 0 from here down

inline void aten_mm_gelu_bf16_init() {
    sfpi::vConstIntPrgm0 = static_cast<int>(ATEN_MM_GELU_K0);
    sfpi::vConstIntPrgm1 = static_cast<int>(ATEN_MM_GELU_K1);
    sfpi::vConstIntPrgm2 = static_cast<int>(ATEN_MM_GELU_K2);
}

template <int ITERATIONS = 8>
inline void aten_mm_gelu_bf16() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat z = sfpi::abs(x);
        sfpi::vFloat zc = sfpi::min(z, 6.0f);
        sfpi::vFloat den = zc * ATEN_MM_GELU_A + 1.0f;
        sfpi::vFloat t = sfpi::approx_recip(den);
        sfpi::vFloat s = t * (den * t - 2.0f);  // -(1 / den), one Newton step
        sfpi::vFloat p = s * ATEN_MM_GELU_K3 + sfpi::vConstFloatPrgm2;
        p = p * s + sfpi::vConstFloatPrgm1;
        p = p * s + sfpi::vConstFloatPrgm0;  // -h(zc)
        sfpi::vFloat q = zc * zc;
        constexpr float NEG_HALF_ONE_LN2 = -0.72134752044f;  // -0.5 / ln 2
        sfpi::vFloat xlog2 = q * NEG_HALF_ONE_LN2 + 127.0f;
        sfpi::vInt zi = _float_to_int32_for_exp_21f_(xlog2);
        sfpi::vInt ep = sfpi::exexp(sfpi::as<sfpi::vFloat>(zi), sfpi::ExponentMode::Biased);
        sfpi::vMag fp = sfpi::exman(sfpi::as<sfpi::vFloat>(zi));
        sfpi::vFloat fr = sfpi::convert<sfpi::vFloat>(fp, sfpi::RoundMode::Nearest);
        fr = PolynomialEvaluator::eval(fr, 1.0017248f, 7.839635491371155e-08f, 4.791750143340323e-15f);
        sfpi::vFloat e = sfpi::setexp(fr, ep);
        sfpi::vFloat h = e * p;     // -Phi(-zc)
        h = (h - 0.375f) + 0.375f;  // torch's 2^-25 grid
        sfpi::vFloat r = (x + z) * 0.5f + zc * h;
        v_if(x <= ATEN_MM_GELU_SAT) { r = x * 0.0f; }
        v_endif;
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}

// The polynomial gelu (the default; ATEN_MM_GELU_POLY=0 keeps the exact body above, a compile-time define of this
// header, not an environment variable): gelu(x) = x / 2 + |x| t, t = zc P(zc^2), zc = min(|x|, 4), P of degree 6 in
// u = x^2 fitting erf(x / sqrt 2) / 2 on [0, 4] for the least gelu error (iteratively reweighted least squares,
// float32 coefficients, the three lowest in the programmable constants) with 4 P(16) = 1/2 exactly in float32 (the
// constant term nudged to it; separate or fused multiply-adds alike). So |x| >= 4 gives t = 1/2 exactly: relu(x) (0
// at and below -4, x at and above 4; torch's gelu is within 1.27e-4 of that there).
// Against torch's erf form (float64) at most 1.97e-4 off anywhere (on [-4, -2.5] too); after the bfloat16 rounding its
// relative RMS error on [-6, 6] is 6.75e-4, the erf form's own rounding 6.73e-4. (The first fit, unconstrained, had
// 4 P(16) = 0.500215: +2.15e-4 |x| for x < -4 where gelu is ~0, +0.0137 at -64, and 9.9e-4 off on [-4, -2.5].)
// It gives up the exact body's one-ULP agreement for fewer SFPU instructions per row: the epilogue's gelu cost (aten_mm
// with gelu against without, HiFi3 / HiFi2) on BGE-M3's [4096, 1024] -> 4096 32.7 -> 11.1 / 90.0 -> 11.2 us,
// ViT-Base's [10, 197, 768] -> 3072 32.2 -> 5.4 / 44.3 -> 7.3, Whisper's encoder [1500, 1280] -> 5120 88.5 -> 43.7 /
// 79.5 -> 32.1 (the first fit; the refit has the same instructions).
#ifndef ATEN_MM_GELU_POLY
#define ATEN_MM_GELU_POLY 1
#endif
constexpr float ATEN_MM_GP_C = 4.0f;
constexpr float ATEN_MM_GP_K[7] = {3.978745937e-01f, -6.455101073e-02f, 8.759543300e-03f, -8.109771879e-04f,
                                   4.761416130e-05f, -1.580443381e-06f, 2.241339203e-08f};
constexpr int ATEN_MM_GP_N = static_cast<int>(sizeof(ATEN_MM_GP_K) / sizeof(float)) - 1;

inline void aten_mm_gelu_poly_init() {
    sfpi::vConstFloatPrgm0 = ATEN_MM_GP_K[0];
    sfpi::vConstFloatPrgm1 = ATEN_MM_GP_K[1];
    sfpi::vConstFloatPrgm2 = ATEN_MM_GP_K[2];
}

template <int ITERATIONS = 8>
inline void aten_mm_gelu_poly() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat z = sfpi::abs(x);
        sfpi::vFloat zc = sfpi::min(z, ATEN_MM_GP_C);
        sfpi::vFloat u = zc * zc;
        sfpi::vFloat p = u * ATEN_MM_GP_K[ATEN_MM_GP_N] + ATEN_MM_GP_K[ATEN_MM_GP_N - 1];
#pragma GCC unroll 8
        for (int k = ATEN_MM_GP_N - 2; k >= 3; k--) {
            p = p * u + ATEN_MM_GP_K[k];
        }
        p = p * u + sfpi::vConstFloatPrgm2;
        p = p * u + sfpi::vConstFloatPrgm1;
        p = p * u + sfpi::vConstFloatPrgm0;
        sfpi::vFloat t = zc * p;  // exactly 1/2 from |x| = 4 on: relu(x)
        sfpi::dst_reg[0] = x * 0.5f + z * t;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

namespace aten_mm {

// Packer-thread init of the gelu body (its constants), once at boot.
ALWI void gelu_bf16_init_pack() {
#if ATEN_MM_GELU_POLY
    PACK((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::gelu>(::ckernel::sfpu::aten_mm_gelu_poly_init)));
#else
    PACK((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::gelu>(::ckernel::sfpu::aten_mm_gelu_bf16_init)));
#endif
}

// The gelu body over DEST tiles [0, num_tiles) from the packer thread, in place of tile_regs_wait():
// compute_kernel_lib::apply_activation_from_pack's sequence (math -> pack semaphore wait, the packer's DEST offset for
// the SFPU, the tiles, an SFPU stall before the pack) with this body.
FORCE_INLINE void gelu_bf16_from_pack(uint32_t num_tiles) {
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    for (uint32_t i = 0; i < num_tiles; i++) {
#if ATEN_MM_GELU_POLY
        PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, aten_mm_gelu_poly, (8), i, VectorMode::RC)));
#else
        PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, aten_mm_gelu_bf16, (8), i, VectorMode::RC)));
#endif
    }
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
}

}  // namespace aten_mm
