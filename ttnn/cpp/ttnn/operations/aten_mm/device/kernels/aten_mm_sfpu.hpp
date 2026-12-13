// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// aten_mm's epilogue gelu: aten_unary's bfloat16 body (aten_unary_sfpu.hpp, aten_unary_gelu_bf16), run by the packer
// thread on the output's fp32 DEST tiles before their single rounding to bfloat16.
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

}  // namespace ckernel::sfpu
#endif

namespace aten_mm {

// Packer-thread init of the gelu body (its constants), once at boot.
ALWI void gelu_bf16_init_pack() {
    PACK((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::gelu>(::ckernel::sfpu::aten_mm_gelu_bf16_init)));
}

// The gelu body over DEST tiles [0, num_tiles) from the packer thread, in place of tile_regs_wait():
// compute_kernel_lib::apply_activation_from_pack's sequence (math -> pack semaphore wait, the packer's DEST offset for
// the SFPU, the tiles, an SFPU stall before the pack) with this body.
FORCE_INLINE void gelu_bf16_from_pack(uint32_t num_tiles) {
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    for (uint32_t i = 0; i < num_tiles; i++) {
        PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, aten_mm_gelu_bf16, (8), i, VectorMode::RC)));
    }
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
}

}  // namespace aten_mm
