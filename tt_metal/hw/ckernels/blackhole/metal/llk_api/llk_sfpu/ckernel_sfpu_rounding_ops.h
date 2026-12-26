// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <climits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_isinf_isnan.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// #41922: CONSTRUCTION ZONE
// Implemented:Standard calling API, old bodies
// ToDo: use sfpi API

// _trunc_body_ reads the constant 23 from LReg3 and never writes it. The per-row loops in this
// file load it once per call (_load_trunc_k23_) and instantiate the bodies with LOAD_K23 = false.
// The compiler does not see that load, so this is correct only while sfpi allocates no LReg3 inside
// those loops: the math ELF must have no LReg3 write in them other than the hoisted SFPLOADI. Callers
// that wrap the bodies in their own sfpi code (rdiv, fmod, remainder) keep the default and load it
// per element.
sfpi_inline void _load_trunc_k23_() { TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_SHORT, 23); }

// compute truncate to zero
template <bool LOAD_K23 = true>
sfpi_inline sfpi::vFloat _trunc_body_(sfpi::vFloat val) {
    sfpi::l_reg[sfpi::LRegs::LReg0] = val;
    if constexpr (LOAD_K23) {
        // set L3=23.  TODO: this could be stored in a constant register, but use by rdiv prevents this for now.
        _load_trunc_k23_();
    }
    // mask = 0x8000_0000
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0x8000);
    // disable lanes where exp < 0
    TTI_SFPEXEXP(
        0, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPEXEXP_MOD1_SET_CC_SGN_EXP | sfpi::SFPEXEXP_MOD1_SET_CC_COMP_EXP);
    // mask = 0xffff_ffff
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_SHORT, 0xffff);
    // exp = 23 - exp
    TTI_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_GTE0);
    // mask <<= exp
    TTI_SFPSHFT2(p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
    // reset lanes
    TTI_SFPENCC(0, 0, 0, 0);
    // apply mask
    TTI_SFPAND(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);

    sfpi::l_reg[sfpi::LRegs::LReg2].in_use();
    sfpi::l_reg[sfpi::LRegs::LReg3].in_use();

    return sfpi::l_reg[sfpi::LRegs::LReg1];
}

// compute floor
template <bool LOAD_K23 = true>
sfpi_inline sfpi::vFloat _floor_body_(sfpi::vFloat val) {
    sfpi::l_reg[sfpi::LRegs::LReg1] = _trunc_body_<LOAD_K23>(val);
    // if v>u, set v=v-1.
    TTI_SFPGT(0, p_sfpu::LREG0, p_sfpu::LREG1, 1);  // SFPGT_MOD1_SET_CC
    TTI_SFPMAD(p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LCONST_neg1, p_sfpu::LREG1, 0);
    TTI_SFPENCC(0, 0, 0, 0);

    return sfpi::l_reg[sfpi::LRegs::LReg1];
}

// computes ceil
template <bool LOAD_K23 = true>
sfpi_inline sfpi::vFloat _ceil_body_(sfpi::vFloat val) {
    sfpi::l_reg[sfpi::LRegs::LReg1] = _trunc_body_<LOAD_K23>(val);
    // if v<u, set v=v+1.
    TTI_SFPGT(0, p_sfpu::LREG1, p_sfpu::LREG0, 1);  // SFPGT_MOD1_SET_CC
    TTI_SFPMAD(p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
    TTI_SFPENCC(0, 0, 0, 0);

    return sfpi::l_reg[sfpi::LRegs::LReg1];
}

inline constexpr std::array<float, 84> PRECOMPUTED_POW10_TABLE = {
    1e-45F, 1e-44F, 1e-43F, 1e-42F, 1e-41F, 1e-40F, 1e-39F, 1e-38F, 1e-37F, 1e-36F, 1e-35F, 1e-34F, 1e-33F, 1e-32F,
    1e-31F, 1e-30F, 1e-29F, 1e-28F, 1e-27F, 1e-26F, 1e-25F, 1e-24F, 1e-23F, 1e-22F, 1e-21F, 1e-20F, 1e-19F, 1e-18F,
    1e-17F, 1e-16F, 1e-15F, 1e-14F, 1e-13F, 1e-12F, 1e-11F, 1e-10F, 1e-9F,  1e-8F,  1e-7F,  1e-6F,  1e-5F,  1e-4F,
    1e-3F,  1e-2F,  1e-1F,  1e0F,   1e1F,   1e2F,   1e3F,   1e4F,   1e5F,   1e6F,   1e7F,   1e8F,   1e9F,   1e10F,
    1e11F,  1e12F,  1e13F,  1e14F,  1e15F,  1e16F,  1e17F,  1e18F,  1e19F,  1e20F,  1e21F,  1e22F,  1e23F,  1e24F,
    1e25F,  1e26F,  1e27F,  1e28F,  1e29F,  1e30F,  1e31F,  1e32F,  1e33F,  1e34F,  1e35F,  1e36F,  1e37F,  1e38F,
};

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_floor_() {
    _load_trunc_k23_();
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = _floor_body_<false /*LOAD_K23*/>(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_ceil_() {
    _load_trunc_k23_();
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = _ceil_body_<false /*LOAD_K23*/>(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_trunc_() {
    _load_trunc_k23_();
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = _trunc_body_<false /*LOAD_K23*/>(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_frac_() {
    _load_trunc_k23_();
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = x - _trunc_body_<false /*LOAD_K23*/>(x);
        sfpi::dst_reg++;
    }
}

// Constants of the round-to-nearest-even used by _round_even_ and _round_even_pair_.
// 2**23: for all 0 ≤ x < 2**23, x + 2**23 shifts out the fractional part with round-to-nearest-even, and
// subtracting 2**23 again restores the exponent.
constexpr float ROUND_EVEN_SHIFT = 0x1.p23f;
// Width of the fp32 mantissa: a value with an exponent of 23 or more (|x| ≥ 2**23) has no fractional part and is
// left as it is.
constexpr int ROUND_EVEN_INTEGER_EXP = 23;

sfpi_inline sfpi::vFloat _round_even_(sfpi::vFloat v) {
    // Create a temporary copy tmp = abs(v).
    sfpi::vFloat tmp = sfpi::setsgn(v, 0);
    // Shift out the fractional part (see ROUND_EVEN_SHIFT).
    tmp += ROUND_EVEN_SHIFT;
    // Hide SFPNOP; extract exponent.
    sfpi::vInt exp = sfpi::exexp(v);
    // Restore the exponent.
    tmp += -ROUND_EVEN_SHIFT;
    // Hide SFPNOP; check exponent.  If x ≥ 2**23, then there is no fractional part.
    v_if(exp < ROUND_EVEN_INTEGER_EXP) {
        // v.{Exp,Man}=tmp.{Exp,Man}; retaining original sign.
        v = sfpi::copysgn(tmp, v);
    }
    v_endif;
    return v;
}

// _round_even_ on two rows at once. Each multiply-add step of one row is followed by the same step of the other
// row, so no step waits a cycle for the result of the step in front of it. The steps and their constants are those
// of _round_even_: |v| + 2**23 - 2**23, kept (with the sign of v) where |v| < 2**23.
sfpi_inline void _round_even_pair_(sfpi::vFloat& v0, sfpi::vFloat& v1) {
    sfpi::vFloat tmp0 = sfpi::setsgn(v0, 0);
    sfpi::vFloat tmp1 = sfpi::setsgn(v1, 0);
    tmp0 += ROUND_EVEN_SHIFT;
    tmp1 += ROUND_EVEN_SHIFT;
    tmp0 += -ROUND_EVEN_SHIFT;
    tmp1 += -ROUND_EVEN_SHIFT;
    {
        sfpi::vInt exp = sfpi::exexp(v0);
        v_if(exp < ROUND_EVEN_INTEGER_EXP) { v0 = sfpi::copysgn(tmp0, v0); }
        v_endif;
    }
    {
        sfpi::vInt exp = sfpi::exexp(v1);
        v_if(exp < ROUND_EVEN_INTEGER_EXP) { v1 = sfpi::copysgn(tmp1, v1); }
        v_endif;
    }
}

template <bool APPROXIMATE, int ITERATIONS = 8>
void _calculate_round_(const int decimals) {
    const auto exp10i = [](int n) {
        if (n > 38)  // 38 is max decimal places float32 can store for positive values
        {
            return 1.0F / 0.0F;
        }

        if (n < -45)  // 45 is max decimal places float32 can store for negative values
        {
            return 0.0F;
        }

        return PRECOMPUTED_POW10_TABLE[n + 45];
    };

    const sfpi::vFloat coeff = exp10i(decimals);
    const sfpi::vFloat inverse = exp10i(-decimals);

    // Two rows per iteration, the steps of the two rows alternating; the stores step Dest through ADDR_MOD_6, so
    // there is no INCRWC.
    for (int d = 0; d + 1 < ITERATIONS; d += 2) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[1];
        v0 = v0 * coeff;
        v1 = v1 * coeff;
        _round_even_pair_(v0, v1);
        v0 = inverse * v0;
        v1 = inverse * v1;
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = v0;
        // The store above has moved Dest to the second row of the pair.
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = v1;
    }
    if constexpr (ITERATIONS % 2 != 0) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vFloat result = inverse * _round_even_(v * coeff);
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = result;
    }
}

// Performs stochastic rounding of values in DST from fp32 to fp16b format.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_stochastic_round_() {
#pragma GCC unroll ITERATIONS
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        x = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::NearestStochastic);
        sfpi::dst_reg[0] = x;
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
