// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "cmath_common.h"

namespace ckernel::sfpu {

// This is a modified version of "Fast Calculation of Cube and Inverse Cube
// Roots Using a Magic Constant and Its Implementation on Microcontrollers" by
// Moroz et al. <https://doi.org/10.3390/en14041058>

// First guess y, used by both bodies. Paper wants i = 0x548c2b4b - i/3.
// Due to lack of integer division and lack of fp32 to u32 cast, we
// compute this using two instructions: SFPMAD and SFPSHFT.
//
// First, we compute (0x548c2b4b - i/3) in fp32, but we also need to
// add 2^23 to shift the result into the mantissa bits for extraction
// as integer.  This only works if (0x548c2b4b - i/3)*k < 2^23, so we
// divide everything by 2^8:
//
// f = (0x548c2b4b - i * 1.0/3.0) / 256.0 + 2^23
//   = (0x548c2b4b/256.0 - i * 1.0/3.0/256.0) + 2^23
//
// Then a left shift by 8 restores the integer result.
constexpr int CBRT_SCALE_LOG2 = 8;

// 16-bit Dest: two Dest rows a pass, interleaved statement by statement so that no SFPMAD result is
// read by the very next instruction. d is computed as (x*y)*y to fit the eight LRegs.
template <int ITERATIONS>
inline void _calculate_cube_root_bf16_(const sfpi::vFloat negative_third_256, const sfpi::vFloat magic) {
#pragma GCC unroll 4
    for (int i = 0; i < ITERATIONS / 2; i++) {
        sfpi::vFloat a0 = sfpi::dst_reg[0];
        sfpi::vFloat a1 = sfpi::dst_reg[1];
        sfpi::vFloat x0 = sfpi::abs(a0);
        sfpi::vFloat x1 = sfpi::abs(a1);
        sfpi::vFloat y0 = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(x0), sfpi::RoundMode::Nearest);
        sfpi::vFloat y1 = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(x1), sfpi::RoundMode::Nearest);
        y0 = y0 * negative_third_256 + magic;
        y1 = y1 * negative_third_256 + magic;
        y0 = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(y0) << CBRT_SCALE_LOG2);
        y1 = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(y1) << CBRT_SCALE_LOG2);
        sfpi::vFloat d0 = x0 * y0;
        sfpi::vFloat d1 = x1 * y1;
        d0 = d0 * y0;
        d1 = d1 * y1;
        sfpi::vFloat c0 = d0 * y0;
        sfpi::vFloat c1 = d1 * y1;
        d0 = sfpi::copysgn(d0, a0);
        d1 = sfpi::copysgn(d1, a1);
        sfpi::vFloat t0 = sfpi::vConstFloatPrgm2 * c0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat t1 = sfpi::vConstFloatPrgm2 * c1 + sfpi::vConstFloatPrgm1;
        t0 = t0 * c0 + sfpi::vConstFloatPrgm0;
        t1 = t1 * c1 + sfpi::vConstFloatPrgm0;
        t0 = t0 * t0;
        t1 = t1 * t1;
        y0 = d0 * t0;
        y1 = d1 * t1;
        y0 = sfpi::convert<sfpi::vFloat16b>(y0, sfpi::RoundMode::Nearest);
        y1 = sfpi::convert<sfpi::vFloat16b>(y1, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = y0;
        sfpi::dst_reg[1] = y1;
        sfpi::dst_reg += 2;
    }
}

// 32-bit Dest: two Dest rows a pass, interleaved the same way, in the original operation order.
// To keep three live registers a row, |a| is read back from Dest for the second step and a once more
// for the sign, which is applied before the last multiply.
template <int ITERATIONS>
inline void _calculate_cube_root_fp32_(const sfpi::vFloat negative_third_256, const sfpi::vFloat magic) {
#pragma GCC unroll 2
    for (int i = 0; i < ITERATIONS / 2; i++) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        x0 = sfpi::abs(x0);
        x1 = sfpi::abs(x1);
        sfpi::vFloat y0 = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(x0), sfpi::RoundMode::Nearest);
        sfpi::vFloat y1 = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(x1), sfpi::RoundMode::Nearest);
        y0 = y0 * negative_third_256 + magic;
        y1 = y1 * negative_third_256 + magic;
        y0 = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(y0) << CBRT_SCALE_LOG2);
        y1 = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(y1) << CBRT_SCALE_LOG2);
        sfpi::vFloat t0 = y0 * y0;
        sfpi::vFloat t1 = y1 * y1;
        x0 = x0 * y0;
        x1 = x1 * y1;
        x0 = x0 * t0;
        x1 = x1 * t1;
        t0 = sfpi::vConstFloatPrgm2 * x0 + sfpi::vConstFloatPrgm1;
        t1 = sfpi::vConstFloatPrgm2 * x1 + sfpi::vConstFloatPrgm1;
        t0 = t0 * x0 + sfpi::vConstFloatPrgm0;
        t1 = t1 * x1 + sfpi::vConstFloatPrgm0;
        y0 = y0 * t0;
        y1 = y1 * t1;
        x0 = sfpi::dst_reg[0];
        x1 = sfpi::dst_reg[1];
        x0 = sfpi::abs(x0);
        x1 = sfpi::abs(x1);
        t0 = y0 * y0;
        t1 = y1 * y1;
        x0 = x0 * t0;
        x1 = x1 * t1;
        y0 = x0 * y0 - 1.0f;
        y1 = x1 * y1 - 1.0f;
        // One copy of -1/3 a row: the SFPMAD after a single SFPDIVP2 would wait for its result.
        t0 = sfpi::addexp(negative_third_256, CBRT_SCALE_LOG2);
        t1 = sfpi::addexp(negative_third_256, CBRT_SCALE_LOG2);
        y0 = y0 * t0 + 1.0f;
        y1 = y1 * t1 + 1.0f;
        y0 = y0 * y0;
        y1 = y1 * y1;
        t0 = sfpi::dst_reg[0];
        t1 = sfpi::dst_reg[1];
        x0 = sfpi::copysgn(x0, t0);
        x1 = sfpi::copysgn(x1, t1);
        y0 = x0 * y0;
        y1 = x1 * y1;
        sfpi::dst_reg[0] = y0;
        sfpi::dst_reg[1] = y1;
        sfpi::dst_reg += 2;
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_cube_root() {
    static_assert(ITERATIONS % 2 == 0, "calculate_cube_root processes two Dest rows per pass");
    sfpi::vFloat negative_third_256 = -0x1.555556p-10f;

    // Magic constant 0x548c2b4b / 256 + 2^23
    sfpi::vFloat magic = 1418472267.0f / 256.0f + 8388608.0f;

    if constexpr (is_fp32_dest_acc_en) {
        _calculate_cube_root_fp32_<ITERATIONS>(negative_third_256, magic);
    } else {
        _calculate_cube_root_bf16_<ITERATIONS>(negative_third_256, magic);
    }
}

template <bool APPROXIMATION_MODE>
inline void cube_root_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    sfpi::vConstFloatPrgm0 = 0x1.c09806p0f;
    sfpi::vConstFloatPrgm1 = -0x1.403e6cp0f;
    sfpi::vConstFloatPrgm2 = 0x1.04cdb2p-1f;
}

}  // namespace ckernel::sfpu
