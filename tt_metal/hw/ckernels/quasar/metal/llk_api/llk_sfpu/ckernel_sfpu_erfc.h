// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// erfc on |x| clamped to [0, 5], no division; erfc(-x) = 2 - erfc(x):
//   |x| <= 1.400390625: 1 + |x| * p(x^2), degree-9 odd minimax polynomial
//   |x| >  1.400390625: exp(T0 + T1 |x| + T2 x^2), a quadratic fit to ln(erfc), via the HW-LUT approx_exp;
//                       relative error up to 0.07 on (4, 5]
// Max abs error vs fp64 on ttsim: 8.6e-5 (fp32 Dest), 7.8e-3 (bf16 Dest).

// 1.4 rounded to fp16a (one SFPLOADI); no bf16 input lies in (1.4, 1.400390625].
constexpr float ERFC_SPLIT = 1.400390625f;
constexpr float ERFC_CLAMP = 5.0f;

// erfc(x) ≈ 1 + x * (C0 + x^2 * (C1 + x^2 * (C2 + x^2 * (C3 + x^2 * C4)))) on [0, 1.4], minimax (abs err 1.4e-5)
constexpr float ERFC_C0 = -1.1282635971e+00f;  // Prgm0
constexpr float ERFC_C1 = 3.7488241471e-01f;  // Prgm1
constexpr float ERFC_C2 = -1.0904690140e-01f;  // Prgm2
constexpr float ERFC_C3 = 2.2003208524e-02f;  // LReg
constexpr float ERFC_C4 = -2.2685629000e-03f;  // LReg

// exp(T0 + T1 * x + T2 * x^2) ≈ erfc(x) on [1.4, 5]; T1 on the fp16a grid, T0 and T2 fit for the least max abs error
constexpr float ERFC_T0 = -2.4005551e-01f;  // literal
constexpr float ERFC_T1 = -6.8896484375e-01f;  // fp16a
constexpr float ERFC_T2 = -9.3794963e-01f;   // LReg

// Whether BF16 DEST runs the generated erfc kernel as one call over the whole tile.
inline constexpr bool erfc_bf16_whole_tile = false;

// Prgm0..2 = C0, C1, C2 (erfc_init); C3, C4, T2 stay in LRegs across the unrolled loop. T0 is a literal:
// erfc_init leaves vConstFloatPrgm3 (LREG11, the -1 that compares lower to) alone.
template <int ITERATIONS = 8, bool is_fp32_dest_acc_en = true>
inline void calculate_erfc() {
    const sfpi::vFloat c3 = ERFC_C3;
    const sfpi::vFloat c4 = ERFC_C4;
    const sfpi::vFloat t2 = ERFC_T2;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        // Clamp |x| to 5.0 before evaluation (avoids extrapolation)
        sfpi::vFloat ax = sfpi::min(sfpi::abs(x), ERFC_CLAMP);
        sfpi::vFloat x2 = ax * ax;
        sfpi::vFloat t = t2 * ax + ERFC_T1;
        sfpi::vFloat p = c4 * x2 + c3;
        t = t * ax + ERFC_T0;
        p = p * x2 + sfpi::vConstFloatPrgm2;
        p = p * x2 + sfpi::vConstFloatPrgm1;
        p = p * x2 + sfpi::vConstFloatPrgm0;
        sfpi::vFloat r = ax * p + 1.0f;
        // Strict > (a float >= is unreliable at the boundary on Quasar, issue #50208); the polynomial
        // is accurate at the split point itself.
        v_if(ax > ERFC_SPLIT) { r = sfpi::approx_exp(t); }
        v_endif;
        // erfc(-x) = 2 - erfc(x)
        // x is re-read from Dest: holding it leaves no LReg for the T0 literal.
        x = sfpi::dst_reg[0];
        v_if(x < 0.0f) { r = 2.0f - r; }
        v_endif;
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
void erfc_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    sfpi::vConstFloatPrgm0 = ERFC_C0;
    sfpi::vConstFloatPrgm1 = ERFC_C1;
    sfpi::vConstFloatPrgm2 = ERFC_C2;
}

}  // namespace ckernel::sfpu
