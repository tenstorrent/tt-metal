// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "api/compute/compute_kernel_api.h"
#ifdef TRISC_PACK
#include "ckernel_sfpu_tanh.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
// sigmoid(x) = 1/2 + 1/2 tanh(x / 2) by the bf16 tanh polynomial (ckernel_sfpu_tanh.h) with its coefficients rescaled
// to |x|: within a bf16 step of 1/2, a third of the instructions of the exponential and reciprocal.
template <int ITERATIONS>
inline void sigmoid_polynomial() {
    sfpi::vFloat c1 = TANH_POLY_C1 / 4, half = 0.5f;
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat a0 = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[0])), a1 = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[1]));
        sfpi::vFloat r0 = sfpi::vConstFloatPrgm0 * a0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat r1 = sfpi::vConstFloatPrgm0 * a1 + sfpi::vConstFloatPrgm1;
        r0 = r0 * a0 + sfpi::vConstFloatPrgm2;
        r1 = r1 * a1 + sfpi::vConstFloatPrgm2;
        {
            sfpi::vFloat c3 = TANH_POLY_C3 / 16;
            r0 = r0 * a0 + c3;
            r1 = r1 * a1 + c3;
        }
        {
            sfpi::vFloat c2 = TANH_POLY_C2 / 8;
            r0 = r0 * a0 + c2;
            r1 = r1 * a1 + c2;
        }
        r0 = r0 * a0 + c1;
        r1 = r1 * a1 + c1;
        r0 = r0 * a0;
        r1 = r1 * a1;
        r0 = sfpi::min(r0, half);
        r1 = sfpi::min(r1, half);
        sfpi::dst_reg[0] = sfpi::copysgn(r0, sfpi::vFloat(sfpi::dst_reg[0])) + half;
        sfpi::dst_reg[1] = sfpi::copysgn(r1, sfpi::vFloat(sfpi::dst_reg[1])) + half;
        sfpi::dst_reg += 2;
    }
}
template <int UNUSED>
inline void sigmoid_polynomial_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = 5.876733921468257904052734375e-3f / 128;  // tanh_init's
    sfpi::vConstFloatPrgm1 = -6.6649019718170166015625e-2f / 64;
    sfpi::vConstFloatPrgm2 = 0.281917631626129150390625f / 32;
}
template <int ITERATIONS>
inline void twice() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = sfpi::vFloat(sfpi::dst_reg[0]) * 2.0f;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
