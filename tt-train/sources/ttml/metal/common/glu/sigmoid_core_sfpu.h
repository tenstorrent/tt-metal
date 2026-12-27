// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The exp and reciprocal that the gated-activation SFPU routines start from (swiglu_gate_bw_sfpu.h,
// swigluoai_fw_sfpu.h, swigluoai_gate_bw_sfpu.h). For a >= 0 and a scale c > 0:
//   es = exp(-c * a) * 2^64,   P = 1 / (1 + e),   N = e * P,   e = exp(-c * a)
// so s(c * a) = P and s(-c * a) = N for the sigmoid s, and es holds exp(-c * a) where e itself has left fp32.
//
// KERNEL-SIDE ONLY: include this from an SFPU routine's header.

#pragma once

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ttml::metal::sfpu {

// Loads the three constants of sigmoid_core that are neither BF16 nor FP16, which would take two loads each.
// `scale` is c.
sfpi_inline void sigmoid_core_init(const float scale) {
    sfpi::vConstFloatPrgm0 = scale * 1.4426950216293335f;  // c * log2(e)
    sfpi::vConstFloatPrgm1 = 0.00958237424492836f;         // the two highest coefficients of 2^r on [-0.5, 0.5]
    sfpi::vConstFloatPrgm2 = 0.05590646713972092f;
}

// es, P and N (see the top of this file) for `a` >= 0. Needs sigmoid_core_init() with the same scale.
sfpi_inline void sigmoid_core(sfpi::vFloat a, sfpi::vFloat& es, sfpi::vFloat& P, sfpi::vFloat& N) {
    using namespace sfpi;
    // es = exp(-c * a) * 2^64, from 2^t with t = -c * a / ln 2 split into an integer and a polynomial in the rest.
    {
        vFloat core_t = (-a) * vConstFloatPrgm0;  // c * log2(e); core_t <= 0
        v_if(core_t < -191.0f) {
            core_t = -191.0f;
        }
        v_endif;
        vFloat core_f = core_t + 12582912.0f;
        vFloat core_n = core_f - 12582912.0f;
        vInt core_k = as<vInt>(core_f) - 1262485504;
        vFloat core_r = core_t - core_n;
        vFloat core = vConstFloatPrgm1 * core_r + vConstFloatPrgm2;
        core = core * core_r + 0.24024108052253723f;
        core = core * core_r + 0.6931241750717163f;
        core = core * core_r + 1.0f;
        vInt core_e = exexp(core, ExponentMode::Biased) + core_k + 64;
        v_if(core_e <= 0) {
            core = 0.0f;
        }
        v_else {
            core = setexp(core, core_e);
        }
        v_endif;
        es = core;
    }
    // P = 1 / (1 + e) for 1 + e in [1, 2]. Blackhole: the hardware's 7-bit reciprocal and two Newton steps, an error of
    // about 2^-28. Wormhole has no reciprocal instruction: the best linear estimate on [1, 2], within 1/17, and three
    // Newton steps, an error of about 2^-32 before fp32 rounding.
    {
        vFloat e = es * 5.421010862427522e-20f;
        vFloat denominator = e + 1.0f;
#ifdef ARCH_WORMHOLE
        P = denominator * -0.47058823529411764f + 1.411764705882353f;  // -8/17, 24/17
        P = P * (-denominator * P + 2.0f);
#else
        P = approx_recip(denominator);
#endif
        P = P * (-denominator * P + 2.0f);
        P = P * (-denominator * P + 2.0f);
        N = e * P;
    }
}

}  // namespace ttml::metal::sfpu

#endif  // TRISC_MATH
