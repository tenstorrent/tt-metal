// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_log.h"

#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// erfinv(x) = x * p(u), u = ln(1 - x^2), after Giles, "Approximating the erfinv function" (GPU
// Computing Gems, 2010): a polynomial in u with one break at u = ERFINV_TAIL_BREAK_U = -7, so the
// central polynomial covers every bf16 and fp16 input (u >= -6.94) and the tail only fp32 inputs,
// where u reaches -15.9. Both are evaluated for every lane and selected.
//
// The tail is a polynomial in u itself, so no square root is needed.
// Exact-arithmetic relative error: 5.7e-6 on the central and 1.3e-5 on the tail polynomial. The
// ln(1 - x^2) argument uses the log's bf16 polynomial: its 8.9e-4 absolute error in u bounds the
// result at 2.3e-4 relative. The argument is formed as (1 - x) * (1 + x): the factor that goes to zero
// near |x| = 1 is exact, which keeps the tail accurate there.
//
// Evaluated in u rather than -u: the negation is free (odd coefficients change sign) and the
// log's result feeds the polynomial directly. x = +/-1 gives u = -inf and a -inf tail polynomial
// (negative leading coefficient), so p * x is -/+inf; |x| > 1 gives a NaN log and a NaN result.
// The caller multiplies by x and copies its sign: that makes erfinv(+/-1) = +/-inf, and it keeps
// the sign of a -0.0 input (SFPMUL returns +0 for it) and of a NaN product, which follows the
// operands' signs through the chain.
//
// Returns p(u) = erfinv(x) / x, not erfinv(x).
// Central/tail break in u = ln(1 - x^2).
constexpr float ERFINV_TAIL_BREAK_U = -7.0f;

template <bool APPROXIMATION_MODE>
sfpi_inline sfpi::vFloat calculate_erfinv_body(sfpi::vFloat x) {
    sfpi::vFloat u = calculate_log_body<false, false, false>((1.0f - x) * (1.0f + x), 0);

    // Central polynomial, u in [ERFINV_TAIL_BREAK_U, 0], degree 7.
    sfpi::vFloat p = -0x1.3p-22f;
    p = p * u + -0x1.0ap-17f;
    p = p * u + -0x1.47cp-14f;
    p = p * u + -0x1.6b4p-13f;
    p = p * u + 0x1.3p-9f;
    p = p * u + 0x1.7b4fap-7f;
    p = p * u + -0x1.db1b3ap-3f;
    p = p * u + 0x1.c5c02p-1f;

    // Tail polynomial, u in [-16, ERFINV_TAIL_BREAK_U], degree 4.
    sfpi::vFloat t = -0x1.aep-18f;
    t = t * u + -0x1.c24p-12f;
    t = t * u + -0x1.a58p-7f;
    t = t * u + -0x1.405c58p-2f;
    t = t * u + 0x1.93939cp-1f;

    v_if(u < ERFINV_TAIL_BREAK_U) { p = t; }
    v_endif;

    return p;
}

template <bool APPROXIMATION_MODE>
inline void calculate_erfinv() {
    constexpr int ITERATIONS = 8;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat p = calculate_erfinv_body<false>(sfpi::dst_reg[0]);
        // x is reloaded rather than kept live across the log, which needs every LREG.
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = sfpi::copysgn(p * x, x);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
void erfinv_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    log_init<false, false, false>();
}

}  // namespace sfpu
}  // namespace ckernel
