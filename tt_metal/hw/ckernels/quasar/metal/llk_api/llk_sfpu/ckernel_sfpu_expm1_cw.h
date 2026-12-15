// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_polyval.h"
#include "sfpi.h"

namespace ckernel::sfpu
{

// ======================================================================
// Shared helper: exp(x) - 1 via Cody-Waite range reduction + factored
// expm1 polynomial. Used by ELU, CELU and SELU.
//
// Algorithm: x = k*ln(2) + r, |r| <= ln(2)/2
//   expm1(r) = r * h(r), h(r) = minimax polynomial on [-ln2/2, ln2/2]
//   exp(x)-1 = (2^k - 1) + 2^k * expm1(r)
//
// BF16 h degree 4: max abs error = 1.60e-7 (Sollya remez)
// FP32 h degree 5: max abs error = 8.67e-9 (Sollya remez)
// ======================================================================

constexpr float CW_INV_LN2    = 1.4426950408889634f;
constexpr float CW_NEG_LN2_HI = -0.6931152343750000f;
constexpr float CW_NEG_LN2_LO = -3.19461832987e-05f;

// Rows a pass: two for the bf16 h (a reloaded constant serves both, and their chains fill each other's
// SFPMAD latency); one for the fp32 h, whose even/odd split leaves no LRegs for a second row.
#ifdef INP_FLOAT32
constexpr int EXPM1_CW_ROWS = 1;
#else
constexpr int EXPM1_CW_ROWS = 2;
#endif

// x0 = max(x0, -87), and the same for x1 when TWO. Clamping keeps k >= -126, so 2^k does not wrap.
template <bool TWO>
sfpi_inline void expm1_cw_clamp(sfpi::vFloat& x0, sfpi::vFloat& x1) {
    x0 = sfpi::max(x0, -87.0f);
    if constexpr (TWO) {
        x1 = sfpi::max(x1, -87.0f);
    }
}

// For a clamped x0 (and x1 when TWO), leaves t = 2^k, p = expm1(r) and x = 2^k - 1, so exp(x) - 1 is
// expm1_cw_finish(t, p, x) = t * p + x. Each row runs the same SFPMAD sequence as a single row would; the
// two rows alternate so a reloaded constant serves both and no SFPMAD waits on the one right before it.
template <bool TWO>
sfpi_inline void expm1_cw_rows(
    sfpi::vFloat inv_ln2,
    sfpi::vFloat& x0,
    sfpi::vFloat& x1,
    sfpi::vFloat& t0,
    sfpi::vFloat& t1,
    sfpi::vFloat& p0,
    sfpi::vFloat& p1) {
    // Cody-Waite range reduction: x = k*ln(2) + r. tmp = x/ln2 + 1.5*2^23 holds k in its low bits.
    const sfpi::vFloat c231 = Converter::as_float(0x4B400000U);
    t0 = x0 * inv_ln2 + c231;
    if constexpr (TWO) {
        t1 = x1 * inv_ln2 + c231;
    }
    // 2^k: SFPSETEXP takes the exponent from bits 7:0, and tmp's low byte is k (1.5*2^23 has none),
    // so k + 127 is one integer add of 127. Taken before k so k can overwrite tmp.
    sfpi::vInt e0 = sfpi::as<sfpi::vInt>(t0) + 127;
    sfpi::vInt e1 = 0;
    if constexpr (TWO) {
        e1 = sfpi::as<sfpi::vInt>(t1) + 127;
    }
    sfpi::vFloat k0 = t0 - c231;
    sfpi::vFloat k1 = 0.0f;
    if constexpr (TWO) {
        k1 = t1 - c231;
    }
    x0 = k0 * CW_NEG_LN2_HI + x0;
    if constexpr (TWO) {
        x1 = k1 * CW_NEG_LN2_HI + x1;
    }
    x0 = x0 + k0 * CW_NEG_LN2_LO;
    if constexpr (TWO) {
        x1 = x1 + k1 * CW_NEG_LN2_LO;
    }
    t0 = sfpi::setexp(1.0f, e0);
    if constexpr (TWO) {
        t1 = sfpi::setexp(1.0f, e1);
    }

    // expm1(r) = r * h(r)
#ifdef INP_FLOAT32
    // h(r) = E(r^2) + r * O(r^2), the even/odd split PolynomialEvaluator::eval uses for six coefficients.
    static_assert(!TWO, "the split needs five LRegs a row");
    sfpi::vFloat y = x0 * x0;
    sfpi::vFloat ev = y * 8.3691505715e-03f + 1.6666504741e-01f;
    p0 = y * 1.3948583510e-03f + 4.1666239500e-02f;
    ev = y * ev + 1.0f;
    p0 = y * p0 + 5.0000000000e-01f;
    p0 = x0 * p0 + ev;
#else
    // Horner evaluation of h
    constexpr float H[] = {8.3751315251e-03f, 4.1875664145e-02f, 1.6666433215e-01f, 4.9999371171e-01f};
    constexpr int N = sizeof(H) / sizeof(H[0]);
    {
        const sfpi::vFloat a = H[0];
        const sfpi::vFloat b = H[1];
        p0 = a * x0 + b;
        if constexpr (TWO) {
            p1 = a * x1 + b;
        }
    }
#pragma GCC unroll 8
    for (int i = 2; i < N; i++) {
        const sfpi::vFloat c = H[i];
        p0 = p0 * x0 + c;
        if constexpr (TWO) {
            p1 = p1 * x1 + c;
        }
    }
    p0 = p0 * x0 + 1.0f;
    if constexpr (TWO) {
        p1 = p1 * x1 + 1.0f;
    }
#endif
    p0 = x0 * p0;
    if constexpr (TWO) {
        p1 = x1 * p1;
    }

    x0 = t0 - 1.0f;
    if constexpr (TWO) {
        x1 = t1 - 1.0f;
    }
}

// Reconstruct: exp(x)-1 = (2^k - 1) + 2^k * expm1(r)
sfpi_inline sfpi::vFloat expm1_cw_finish(sfpi::vFloat t, sfpi::vFloat p, sfpi::vFloat tm1) { return t * p + tm1; }

// exp(x) - 1 of one row, for callers outside the elu family (tt-llk's expm1_cw test).
sfpi_inline sfpi::vFloat expm1_cw_clamped(sfpi::vFloat x) {
    sfpi::vFloat x1 = 0.0f, t, t1 = 0.0f, p, p1 = 0.0f;
    expm1_cw_clamp<false /*TWO*/>(x, x1);
    expm1_cw_rows<false /*TWO*/>(CW_INV_LN2, x, x1, t, t1, p, p1);
    return expm1_cw_finish(t, p, x);
}

} // namespace ckernel::sfpu
