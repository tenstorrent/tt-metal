// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>

#include "ckernel_sfpu_exp.h"
#include "cmath_common.h"
#include "ckernel_sfpu_polyval.h"

/*
 * The expm1(x) code is derived from code by Norbert Juffa.
 *
 * Copyright (c) 2015-2023 Norbert Juffa
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

namespace ckernel::sfpu {

/*
 * i = rint(a / log(2)), f = a - i * log(2). Then
 * expm1(a) = 2**i * (expm1(f) + 1) - 1.
 *
 * Compute r = expm1(f). Then
 * expm1(a) = 2 * (0.5 * 2**i * r + 0.5 * 2**i - 0.5).
 *
 * With t = 0.5 * 2**i, expm1(a) = 2 * (r * t + t - 0.5).
 * For best accuracy, use expm1(a) = 2 * (r + 0.5) when i == 1,
 * and expm1(a) = r when i == 0.
 *
 * This approach avoids underflow for tiny values, and overflow for huge
 * values.
 *
 * The rounding bias (Prgm3) is 1.5 * 2**23 + 126: the low bits of j + bias are i + 126, so shifting them
 * left by 23 gives the bits of t = 0.5 * 2**i.
 */
constexpr float EXPM1_ROUNDING_BIAS = 12582912.f + 126.f;  // 1.5 * 2**23 + 126

// Reconstruction of one row from r = expm1(f) and j = i (as a float).
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_expm1_finish_(sfpi::vFloat r, sfpi::vFloat f, sfpi::vFloat j) {
    if constexpr (!is_fp32_dest_acc_en) {
        // Keep reconstruction half-scaled: scale is 0.5 * 2**i. Avoids
        // materialising 2**i directly near overflow boundary.
        sfpi::vFloat scale = j + sfpi::vConstFloatPrgm3;
        sfpi::vFloat s = f * f;
        scale = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(scale) << 23);
        r = r * s + f;

        // For j == 0.0, r is already expm1(a). Avoid half-scaled
        // reconstruction as subnormals flush to zero, so
        // (0.5 * r) * 2 can lose tiny normal results.
        v_if(j != 0.0f) {
            sfpi::vFloat jm2 = j + -2.0f;
            sfpi::vFloat bias = scale + -0.5f;
            sfpi::vFloat abs_jm2 = sfpi::abs(jm2);
            r = scale * r + bias;
            sfpi::vInt tail = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag8>(abs_jm2, sfpi::RoundMode::Nearest));

            v_if(tail >= 127) {
                // Positive side becomes +inf; NaNs should propagate through the multiply.
                r = jm2 * std::numeric_limits<float>::infinity();

                v_if(jm2 < 0.0f) { r = -0.5f; }
                v_endif;
            }
            v_endif;
            r *= 2.0f;
        }
        v_endif;
        r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
    } else {
        sfpi::vFloat s = f * f;
        sfpi::vFloat jm1 = j + -1.0f;
        v_if(jm1 == 0.0f) { f += 0.5f; }
        v_endif;
        r = r * s + f;
        sfpi::vFloat t = j + sfpi::vConstFloatPrgm3;

        v_if(j != 0.0f) {
            v_if(jm1 != 0.0f) {
                t = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(t) << 23);
                sfpi::vFloat jm2 = jm1 + -1.0f;
                sfpi::vFloat y = t + -0.5f;
                sfpi::vFloat x = t - y;  // double-float canonicalization of difference
                x = x + -0.5f;
                r = r * t + x;
                // abs(-NaN) = -NaN, otherwise the result will be positive.
                sfpi::vFloat abs_jm2 = sfpi::abs(jm2);
                r += y;
                // This will be -127 in the case of -NaN, otherwise 0 <= clamped <= 127.
                sfpi::vInt clamped =
                    sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag8>(abs_jm2, sfpi::RoundMode::Nearest));
                // Handle special cases a * log2(e) <= -125 and a * log2(e) >= 129.
                v_if(clamped >= 127) {
                    // Positive case; multiply by j-2 to propagate NaN
                    r = jm2 * std::numeric_limits<float>::infinity();
                    v_if(jm2 < 0.0f) {
                        // Negative case; result will be -1 (note: -NaN was excluded earlier).
                        r = -0.5f;
                    }
                    v_endif;
                }
                v_endif;
            }
            v_endif;
            r *= 2.0f;
        }
        v_endif;
    }
    return r;
}

// expm1 of Dest row 0, and of row 1 too when TWO. Range reduction and the polynomial of the two rows
// alternate, so no SFPMAD waits on the one before it and each coefficient load serves both rows; the
// reconstructions (conditional, per row) follow one row at a time.
template <bool is_fp32_dest_acc_en, bool TWO>
sfpi_inline void _sfpu_expm1_rows_() {
    sfpi::vFloat a0 = sfpi::dst_reg[0];
    sfpi::vFloat a1 = 0.0f, j1 = 0.0f, f1 = 0.0f, r1 = 0.0f;
    if constexpr (TWO) {
        a1 = sfpi::dst_reg[1];
    }
    sfpi::vFloat log2e = sfpi::vConstFloatPrgm0;
    sfpi::vFloat j0 = __builtin_rvtt_sfpmad(
        log2e.get(), a0.get(), sfpi::vFloat(sfpi::vConstFloatPrgm3).get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    if constexpr (TWO) {
        j1 = __builtin_rvtt_sfpmad(
            log2e.get(), a1.get(), sfpi::vFloat(sfpi::vConstFloatPrgm3).get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    }
    j0 = j0 - sfpi::vConstFloatPrgm3;
    if constexpr (TWO) {
        j1 = j1 - sfpi::vConstFloatPrgm3;
    }
    sfpi::vFloat f0 = j0 * sfpi::vConstFloatPrgm1 + a0;  // -ln(2)(_hi)
    if constexpr (TWO) {
        f1 = j1 * sfpi::vConstFloatPrgm1 + a1;
    }
    sfpi::vFloat r0;
    if constexpr (is_fp32_dest_acc_en) {
        const sfpi::vFloat ln2_lo = -1.42860677e-6f;
        f0 = j0 * ln2_lo + f0;
        if constexpr (TWO) {
            f1 = j1 * ln2_lo + f1;
        }
        const sfpi::vFloat c5 = 1.974105835e-04f;
        const sfpi::vFloat c4 = 1.393107930e-3f;
        r0 = c5 * f0 + c4;
        if constexpr (TWO) {
            r1 = c5 * f1 + c4;
        }
        const sfpi::vFloat c3 = 8.333439939e-3f;
        r0 = r0 * f0 + c3;
        if constexpr (TWO) {
            r1 = r1 * f1 + c3;
        }
        const sfpi::vFloat c2 = 4.166680202e-2f;
        r0 = r0 * f0 + c2;
        if constexpr (TWO) {
            r1 = r1 * f1 + c2;
        }
        r0 = r0 * f0 + sfpi::vConstFloatPrgm2;  // c1
        if constexpr (TWO) {
            r1 = r1 * f1 + sfpi::vConstFloatPrgm2;
        }
        const sfpi::vFloat c0 = 0.4999999701976776f;  // 0.5 - 2**-25
        r0 = r0 * f0 + c0;
        if constexpr (TWO) {
            r1 = r1 * f1 + c0;
        }
    } else {
        const sfpi::vFloat c3 = 8.361816406e-03f;
        const sfpi::vFloat c2 = 4.177856445e-02f;
        r0 = c3 * f0 + c2;
        if constexpr (TWO) {
            r1 = c3 * f1 + c2;
        }
        r0 = r0 * f0 + sfpi::vConstFloatPrgm2;  // c1
        if constexpr (TWO) {
            r1 = r1 * f1 + sfpi::vConstFloatPrgm2;
        }
        const sfpi::vFloat w = 0.5f;
        r0 = r0 * f0 + w;
        if constexpr (TWO) {
            r1 = r1 * f1 + w;
        }
    }
    sfpi::dst_reg[0] = _sfpu_expm1_finish_<is_fp32_dest_acc_en>(r0, f0, j0);
    if constexpr (TWO) {
        sfpi::dst_reg[1] = _sfpu_expm1_finish_<is_fp32_dest_acc_en>(r1, f1, j1);
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_expm1() {
    // Two rows a pass: a coefficient load serves both, and their chains fill each other's SFPMAD latency.
    for (int d = 0; d < ITERATIONS / 2; d++) {
        _sfpu_expm1_rows_<is_fp32_dest_acc_en, true>();
        sfpi::dst_reg += 2;
    }
    if constexpr (ITERATIONS % 2) {
        _sfpu_expm1_rows_<is_fp32_dest_acc_en, false>();
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
void expm1_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    sfpi::vConstFloatPrgm0 = 1.442695f;  // log2(e) == 1 / ln(2)
    if constexpr (is_fp32_dest_acc_en) {
        sfpi::vConstFloatPrgm1 = -0.693145752f;    // -ln(2)_hi
        sfpi::vConstFloatPrgm2 = 1.666667163e-1f;  // c1
    } else {
        sfpi::vConstFloatPrgm1 = -0.6931471805599453f;  // -ln(2)
        sfpi::vConstFloatPrgm2 = 1.666259766e-01f;      // c1
    }
    sfpi::vConstFloatPrgm3 = EXPM1_ROUNDING_BIAS;
}

}  // namespace ckernel::sfpu
