// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>
#include <type_traits>

#include "ckernel_sfpu_exp.h"
#include "cmath_common.h"
#include "ckernel_sfpu_polyval.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"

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
 */
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_expm1_(sfpi::vFloat a) {
    sfpi::vFloat log2e = sfpi::vConstFloatPrgm0;
    sfpi::vFloat rounding_bias = 12582912.f;
    sfpi::vFloat j = __builtin_rvtt_sfpmad(log2e.get(), a.get(), rounding_bias.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    sfpi::vFloat r;

    if constexpr (!is_fp32_dest_acc_en) {
        sfpi::vFloat scale, bias;

        r = 8.361816406e-03f;
        sfpi::vInt i = sfpi::as<sfpi::vInt>(j);
        j = j - rounding_bias;

        sfpi::vFloat c2 = 4.177856445e-02f;

        sfpi::vFloat f = j * sfpi::vConstFloatPrgm1 + a;  // -ln(2)

        r = r * f + c2;

        sfpi::vFloat s = f * f;

        r = r * f + sfpi::vConstFloatPrgm2;

        sfpi::vFloat w = 0.5f;
        r = __builtin_rvtt_sfpmad(r.get(), f.get(), w.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

        sfpi::vFloat infinity = std::numeric_limits<float>::infinity();

        r = r * s + f;

        // For j == 0.0, r is already expm1(a). Avoid half-scaled
        // reconstruction as subnormals flush to zero, so
        // (0.5 * r) * 2 can lose tiny normal results.
        v_if(j != 0.0f) {
            sfpi::vFloat jm2 = j + -2.0f;
            // Keep reconstruction half-scaled: scale is 0.5 * 2**i. Avoids
            // materialising 2**i directly near overflow boundary.
            scale = sfpi::as<sfpi::vFloat>((i << 23) + sfpi::as<sfpi::vInt>(w));

            sfpi::vFloat abs_jm2 = sfpi::abs(jm2);
            bias = scale - w;
            sfpi::vInt tail = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag8>(abs_jm2, sfpi::RoundMode::Nearest));
            r = scale * r + bias;

            v_if(tail >= 127) {
                // Positive side becomes +inf; NaNs should propagate through the multiply.
                r = jm2 * infinity;

                v_if(jm2 < 0.0f) { r = -0.5f; }
                v_endif
            }
            v_endif
            r *= 2.0f;
        }
        v_endif
    } else {
        sfpi::vFloat s, t, u, x, y;

        r = 1.974105835e-04f;
        sfpi::vInt i = sfpi::as<sfpi::vInt>(j);
        j = j - rounding_bias;

        sfpi::vFloat c4 = 1.393107930e-3f;

        sfpi::vFloat f = j * sfpi::vConstFloatPrgm1 + a;
        f = j * -1.42860677e-6f + f;  // -ln(2)_lo

        s = f * f;

        r = r * f + c4;
        r = r * f + 8.333439939e-3f;
        r = r * f + 4.166680202e-2f;
        sfpi::vFloat w = 0.5f;
        r = r * f + sfpi::vConstFloatPrgm2;
        sfpi::vFloat c0 = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(w) + -1);

        u = f;
        sfpi::vFloat jm1 = j + -1.0f;
        r = r * f + c0;
        v_if(jm1 == 0.0f) { u += 0.5f; }
        v_endif
        r = r * s + u;

        v_if(j != 0.0f) {
            v_if(jm1 != 0.0f) {
                t = sfpi::as<sfpi::vFloat>((i << 23) + sfpi::as<sfpi::vInt>(w));
                y = t - w;
                sfpi::vFloat infinity = std::numeric_limits<float>::infinity();
                x = t - y;  // double-float canonicalization of difference
                sfpi::vFloat jm2 = jm1 + -1.0f;
                x = x - w;
                // abs(-NaN) = -NaN, otherwise the result will be positive.
                sfpi::vFloat abs_jm2 = sfpi::abs(jm2);
                r = r * t + x;
                // This will be -127 in the case of -NaN, otherwise 0 <= clamped <= 127.
                sfpi::vInt clamped =
                    sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag8>(abs_jm2, sfpi::RoundMode::Nearest));
                r += y;
                // Handle special cases a * log2(e) <= -125 and a * log2(e) >= 129.
                v_if(clamped >= 127) {
                    // Positive case; multiply by j-2 to propagate NaN
                    r = jm2 * infinity;
                    v_if(jm2 < 0.0f) {
                        // Negative case; result will be -1 (note: -NaN was excluded earlier).
                        r = -0.5f;
                    }
                    v_endif
                }
                v_endif
            }
            v_endif
            r *= 2.0f;
        }
        v_endif
    }

    return r;
}

/** @brief Expm1 (exp(x) - 1) math policy, shared by Dest and SrcS. IS_FP32: 32-bit register; false rounds to bf16. */
template <bool IS_FP32>
struct Expm1Math {
    using value_type = sfpi::vFloat;

    static void init_op() {
        sfpi::vConstFloatPrgm0 = 1.442695f;  // log2(e) == 1 / ln(2)
        if constexpr (IS_FP32) {
            sfpi::vConstFloatPrgm1 = -0.693145752f;    // -ln(2)_hi
            sfpi::vConstFloatPrgm2 = 1.666667163e-1f;  // c1
        } else {
            sfpi::vConstFloatPrgm1 = -0.6931471805599453f;  // -ln(2)
            sfpi::vConstFloatPrgm2 = 1.666259766e-01f;      // c1
        }
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) {
        sfpi::vFloat y = _sfpu_expm1_<IS_FP32>(x);
        if constexpr (!IS_FP32) {
            y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
        }
        return y;
    }
};

/** @brief Math of op::Expm1 on Dest and SrcS: the fp32 kernel on F32, the bf16 one on a 16-bit layout. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Expm1, LAYOUT> {
    using type = Expm1Math<LAYOUT == sfpi::DataLayout::F32>;
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_expm1() {
    for (int d = 0; d < ITERATIONS; d++) {
        if constexpr (is_fp32_dest_acc_en) {
            // expm1(±0) = ±0. The reduction keeps -0.0 in its linear term (f = j * Prgm1 + a
            // with a = -0.0), but the final accumulate (r * s + u) rounds it to +0.0, so the
            // destination is written only for non-zero inputs: a ±0 lane keeps the input
            // verbatim, which is the required result, and every non-zero result stays
            // bit-identical (sign(expm1(x)) == sign(x) on the whole domain). The predicate is
            // evaluated before the reduction so the input is not held live across it: the SFPU
            // has only 8 LRegs for live values and cannot spill them, so holding it across the
            // polynomial is a hard "there are too few lregs to hold live values" build error.
            // Predication still executes the reduction and only masks the writeback, so this is
            // a correctness fix, not a fast path. is_zero is an integer compare,
            // (as<vUInt>(inp) << 1) == 0, exact for ±0 and deterministic-false for
            // NaN/±inf/subnormals, so the pass-through does not lean on the float compare's NaN
            // semantics, which SFPSETCC leaves unspecified for a NaN comparand
            // (tests/ttnn/unit_tests/operations/eltwise/test_nextafter.py). fp32-only: the
            // reduction already yields +0.0 for a zero input and the 16-bit convert/store cannot
            // reintroduce the sign, so there is no sign to preserve.
            sfpi::vFloat inp = sfpi::dst_reg[0];
            v_if(!sfpi::is_zero(inp)) { sfpi::dst_reg[0] = _sfpu_expm1_<is_fp32_dest_acc_en>(inp); }
            v_endif;
        } else {
            sfpi::vFloat result = _sfpu_expm1_<is_fp32_dest_acc_en>(sfpi::dst_reg[0]);
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[0] = result;
        }
        sfpi::dst_reg++;
    }
}

/** @brief Dest expm1 op type: its own row loop, which is not unrolled. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<Expm1Math<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<Expm1Math<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { Expm1Math<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = Expm1Math<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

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
}

}  // namespace ckernel::sfpu
