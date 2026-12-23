// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_sqrt_custom.h"

#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// log1p(u) = u + ERFINV_LOG1P_U2 * u^2 + ERFINV_LOG1P_U3 * u^3 + ERFINV_LOG1P_U4 * u^4 on 16-bit Dest.
constexpr float ERFINV_LOG1P_U2 = -0.50469192f;
constexpr float ERFINV_LOG1P_U3 = 0.34233272f;
constexpr float ERFINV_LOG1P_U4 = -0.1796875f;

// 1/sqrt(v): sfpu_sqrt_custom's 0x5f37 seed and two Newton steps, without its guard.
sfpi_inline sfpi::vFloat erfinv_rsqrt(sfpi::vFloat v) {
    sfpi::vUInt magic = sfpi::as<sfpi::vUInt>(sfpi::vFloat(sfpi::sFloat16b(0x5f37)));
    sfpi::vFloat approx = sfpi::as<sfpi::vFloat>(magic - (sfpi::as<sfpi::vUInt>(v) >> 1));
    sfpi::vFloat neg_half_val = v * -0.5f;
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        approx = ((approx * approx) * neg_half_val + 1.5f) * approx;
    }
    return approx;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en = true>
sfpi_inline sfpi::vFloat calculate_erfinv_body(sfpi::vFloat x) {
    // Algorithm based on "A handy approximation for the error function and its inverse" by Sergei Winitzki (2008)
    // This approximation defines erfinv(x) as:
    // erfinv(x) = sqrt( - 2/(pi*a) - log(1 - x^2)/2 + sqrt( ( 2/(pi*a) + log(1 - x^2)) ^2 - 1/a log(1 - x^2)) )
    // Where a is a polynomial coefficient used in the approximation of the error function (and reused in inverse error
    // function)

    sfpi::vFloat log_value;
    if constexpr (is_fp32_dest_acc_en) {
        // Compute log(1 - x^2)
        log_value = calculate_log_body<false, false, false>(1.0f - x * x, 0);
    } else {
        // log(a), a = 1 - x^2: calculate_log_body's reduction (a = 2^k * m, m in [0.75, 1.5)) without its
        // normalisation and its a < +inf test, as a is never -0, subnormal or +inf here. A NaN lane gives NaN whatever
        // the compares do: it keeps the NaN default or carries NaN through the arithmetic.
        // log1p(m - 1) uses minimax coefficients for [-0.25, 0.5) (max error 8.8e-5, the bf16 log's are 8.9e-4).
        sfpi::vFloat a = 1.0f - x * x;
        sfpi::vInt e = sfpi::as<sfpi::vInt>(a) - sfpi::as<sfpi::vInt>(sfpi::vFloat(0.75f));
        e = sfpi::as<sfpi::vInt>(sfpi::setman(sfpi::as<sfpi::vFloat>(e), 0));
        sfpi::vFloat e_float = sfpi::convert<sfpi::vFloat>(sfpi::convert<sfpi::vSMag>(e), sfpi::RoundMode::Nearest);
        sfpi::vFloat m = a * sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(sfpi::vFloat(1.0f)) - e) - 1.0f;
        log_value = std::numeric_limits<float>::quiet_NaN();  // |x| > 1
        v_if(a >= 0.0f) {
            log_value = a - sfpi::approx_recip(a);  // a = +0 (x = +/-1): -inf
            v_and(a > 0.0f);
            sfpi::vFloat r = sfpi::vConstFloatPrgm3 * m + sfpi::vConstFloatPrgm1;  // Prgm3 = U4, Prgm1 = U3
            r = r * m + sfpi::vConstFloatPrgm2;                                    // Prgm2 = U2
            r = r * (m * m) + m;
            log_value = e_float * sfpi::vConstFloatPrgm0 + r;
        }
        v_endif;
    }

    // Paper sets a constant a = 0.147.
    // This constant is used to compute two constant expressions:
    constexpr float TwoPiA = -4.330746750799873f;  // -2 / (pi * a)
    constexpr float OneDivA = 6.802721088435375f;  // 1/a

    // tmp = -2 / (pi * a) - log(1 - x^2)/2
    sfpi::vFloat tmp = TwoPiA + -0.5f * log_value;

    // calculated_value = temp + sqrt( temp^2 - log_value / a)
    sfpi::vFloat calculated_value = tmp * tmp - log_value * OneDivA;
    sfpi::vFloat intermediate_result;
    if constexpr (is_fp32_dest_acc_en) {
        intermediate_result = sfpu_sqrt_custom<false>(calculated_value);
    } else {
        // sfpu_sqrt_custom: calculated_value >= 18.75 on finite lanes, so only +inf (x = +/-1) needs to skip it; a NaN
        // lane stays NaN whether it skips the Newton steps or runs them.
        intermediate_result = calculated_value;
        v_if(calculated_value < std::numeric_limits<float>::infinity()) {
            intermediate_result = erfinv_rsqrt(calculated_value) * calculated_value;
        }
        v_endif;
    }
    calculated_value = tmp + intermediate_result;

    // result = sqrt(calculated_value)
    sfpi::vFloat result;
    if constexpr (is_fp32_dest_acc_en) {
        result = sfpu_sqrt_custom<false>(calculated_value);
    } else {
        // 16-bit Dest: hardware sqrt plus one Newton step.
        result = sfpi::approx_sqrt(calculated_value);
        v_if(calculated_value < std::numeric_limits<float>::infinity()) {
            // 2^-30 keeps 2y > 0 at y = +0 (x = 0): approx_recip(0) = inf would make the step 0 * inf = NaN.
            sfpi::vFloat recip_2y = sfpi::approx_recip(result + result + 0x1p-30f);
            result = (calculated_value - result * result) * recip_2y + result;
        }
        v_endif;
    }

    return result;
}

/**
 * @brief Erfinv math policy, shared by Dest and SrcS; apply() is the operand form: the row loads its input twice.
 *
 * @tparam IS_FP32: true takes the fp32 log and square roots of calculate_erfinv_body, false its 16-bit evaluation.
 */
template <bool IS_FP32>
struct ErfinvMath {
    using value_type = sfpi::vFloat;
    static constexpr int arity = 1;

    // The program registers calculate_erfinv_body reads: log's on the fp32 path, the log1p coefficients otherwise.
    static void init_op() {
        if constexpr (IS_FP32) {
            log_init<false /*APPROXIMATION_MODE*/, false /*FAST_APPROX*/, false /*is_fp32_dest_acc_en*/>();
        } else {
            sfpi::vConstFloatPrgm0 = 0.693147182f * 1.19209290e-7f;  // ln(2) * 2^-23: the exponent arrives as k << 23
            sfpi::vConstFloatPrgm1 = ERFINV_LOG1P_U3;
            sfpi::vConstFloatPrgm2 = ERFINV_LOG1P_U2;
            sfpi::vConstFloatPrgm3 = ERFINV_LOG1P_U4;
        }
    }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Input& input, const Output& output, const int index) {
        sfpi::vFloat in = input.load(index);
        sfpi::vFloat result = calculate_erfinv_body<false /*APPROXIMATION_MODE*/, IS_FP32>(in);
        in = input.load(index);  // reload due to register pressure
        output.store(index, sfpi::copysgn(result, in));
    }
};

/** @brief Math of op::Erfinv on Dest and SrcS: the fp32 evaluation on F32, the 16-bit one on the other layouts. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Erfinv, LAYOUT> {
    using type = ErfinvMath<LAYOUT == sfpi::DataLayout::F32>;
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en = true>
inline void calculate_erfinv() {
    constexpr int ITERATIONS = 8;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in = sfpi::dst_reg[0];
        sfpi::vFloat result = calculate_erfinv_body<false, is_fp32_dest_acc_en>(in);
        in = sfpi::dst_reg[0];  // reload due to register pressure
        sfpi::dst_reg[0] = sfpi::copysgn(result, in);
        sfpi::dst_reg++;
    }
}

/** @brief Dest erfinv op type for 8 rows: its own row loop, which is not unrolled. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<ErfinvMath<IS_FP32>, LAYOUT, 8 /*ITERATIONS*/, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<ErfinvMath<IS_FP32>, LAYOUT, 8 /*ITERATIONS*/, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { ErfinvMath<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        constexpr int ITERATIONS = 8;
        using Math = ErfinvMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en = true>
void erfinv_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    if constexpr (is_fp32_dest_acc_en) {
        log_init<false, false, false>();
    } else {
        sfpi::vConstFloatPrgm0 = 0.693147182f * 1.19209290e-7f;  // ln(2) * 2^-23: the exponent arrives as k << 23
        sfpi::vConstFloatPrgm1 = ERFINV_LOG1P_U3;
        sfpi::vConstFloatPrgm2 = ERFINV_LOG1P_U2;
        sfpi::vConstFloatPrgm3 = ERFINV_LOG1P_U4;
    }
}

}  // namespace sfpu
}  // namespace ckernel
