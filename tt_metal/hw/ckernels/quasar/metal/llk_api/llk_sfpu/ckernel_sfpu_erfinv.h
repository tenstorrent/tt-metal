// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_sqrt_custom.h"
#include "ckernel_sfpu_srcs.h"

#include "sfpi.h"

namespace ckernel {
namespace sfpu {

template <bool APPROXIMATION_MODE>
sfpi_inline sfpi::vFloat calculate_erfinv_body(sfpi::vFloat x) {
    // Algorithm based on "A handy approximation for the error function and its inverse" by Sergei Winitzki (2008)
    // This approximation defines erfinv(x) as:
    // erfinv(x) = sqrt( - 2/(pi*a) - log(1 - x^2)/2 + sqrt( ( 2/(pi*a) + log(1 - x^2)) ^2 - 1/a log(1 - x^2)) )
    // Where a is a polynomial coefficient used in the approximation of the error function (and reused in inverse error
    // function)

    // Compute log(1 - x^2)
    sfpi::vFloat log_value = calculate_log_body<false, false, false>(1.0f - x * x, 0);

    // Paper sets a constant a = 0.147.
    // This constant is used to compute two constant expressions:
    constexpr float TwoPiA = -4.330746750799873f;  // -2 / (pi * a)
    constexpr float OneDivA = 6.802721088435375f;  // 1/a

    // tmp = -2 / (pi * a) - log(1 - x^2)/2
    sfpi::vFloat tmp = TwoPiA + -0.5f * log_value;

    // calculated_value = temp + sqrt( temp^2 - log_value / a)
    sfpi::vFloat calculated_value = tmp * tmp - log_value * OneDivA;
    sfpi::vFloat intermediate_result = sfpu_sqrt_custom<false>(calculated_value);
    calculated_value = tmp + intermediate_result;

    // result = sqrt(calculated_value)
    sfpi::vFloat result = sfpu_sqrt_custom<false>(calculated_value);

    return result;
}

/**
 * @brief Erfinv math policy, shared by Dest and SrcS.
 *
 * @note apply() is the operand form: the row loads its input twice.
 */
struct ErfinvMath {
    using value_type = sfpi::vFloat;

    static void init_op() {
        // log owns the program registers.
        log_init<false /*APPROXIMATION_MODE*/, false /*FAST_APPROX*/, false /*is_fp32_dest_acc_en*/>();
    }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Input& input, const Output& output, const int index) {
        sfpi::vFloat in = input.load(index);
        sfpi::vFloat result = calculate_erfinv_body<false>(in);
        in = input.load(index);  // reload due to register pressure
        output.store(index, sfpi::copysgn(result, in));
    }
};

/**
 * @brief Erfinv of a Dest span in place, 8 SFPU passes.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @note Call @ref erfinv_init before this.
 */
template <bool APPROXIMATION_MODE, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_erfinv() {
    constexpr int ITERATIONS = 8;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<ErfinvMath, 1 /*ITERATIONS*/>(Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS erfinv op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using ErfinvSrcs = SrcsUnary<ErfinvMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

template <bool APPROXIMATION_MODE>
void erfinv_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    ErfinvMath::init_op();
}

}  // namespace sfpu
}  // namespace ckernel
