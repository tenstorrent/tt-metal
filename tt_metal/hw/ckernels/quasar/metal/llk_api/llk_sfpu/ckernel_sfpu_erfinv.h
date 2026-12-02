// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_dest.h"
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

/** @brief Erfinv math policy, shared by Dest and SrcS; apply() is the operand form: the row loads its input twice. */
struct ErfinvMath {
    using value_type = sfpi::vFloat;
    static constexpr int arity = 1;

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

/** @brief Math of op::Erfinv on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Erfinv, LAYOUT> {
    using type = ErfinvMath;
};

// Erfinv of a Dest span in place, 8 SFPU passes; call erfinv_init first. Own loop: it is not unrolled, the shared
// Dest loop is.
template <bool APPROXIMATION_MODE, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_erfinv() {
    constexpr int ITERATIONS = 8;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<ErfinvMath, 1 /*ITERATIONS*/>(math_setup<ErfinvMath>(), Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief Dest erfinv op type for 8 rows: the loop of @ref calculate_erfinv, which is not unrolled. */
template <sfpi::DataLayout LAYOUT, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<ErfinvMath, LAYOUT, 8 /*ITERATIONS*/, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<ErfinvMath, LAYOUT, 8 /*ITERATIONS*/, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { ErfinvMath::init_op(); }
    static void calculate() { calculate_erfinv<false /*APPROXIMATION_MODE*/, LAYOUT>(); }
};

// Reset the counters and program the constants of log.
template <bool APPROXIMATION_MODE>
void erfinv_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    ErfinvMath::init_op();
}

}  // namespace sfpu
}  // namespace ckernel
