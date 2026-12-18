// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_polyval.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel {
namespace sfpu {

// Mid-range polynomial. P(t) = sum c_k t^k approximates softplus(t) on [-4, 4], and the kernel
// evaluates -P(-x) = sum d_k x^k directly in x. The coefficients are sign-adjusted per
// d_k = -(-1)^k c_k: even k change sign, odd k keep it.
constexpr float LOGSIGMOID_D0 = -0.6924354434013367f;      // -c0
constexpr float LOGSIGMOID_D1 = 0.49275708198547363f;      // +c1
constexpr float LOGSIGMOID_D2 = -0.12142381817102432f;     // -c2
constexpr float LOGSIGMOID_D3 = 0.0031102809589356184f;    // +c3
constexpr float LOGSIGMOID_D4 = 0.00330807245336473f;      // -c4
constexpr float LOGSIGMOID_D5 = -0.00028794066747650504f;  // +c5
constexpr float LOGSIGMOID_D6 = -5.3185409342404455e-05f;  // -c6, held in vConstFloatPrgm0
constexpr float LOGSIGMOID_D7 = 7.1853546614875086e-06f;   // +c7, held in vConstFloatPrgm1
constexpr float LOGSIGMOID_D8 = -7.4961114648886e-08f;     // -c8, held in vConstFloatPrgm2

/** @brief Logsigmoid math policy, logsigmoid(x) = -softplus(-x) (inputs: x, exp(-x)), shared by Dest and SrcS. */
struct LogsigmoidMath {
    using value_type = sfpi::vFloat;

    // d4..d5 stay in the LRegs the row leaves free: sfpi re-emits a literal's SFPLOADI pair on
    // every row. d0..d3 stay literals: one more live value fails to compile ("too few lregs"),
    // the even/odd split of PolynomialEvaluator keeping two accumulators plus x and x^2 live.
    struct Setup {
        sfpi::vFloat d4;
        sfpi::vFloat d5;
    };

    // d6..d8 go to vConstFloatPrgm0..2: no other init that writes them (reciprocal, log, tanh) may run before the rows.
    static void init_op() {
        sfpi::vConstFloatPrgm0 = LOGSIGMOID_D6;
        sfpi::vConstFloatPrgm1 = LOGSIGMOID_D7;
        sfpi::vConstFloatPrgm2 = LOGSIGMOID_D8;
    }

    sfpi_inline static Setup setup() { return {LOGSIGMOID_D4, LOGSIGMOID_D5}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat x, sfpi::vFloat exp_neg_x) {
        // x <= -4: logsigmoid(x) ~= x (passthrough)
        sfpi::vFloat result = x;

        v_if(x > 4.0f) {
            // For very positive: logsigmoid(x) ~= -exp(-x)
            result = -exp_neg_x;
        }
        // x <= 4 holds here, v_elseif running only where the v_if above was false. A NaN x fails
        // both tests and passes through as the NaN it is.
        v_elseif(x > -4.0f) {
            // Mid-range: sum d_k x^k = -P(-x). Negation commutes with every SFPMAD rounding, so
            // this is the value of evaluating P at -x and negating the result.
            result = PolynomialEvaluator::eval(
                x,
                LOGSIGMOID_D0,
                LOGSIGMOID_D1,
                LOGSIGMOID_D2,
                LOGSIGMOID_D3,
                setup.d4,
                setup.d5,
                sfpi::vConstFloatPrgm0,
                sfpi::vConstFloatPrgm1,
                sfpi::vConstFloatPrgm2);
        }
        v_endif;
        return result;
    }
};

/** @brief Math of op::Logsigmoid on Dest and SrcS (inputs: x, exp(-x)). */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Logsigmoid, LAYOUT> {
    using type = LogsigmoidMath;
};

// logsigmoid(x) = -softplus(-x), with exp(-x) supplied by the caller in dst_index_in1. Needs
// logsigmoid_init first: d6..d8 are read from vConstFloatPrgm0..2, which other SFPU inits program
// too. Nothing re-runs the init for a kernel that calls the Compute API directly: it must call
// logsigmoid_tile_init again after any such init and before logsigmoid_tile.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_logsigmoid(
    const uint dst_index_in0,  // Index for input (x)
    const uint dst_index_in1,  // Index for exp(-x)
    const uint dst_index_out)  // Index for output
{
    // d4..d5 stay in the LRegs the row leaves free: sfpi re-emits a literal's SFPLOADI pair on
    // every row. d0..d3 stay literals: one more live value fails to compile ("too few lregs"),
    // the even/odd split of PolynomialEvaluator keeping two accumulators plus x and x^2 live.
    sfpi::vFloat d4 = LOGSIGMOID_D4;
    sfpi::vFloat d5 = LOGSIGMOID_D5;

    for (int d = 0; d < ITERATIONS; d++) {
        constexpr uint dst_tile_size_sfpi = 32;

        // Read inputs from destination registers
        sfpi::vFloat x = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat exp_neg_x = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];

        // x <= -4: logsigmoid(x) ~= x (passthrough)
        sfpi::vFloat result = x;

        v_if(x > 4.0f) {
            // For very positive: logsigmoid(x) ~= -exp(-x)
            result = -exp_neg_x;
        }
        // x <= 4 holds here, v_elseif running only where the v_if above was false. A NaN x fails
        // both tests and passes through as the NaN it is.
        v_elseif(x > -4.0f) {
            // Mid-range: sum d_k x^k = -P(-x). Negation commutes with every SFPMAD rounding, so
            // this is the value of evaluating P at -x and negating the result.
            result = PolynomialEvaluator::eval(
                x,
                LOGSIGMOID_D0,
                LOGSIGMOID_D1,
                LOGSIGMOID_D2,
                LOGSIGMOID_D3,
                d4,
                d5,
                sfpi::vConstFloatPrgm0,
                sfpi::vConstFloatPrgm1,
                sfpi::vConstFloatPrgm2);
        }
        v_endif;
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

/** @brief Dest logsigmoid op type: the row loop is not unrolled; Tile32x32 only. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS>
struct SfpuDestOp<LogsigmoidMath, LAYOUT, ITERATIONS, trisc::DstTileShape::Tile32x32>
    : SfpuDestOpBase<SfpuDestOp<LogsigmoidMath, LAYOUT, ITERATIONS, trisc::DstTileShape::Tile32x32>, 2 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = trisc::DstTileShape::Tile32x32;

    static void init_op() { LogsigmoidMath::init_op(); }

    // Logsigmoid of Dest tile in0 = x with in1 = exp(-x); call init() first, and again after any other SFPU init.
    static void calculate(
        const std::uint32_t dst_index_in0,  // Index for input (x)
        const std::uint32_t dst_index_in1,  // Index for exp(-x)
        const std::uint32_t dst_index_out)  // Index for output
    {
        constexpr std::uint32_t dst_tile_size_sfpi = 32;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const Operand in0{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)};
        const Operand in1{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)};
        const Operand out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};
        const auto setup = math_setup<LogsigmoidMath>();

        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<LogsigmoidMath, 1 /*ITERATIONS*/>(setup, out, in0, in1);
            sfpi::dst_reg++;
        }
    }
};

// Programs d6..d8 into vConstFloatPrgm0..2 for calculate_logsigmoid. Nothing may program them
// between this init and the row loop (_init_reciprocal_, log_init and tanh_init do, among others).
template <bool APPROXIMATION_MODE>
void logsigmoid_init() {
    sfpi::vConstFloatPrgm0 = LOGSIGMOID_D6;
    sfpi::vConstFloatPrgm1 = LOGSIGMOID_D7;
    sfpi::vConstFloatPrgm2 = LOGSIGMOID_D8;
}

}  // namespace sfpu
}  // namespace ckernel
