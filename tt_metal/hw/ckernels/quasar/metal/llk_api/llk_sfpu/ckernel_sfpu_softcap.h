// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "cmath_common.h"
#include "ckernel_sfpu_tanh.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel::sfpu {

// softcap(x) = beta * tanh(x / beta). The caller precomputes 1/beta so the kernel never
// divides (same contract as celu's alpha / alpha_recip).
//
// Always the Sollya polynomial, never _sfpu_tanh_fp32_accurate_: the accurate tanh plus a
// runtime beta exhausts the SFPU LReg file, a hard compile abort rather than a slowdown.
// Use tanh_tile if fp32-grade tanh is needed.
//
// +/-Inf clamps to +/-beta; NaN does not propagate and -0.0 comes back as +0.0 (measured),
// both matching stock calculate_tanh / tanh_tile rather than torch. Leaves rounding to the
// caller, so fused callers can round once at the end.
sfpi_inline sfpi::vFloat _sfpu_softcap_(sfpi::vFloat x, sfpi::vFloat beta, sfpi::vFloat inv_beta) {
    return _sfpu_tanh_polynomial_(x * inv_beta) * beta;
}

/** @brief Softcap math policy, out = beta * tanh(x / beta), shared by Dest and SrcS. */
template <bool IS_FP32>
struct SoftcapMath {
    using value_type = sfpi::vFloat;

    // beta and its reciprocal, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat beta;
        sfpi::vFloat inv_beta;
    };

    // tanh_init programs the coefficients _sfpu_tanh_polynomial_ reads.
    static void init_op() { tanh_init<false /*APPROXIMATION_MODE*/, false /*is_fp32_dest_acc_en*/>(); }

    // param0 / param1: beta and its reciprocal as fp32 bit patterns.
    sfpi_inline static Setup setup(const std::uint32_t param0, const std::uint32_t param1) {
        return {Converter::as_float(param0), Converter::as_float(param1)};
    }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat x) {
        // Round after the beta rescale, not before: the multiply amplifies discarded bits.
        sfpi::vFloat result = _sfpu_softcap_(x, setup.beta, setup.inv_beta);
        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        return result;
    }
};

inline void softcap_init() { tanh_init</*APPROXIMATION_MODE=*/false, /*is_fp32_dest_acc_en=*/false>(); }

/** @brief Math of op::Softcap on Dest and SrcS; values: beta, 1 / beta as fp32 bit patterns. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Softcap, LAYOUT> {
    using type = SoftcapMath<LAYOUT == sfpi::DataLayout::F32>;
};

// beta and its reciprocal arrive as fp32 bit patterns.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en = false, int ITERATIONS = 8>
inline void calculate_softcap(std::uint32_t param0, std::uint32_t param1) {
    sfpi::vFloat beta = Converter::as_float(param0);
    sfpi::vFloat inv_beta = Converter::as_float(param1);

    for (int d = 0; d < ITERATIONS; d++) {
        // Round after the beta rescale, not before: the multiply amplifies discarded bits.
        sfpi::vFloat result = _sfpu_softcap_(sfpi::dst_reg[0], beta, inv_beta);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

/** @brief Dest softcap op type: its own row loop, not unrolled. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<SoftcapMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<SoftcapMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() {
        // The init does not depend on the register width.
        SoftcapMath<true /*IS_FP32*/>::init_op();
    }

    static void calculate(const std::uint32_t param0, const std::uint32_t param1) {
        using Math = SoftcapMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>(param0, param1);

        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

}  // namespace ckernel::sfpu
