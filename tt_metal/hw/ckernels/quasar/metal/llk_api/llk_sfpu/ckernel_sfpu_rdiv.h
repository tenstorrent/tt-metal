// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"
#include "ckernel_sfpu_rounding_ops.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel {
namespace sfpu {

/**
 * @brief Reverse-divide math policy, out = value / x, shared by Dest and SrcS.
 *
 * @tparam APPROXIMATION_MODE: LUT-only reciprocal, no Newton refinement.
 * @tparam IS_FP32: 32-bit register: two Newton steps. A 16-bit one takes one step and rounds the reciprocal to bf16.
 * @tparam ROUNDING_MODE: None, or Trunc / Floor of the quotient.
 */
template <bool APPROXIMATION_MODE, bool IS_FP32, RoundingMode ROUNDING_MODE>
struct RdivMath {
    using value_type = sfpi::vFloat;

    // The numerator, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat val;
    };

    static void init_op() { _init_reciprocal_<APPROXIMATION_MODE>(); }

    // value: the numerator as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t value) { return {Converter::as_float(value)}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat in) {
        sfpi::vFloat recip;
        if constexpr (APPROXIMATION_MODE) {
            recip = _sfpu_reciprocal_<0>(in);
        } else {
            if constexpr (IS_FP32) {
                recip = _sfpu_reciprocal_<2>(in);
            } else {
                recip = _sfpu_reciprocal_<1>(in);
                recip = sfpi::convert<sfpi::vFloat16b>(recip, sfpi::RoundMode::Nearest);
            }
        }
        sfpi::vFloat result = recip * setup.val;

        // The rounding bodies take no setup: each call creates its own constant.
        if constexpr (ROUNDING_MODE == RoundingMode::Trunc) {
            result = _trunc_body_(result);
        } else if constexpr (ROUNDING_MODE == RoundingMode::Floor) {
            result = _floor_body_(result);
        }
        return result;
    }
};

/**
 * @brief Reverse divide of a Dest span in place: out = value / x.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param value: the numerator as an fp32 bit pattern.
 * @note Call @ref rdiv_init with the same APPROXIMATION_MODE before this.
 */
template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    RoundingMode rounding_mode,
    int ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_rdiv(const std::uint32_t value) {
    using Math = RdivMath<APPROXIMATION_MODE, is_fp32_dest_acc_en, rounding_mode>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<Math>(value);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS reverse-divide op type, run(num_tiles, value) with the numerator as an fp32 bit pattern; Sfpi only. */
template <
    sfpi::DataLayout LAYOUT,
    bool APPROXIMATION_MODE = false,
    RoundingMode ROUNDING_MODE = RoundingMode::None,
    SfpuImpl IMPL = SfpuImpl::Sfpi>
using RdivSrcs = SrcsUnary<
    RdivMath<APPROXIMATION_MODE, SrcsLayout<LAYOUT>::is_32bit, ROUNDING_MODE>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

template <bool APPROXIMATION_MODE>
void rdiv_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // The constant does not depend on the register width or the rounding mode.
    RdivMath<APPROXIMATION_MODE, false /*IS_FP32*/, RoundingMode::None>::init_op();
}

}  // namespace sfpu
}  // namespace ckernel
