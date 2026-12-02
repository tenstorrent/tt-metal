// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"
#include "ckernel_sfpu_rounding_ops.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel {
namespace sfpu {

// Reverse-divide math policy, out = value / x, shared by Dest and SrcS. APPROXIMATION_MODE: LUT-only reciprocal.
// IS_FP32: two Newton steps; false takes one and rounds the reciprocal to bf16. ROUNDING_MODE: Trunc / Floor of out.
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

// Math of op::Rdiv on Dest and SrcS; two Newton steps on the F32 layout, one and a bf16 reciprocal elsewhere.
template <bool APPROXIMATION_MODE, RoundingMode ROUNDING_MODE, sfpi::DataLayout LAYOUT>
struct math_for<op::Rdiv<APPROXIMATION_MODE, ROUNDING_MODE>, LAYOUT> {
    using type = RdivMath<APPROXIMATION_MODE, LAYOUT == sfpi::DataLayout::F32, ROUNDING_MODE>;
};

// Reverse divide of a Dest span in place, out = value / x; value is the numerator as an fp32 bit pattern. Call
// rdiv_init with the same APPROXIMATION_MODE first.
template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    RoundingMode rounding_mode,
    int ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_rdiv(const std::uint32_t value) {
    using Math = RdivMath<APPROXIMATION_MODE, is_fp32_dest_acc_en, rounding_mode>;
    SfpuDestOp<Math, LAYOUT, ITERATIONS>::calculate(value);
}

template <bool APPROXIMATION_MODE>
void rdiv_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // The constant does not depend on the register width or the rounding mode.
    RdivMath<APPROXIMATION_MODE, false /*IS_FP32*/, RoundingMode::None>::init_op();
}

}  // namespace sfpu
}  // namespace ckernel
