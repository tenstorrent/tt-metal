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

namespace ckernel {
namespace sfpu {

// Reverse-divide math: out = value / x. APPROXIMATION_MODE: LUT-only reciprocal; else two Newton steps (one for bf16).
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

        // Each rounding call creates its own constant.
        if constexpr (ROUNDING_MODE == RoundingMode::Trunc) {
            result = TruncMath::apply(TruncMath::setup(), result);
        } else if constexpr (ROUNDING_MODE == RoundingMode::Floor) {
            result = FloorMath::apply(FloorMath::setup(), result);
        }
        return result;
    }
};

// Math of op::Rdiv on Dest and SrcS. Without APPROXIMATION_MODE: two Newton steps on the F32 layout, elsewhere one
// and the reciprocal rounded to bf16.
template <bool APPROXIMATION_MODE, RoundingMode ROUNDING_MODE, sfpi::DataLayout LAYOUT>
struct math_for<op::Rdiv<APPROXIMATION_MODE, ROUNDING_MODE>, LAYOUT> {
    using type = RdivMath<APPROXIMATION_MODE, LAYOUT == sfpi::DataLayout::F32, ROUNDING_MODE>;
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, RoundingMode rounding_mode, int ITERATIONS>
inline void calculate_rdiv(const uint value) {
    sfpi::vFloat val = Converter::as_float(value);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in = sfpi::dst_reg[0];
        sfpi::vFloat recip;
        if constexpr (APPROXIMATION_MODE) {
            recip = _sfpu_reciprocal_<0>(in);
        } else {
            if constexpr (is_fp32_dest_acc_en) {
                recip = _sfpu_reciprocal_<2>(in);
            } else {
                recip = _sfpu_reciprocal_<1>(in);
                recip = sfpi::convert<sfpi::vFloat16b>(recip, sfpi::RoundMode::Nearest);
            }
        }
        sfpi::vFloat result = recip * val;

        if constexpr (rounding_mode == RoundingMode::Trunc) {
            result = _trunc_body_(result);
        } else if constexpr (rounding_mode == RoundingMode::Floor) {
            result = _floor_body_(result);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
void rdiv_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    _init_reciprocal_<APPROXIMATION_MODE>();
}

}  // namespace sfpu
}  // namespace ckernel
