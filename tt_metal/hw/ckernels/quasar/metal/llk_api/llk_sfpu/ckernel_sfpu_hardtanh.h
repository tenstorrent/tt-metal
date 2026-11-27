// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

inline void hardtanh_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// Hardtanh(x) = max_val if x > max_val, min_val if x < min_val, else x
// Equivalent to: clamp(x, min_val, max_val) = min(max(x, min_val), max_val)
/** @brief Hardtanh math policy, shared by Dest and SrcS. */
struct HardtanhMath {
    using value_type = sfpi::vFloat;

    // The bounds, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat min_val;
        sfpi::vFloat max_val;
    };

    // min_val / max_val: the bounds as fp32 bit patterns.
    sfpi_inline static Setup setup(const std::uint32_t min_val, const std::uint32_t max_val) {
        return {Converter::as_float(min_val), Converter::as_float(max_val)};
    }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat v) {
        return sfpi::clamp(v, setup.min_val, setup.max_val);
    }
};

/**
 * @brief Hardtanh of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param param0: lower bound as an fp32 bit pattern.
 * @param param1: upper bound as an fp32 bit pattern.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_hardtanh(std::uint32_t param0, std::uint32_t param1) {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    // Materialize both bounds outside the loop for better performance
    const auto setup = math_setup<HardtanhMath>(param0, param1);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<HardtanhMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS hardtanh op type, run(num_tiles, min_val, max_val) as fp32 bit patterns; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using HardtanhSrcs = SrcsUnary<HardtanhMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace ckernel::sfpu
