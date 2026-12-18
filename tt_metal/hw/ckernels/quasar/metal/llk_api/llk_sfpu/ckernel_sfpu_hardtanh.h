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
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel::sfpu {

inline void hardtanh_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/** @brief Hardtanh math policy, out = min(max(x, min_val), max_val), shared by Dest and SrcS. */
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

/** @brief Math of op::Hardtanh on Dest and SrcS; values: min_val, max_val as fp32 bit patterns. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Hardtanh, LAYOUT> {
    using type = HardtanhMath;
};

// Hardtanh(x) = max_val if x > max_val, min_val if x < min_val, else x
// Equivalent to: clamp(x, min_val, max_val) = min(max(x, min_val), max_val)
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_hardtanh(uint param0, uint param1) {
    // Materialize both bounds outside the loop for better performance
    sfpi::vFloat min_val = Converter::as_float(param0);
    sfpi::vFloat max_val = Converter::as_float(param1);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = sfpi::clamp(v, min_val, max_val);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
