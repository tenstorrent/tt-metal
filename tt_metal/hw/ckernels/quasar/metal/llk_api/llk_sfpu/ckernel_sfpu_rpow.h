// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_sfpu_binary_pow.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel::sfpu {

/** @brief rpow math policy, out = pow(scalar_base, x), shared by Dest and SrcS. */
template <bool IS_FP32>
struct RpowMath {
    using value_type = sfpi::vFloat;

    // The scalar base, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat base_val_v;
    };

    // The constants _sfpu_binary_power_ reads.
    static void init_op() { BinaryPowMath<IS_FP32>::init_op(); }

    // base_val: the base as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t base_val) { return {Converter::as_float(base_val)}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat pow) {
        return _sfpu_binary_power_<IS_FP32>(setup.base_val_v, pow);
    }
};

/** @brief Math of op::Rpow on Dest and SrcS; value: the base as an fp32 bit pattern. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Rpow, LAYOUT> {
    using type = RpowMath<LAYOUT == sfpi::DataLayout::F32>;
};

// ttnn.rpow(exponent, scalar_base) = pow(scalar_base, exponent)
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
inline void calculate_rpow(const uint32_t base_val) {
    sfpi::vFloat base_val_v = Converter::as_float(base_val);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = _sfpu_binary_power_<is_fp32_dest_acc_en>(base_val_v, sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
