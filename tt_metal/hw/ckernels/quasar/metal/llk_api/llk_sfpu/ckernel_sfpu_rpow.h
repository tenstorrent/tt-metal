// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_sfpu_binary_pow.h"
#include "ckernel_sfpu_converter.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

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

/**
 * @brief ttnn.rpow(exponent, scalar_base) = pow(scalar_base, exponent) of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param base_val: the base as an fp32 bit pattern.
 * @note Call @ref sfpu_binary_pow_init before this.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_rpow(const std::uint32_t base_val) {
    using Math = RpowMath<is_fp32_dest_acc_en>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<Math>(base_val);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS rpow op type, run(num_tiles, base_val); Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using RpowSrcs =
    SrcsUnary<RpowMath<SrcsLayout<LAYOUT>::is_32bit>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace ckernel::sfpu
