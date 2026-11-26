// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

/** @brief Round-to-Float16a math policy, shared by Dest and SrcS. */
struct CastFp32ToFp16aMath {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) {
        return sfpi::convert<sfpi::vFloat16a>(x, sfpi::RoundMode::Nearest);
    }
};

/**
 * @brief Round a Dest span to Float16a precision in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void cast_fp32_to_fp16a() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<CastFp32ToFp16aMath, 1 /*ITERATIONS*/>(Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS round-to-Float16a op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using CastFp32ToFp16aSrcs = SrcsUnary<CastFp32ToFp16aMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
