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

/** @brief Add-one math policy, shared by Dest and SrcS. */
struct Add1Math {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) { return 1.0f + x; }
};

/**
 * @brief Add 1.0 to a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_add1() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Add1Math, 1 /*ITERATIONS*/>(Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS add-one op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using Add1Srcs = SrcsUnary<Add1Math, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
