// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_dest.h"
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

/** @brief Math of op::Add1 on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Add1, LAYOUT> {
    using type = Add1Math;
};

// Add 1.0 to a Dest span in place.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_add1() {
    SfpuDestOp<Add1Math, LAYOUT, ITERATIONS>::calculate();
}

}  // namespace sfpu
}  // namespace ckernel
