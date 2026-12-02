// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_recip.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

/** @brief Identity math policy, shared by Dest and SrcS. */
struct IdentityMath {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) { return x; }
};

/** @brief Math of op::Identity on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Identity, LAYOUT> {
    using type = IdentityMath;
};

// Load and store a Dest span in place; LAYOUT Default lets the HW derive the format from the ALU config.
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_identity() {
    SfpuDestOp<IdentityMath, LAYOUT, ITERATIONS>::calculate();
}

// Load and store a Dest span of unsigned integers in place.
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_identity_uint() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vUInt v = dst_reg[0];
        dst_reg[0] = v;
        dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
