// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"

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

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_add1() {
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat val = dst_reg[0];
        dst_reg[0] = 1.0f + val;
        dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
