// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

/** @brief SiLU math policy, x * sigmoid(x) on @ref SigmoidMath; shared by Dest and SrcS. */
struct SiluMath {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in) { return in * SigmoidMath::apply(in); }
};

/** @brief Math of op::Silu on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Silu, LAYOUT> {
    using type = SiluMath;
};

// SiLU of a Dest span in place.
template <int ITERATIONS = SFPU_ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_silu_() {
    SfpuDestOp<SiluMath, LAYOUT, ITERATIONS>::calculate();
}

// The compute-API entry of _calculate_silu_.
template <int ITERATIONS = SFPU_ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_silu() {
    _calculate_silu_<ITERATIONS, LAYOUT>();
}

}  // namespace sfpu
}  // namespace ckernel
