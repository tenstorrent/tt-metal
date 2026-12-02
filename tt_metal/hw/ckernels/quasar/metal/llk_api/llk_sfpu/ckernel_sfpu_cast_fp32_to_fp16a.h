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

/** @brief Round-to-Float16a math policy, shared by Dest and SrcS. */
struct CastFp32ToFp16aMath {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) {
        return sfpi::convert<sfpi::vFloat16a>(x, sfpi::RoundMode::Nearest);
    }
};

/** @brief Math of op::CastFp32ToFp16a on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::CastFp32ToFp16a, LAYOUT> {
    using type = CastFp32ToFp16aMath;
};

// Round a Dest span to Float16a precision in place.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void cast_fp32_to_fp16a() {
    SfpuDestOp<CastFp32ToFp16aMath, LAYOUT, ITERATIONS>::calculate();
}

}  // namespace sfpu
}  // namespace ckernel
