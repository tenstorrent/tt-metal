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

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void cast_fp32_to_fp16a() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        x = sfpi::convert<sfpi::vFloat16a>(x, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = x;
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
