// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Same range reduction, coefficients and evaluation order as attention_exp.
template <int N>
inline void ink_exp5() {
#pragma GCC unroll 8
    for (unsigned i = 0; i < N; ++i) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        x = sfpi::max(x, -80.f);
        sfpi::vFloat n = x * 1.44269504089f + 12582912.f;
        sfpi::vFloat r = (n - 12582912.f) * (-0.69314718056f) + x;
        sfpi::vFloat p = r * 0.00836915f + 0.04191751f;
        p = p * r + 0.16666505f;
        p = p * r + 0.49998869f;
        p = p * r + 1.f;
        p = p * r + 1.f;
        sfpi::vInt e = sfpi::as<sfpi::vInt>(n);
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>((e << 23) + sfpi::as<sfpi::vInt>(p));
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
inline void ink_exp5_tile([[maybe_unused]] unsigned tile) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_exp5, (8), tile, VectorMode::RC));
}
}  // namespace ckernel
