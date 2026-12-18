// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool Split>
inline void ink_full_residual() {
    // Each high tile is followed by a full tile of low BF16 terms.
    // Keep identical round points to the decoder's half-tile split.
#pragma GCC unroll 8
    for (unsigned d = 0; d < 8; ++d) {
        sfpi::vFloat high = sfpi::dst_reg[0];
        if constexpr (Split) {
            sfpi::vFloat rounded = sfpi::convert<sfpi::vFloat16b>(high, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[0] = rounded;
            sfpi::dst_reg[32] = high - rounded;
        } else {
            sfpi::vFloat low = sfpi::dst_reg[32];
            sfpi::dst_reg[0] = high + low;
        }
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <bool Split>
inline void ink_full_residual_tile([[maybe_unused]] uint32_t tile) {
    binop_with_scalar_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_full_residual, (Split), tile, VectorMode::RC));
}
}  // namespace ckernel
