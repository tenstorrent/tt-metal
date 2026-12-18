// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool Split>
inline void ink_residual() {
    // VectorMode::R visits the top two faces. Their low BF16 components
    // occupy the corresponding lanes in the bottom two faces.
#pragma GCC unroll 8
    for (unsigned d = 0; d < 8; ++d) {
        sfpi::vFloat high = sfpi::dst_reg[0];
        if constexpr (Split) {
#ifdef INK_MOE_FINE_A
#if !defined(INK_MOE_PLANES) || !defined(INK_MOE_LOW_A)
#error "INK_MOE_FINE_A needs separate product classes and low activation storage"
#endif
            // Truncate only bit zero. Keep the next 15 bits in a
            // second BF16 word with exponent in the range 64..191.
            sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(high);
            sfpi::vUInt code = ((bits & 0x8000u) | ((bits & 0x7ffeu) >> 1)) + 0x2000u;
            sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(bits & 0xffff0000u);
            sfpi::dst_reg[16] = sfpi::as<sfpi::vFloat>(code << 16);
#else
            sfpi::vFloat rounded = sfpi::convert<sfpi::vFloat16b>(high, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[0] = rounded;
            sfpi::dst_reg[16] = high - rounded;
#endif
        } else {
            sfpi::vFloat low = sfpi::dst_reg[16];
            sfpi::dst_reg[0] = high + low;
        }
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <bool Split>
inline void ink_residual_tile([[maybe_unused]] uint32_t tile) {
    binop_with_scalar_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_residual, (Split), tile, VectorMode::R));
}
}  // namespace ckernel
