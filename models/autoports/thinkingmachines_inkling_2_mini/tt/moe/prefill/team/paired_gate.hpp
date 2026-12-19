// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#if !defined(INK_MOE_DIRECT_LOW) || !defined(INK_MOE_W13_COLUMNS) || !defined(INK_MOE_SITU) || \
    !defined(INK_MOE_TEAM) || defined(INK_MOE_FOLD) || defined(INK_HALF_MLP)
#error "Paired W13 requires the two-column ordered team and independent dense low products"
#endif

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Emit two ordinary 16-row tiles. Both weighted terms are still FP32
// here. Keep the same nearest rounding and residual as ink_residual.
template <int N>
inline void paired_terms() {
#pragma GCC unroll 8
    for (unsigned i = 0; i < N; ++i) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[16];
        sfpi::vFloat ar = sfpi::convert<sfpi::vFloat16b>(a, sfpi::RoundMode::Nearest);
        sfpi::vFloat br = sfpi::convert<sfpi::vFloat16b>(b, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = ar;
        sfpi::dst_reg[16] = a - ar;
        sfpi::dst_reg[32] = br;
        sfpi::dst_reg[48] = b - br;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
// Reuse the precise callback over both slots of the paired input.
inline void paired_situ_tile() {
    MATH((SFPU_BINARY_INIT_FN_NO_ARGS(situ_glu, sfpu::ink_situ_init)));
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_situ, (8), 0, 1, 0, VectorMode::RC)));
}

__attribute__((noinline)) inline void paired_terms_tile() {
    binop_with_scalar_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, paired_terms, (8), 0, VectorMode::R));
}
}  // namespace ckernel
