// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Keep only the first-column vectors containing the eight query heads.
// Row bands 0..3 and 4..7 alternate. Both inputs arrive in FP32.
template <uint32_t scale>
inline void cascade_merge_factors(uint32_t, uint32_t, uint32_t) {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    constexpr uint32_t child = DEST_TILE_SIZE_RAW;
    constexpr uint32_t output = 2 * DEST_TILE_SIZE_RAW;
    set_sfpswap_direction<false>();
    TTI_SFPLOAD(p_sfpu::LREG0, mode, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG4, mode, ADDR_MOD_7, 4);
    TTI_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, child);
    TTI_SFPLOAD(p_sfpu::LREG5, mode, ADDR_MOD_7, child + 4);
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG2, 0);
    TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG6, 0);
    TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG3, 0);
    TTI_SFPMOV(0, p_sfpu::LREG5, p_sfpu::LREG7, 0);
    horizontal_reduce_swap();
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_neg1, p_sfpu::LREG2, p_sfpu::LREG2, 0);
    TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LCONST_neg1, p_sfpu::LREG6, p_sfpu::LREG6, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_neg1, p_sfpu::LREG3, p_sfpu::LREG3, 0);
    TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LCONST_neg1, p_sfpu::LREG7, p_sfpu::LREG7, 0);
    TTI_SFPSTORE(p_sfpu::LREG0, mode, ADDR_MOD_7, output);
    TTI_SFPSTORE(p_sfpu::LREG4, mode, ADDR_MOD_7, output + 4);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_UPPER, scale >> 16);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, scale & 0xffff);
    TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMUL(p_sfpu::LREG6, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);
    TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPMUL(p_sfpu::LREG7, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG7, 0);
    TTI_SFPSTORE(p_sfpu::LREG2, mode, ADDR_MOD_7, 0);
    TTI_SFPSTORE(p_sfpu::LREG6, mode, ADDR_MOD_7, 4);
    TTI_SFPSTORE(p_sfpu::LREG3, mode, ADDR_MOD_7, child);
    TTI_SFPSTORE(p_sfpu::LREG7, mode, ADDR_MOD_7, child + 4);
}

// Identical instructions to exp_tile_first_column<false,0x3F80>,
// reducing the trip count to two four-row vectors per child.
inline void cascade_exp_eight() { calculate_exponential_polynomial<true, 2, false, 4, true, 0x3F80>(); }
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <uint32_t scale>
inline void cascade_merge_factors() {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, cascade_merge_factors, (scale), 0, 1, 2, VectorMode::None)));
}
inline void cascade_exp_eight(uint32_t tile) {
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, cascade_exp_eight, tile, VectorMode::None)));
}
}  // namespace ckernel
