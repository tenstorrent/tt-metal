// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Accumulate two adjacent bands of four rows. Fold all 128 columns
// down to eight lanes within each row before the horizontal reduction.
// A and B alternate to fill the latency of each data load.
template <bool start>
inline void cascade_page_max_step(uint32_t base) {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    if constexpr (start) {
        TT_SFPLOAD(p_sfpu::LREG0, mode, ADDR_MOD_7, base);
        TT_SFPLOAD(p_sfpu::LREG4, mode, ADDR_MOD_7, base + 4);
    } else {
        TT_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, base);
        TT_SFPLOAD(p_sfpu::LREG5, mode, ADDR_MOD_7, base + 4);
        horizontal_reduce_swap();
    }
    TT_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, base + 2);
    TT_SFPLOAD(p_sfpu::LREG5, mode, ADDR_MOD_7, base + 6);
    horizontal_reduce_swap();
    TT_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, base + 16);
    TT_SFPLOAD(p_sfpu::LREG5, mode, ADDR_MOD_7, base + 20);
    horizontal_reduce_swap();
    TT_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, base + 18);
    TT_SFPLOAD(p_sfpu::LREG5, mode, ADDR_MOD_7, base + 22);
    horizontal_reduce_swap();
}

// Both four-row groups have the maximum in every SFPU lane. Store
// it once for future pages, merge correction and final normalization.
template <uint32_t peak>
inline void cascade_page_center(uint32_t a) {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    TTI_SFPMOV(0, peak, p_sfpu::LREG6, 1);
#pragma GCC unroll 4
    for (uint32_t tile = 0; tile < 4; ++tile) {
        const uint32_t off = a + tile * DEST_TILE_SIZE_RAW;
        TT_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, off);
        TT_SFPLOAD(p_sfpu::LREG2, mode, ADDR_MOD_7, off + 2);
        TT_SFPLOAD(p_sfpu::LREG3, mode, ADDR_MOD_7, off + 16);
        TT_SFPLOAD(p_sfpu::LREG5, mode, ADDR_MOD_7, off + 18);
        TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG1, 0);
        TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG2, 0);
        TTI_SFPADD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG3, 0);
        TTI_SFPADD(p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG5, 0);
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
        TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
        TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
        TTI_SFPMUL(p_sfpu::LREG5, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
        TT_SFPSTORE(p_sfpu::LREG1, mode, ADDR_MOD_7, off);
        TT_SFPSTORE(p_sfpu::LREG2, mode, ADDR_MOD_7, off + 2);
        TT_SFPSTORE(p_sfpu::LREG3, mode, ADDR_MOD_7, off + 16);
        TT_SFPSTORE(p_sfpu::LREG5, mode, ADDR_MOD_7, off + 18);
    }
}

template <uint32_t scale>
inline void cascade_page_max(uint32_t scores, uint32_t peak, uint32_t, bool initial) {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    set_sfpswap_direction<false>();
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, scale >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, scale & 0xffff);
    for (uint32_t pair = 0; pair < 4; ++pair) {
        const uint32_t band = (pair >> 1) * FACE2_BASE + (pair & 1) * 8;
        const uint32_t src = band + scores * DEST_TILE_SIZE_RAW;
        const uint32_t dst = band + peak * DEST_TILE_SIZE_RAW;
        cascade_page_max_step<true>(src);
        cascade_page_max_step<false>(src + DEST_TILE_SIZE_RAW);
        cascade_page_max_step<false>(src + 2 * DEST_TILE_SIZE_RAW);
        cascade_page_max_step<false>(src + 3 * DEST_TILE_SIZE_RAW);
        horizontal_reduce_max();
        if (!initial) {
            // Earlier complete pages stored all eight lanes identically.
            TT_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, dst + DEST_TILE_SIZE_RAW);
            TT_SFPLOAD(p_sfpu::LREG5, mode, ADDR_MOD_7, dst + DEST_TILE_SIZE_RAW + 4);
            horizontal_reduce_swap();
        }
        TT_SFPSTORE(p_sfpu::LREG0, mode, ADDR_MOD_7, dst);
        TT_SFPSTORE(p_sfpu::LREG4, mode, ADDR_MOD_7, dst + 4);
        cascade_page_center<p_sfpu::LREG0>(src);
        cascade_page_center<p_sfpu::LREG4>(src + 4);
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <uint32_t scale>
inline void cascade_page_max(uint32_t scores, uint32_t peak, bool initial) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, cascade_page_max, (scale), scores, peak, scores, VectorMode::None, initial)));
}
}  // namespace ckernel
