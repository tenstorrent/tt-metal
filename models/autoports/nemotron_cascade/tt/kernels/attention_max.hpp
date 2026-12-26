// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Accumulate two adjacent bands of four rows. Fold all 128 columns
// down to eight lanes within each row before the horizontal reduction.
// A and B alternate to fill the latency of each data load.
template <bool start, uint32_t base>
inline void cascade_page_max_step() {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    if constexpr (start) {
        TTI_SFPLOAD(p_sfpu::LREG0, mode, ADDR_MOD_7, base);
        TTI_SFPLOAD(p_sfpu::LREG4, mode, ADDR_MOD_7, base + 4);
    } else {
        TTI_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, base);
        TTI_SFPLOAD(p_sfpu::LREG5, mode, ADDR_MOD_7, base + 4);
        horizontal_reduce_swap();
    }
    TTI_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, base + 2);
    TTI_SFPLOAD(p_sfpu::LREG5, mode, ADDR_MOD_7, base + 6);
    horizontal_reduce_swap();
    TTI_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, base + 16);
    TTI_SFPLOAD(p_sfpu::LREG5, mode, ADDR_MOD_7, base + 20);
    horizontal_reduce_swap();
    TTI_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, base + 18);
    TTI_SFPLOAD(p_sfpu::LREG5, mode, ADDR_MOD_7, base + 22);
    horizontal_reduce_swap();
}

// Both four-row groups have the maximum in every SFPU lane. Store
// it once for future pages, merge correction and final normalization.
template <uint32_t off>
inline void cascade_center_vector() {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    TTI_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, off);
    TTI_SFPLOAD(p_sfpu::LREG2, mode, ADDR_MOD_7, off + 2);
    TTI_SFPLOAD(p_sfpu::LREG3, mode, ADDR_MOD_7, off + 16);
    TTI_SFPLOAD(p_sfpu::LREG5, mode, ADDR_MOD_7, off + 18);
    TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG1, 0);
    TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG2, 0);
    TTI_SFPADD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG3, 0);
    TTI_SFPADD(p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG5, 0);
    TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPMUL(p_sfpu::LREG5, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
    TTI_SFPSTORE(p_sfpu::LREG1, mode, ADDR_MOD_7, off);
    TTI_SFPSTORE(p_sfpu::LREG2, mode, ADDR_MOD_7, off + 2);
    TTI_SFPSTORE(p_sfpu::LREG3, mode, ADDR_MOD_7, off + 16);
    TTI_SFPSTORE(p_sfpu::LREG5, mode, ADDR_MOD_7, off + 18);
}

template <uint32_t peak, uint32_t a>
inline void cascade_page_center() {
    TTI_SFPMOV(0, peak, p_sfpu::LREG6, 1);
    cascade_center_vector<a>();
    cascade_center_vector<a + DEST_TILE_SIZE_RAW>();
    cascade_center_vector<a + 2 * DEST_TILE_SIZE_RAW>();
    cascade_center_vector<a + 3 * DEST_TILE_SIZE_RAW>();
}

template <uint32_t scale, uint32_t first_tile>
inline void cascade_page_max(uint32_t, uint32_t, uint32_t, bool initial) {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    set_sfpswap_direction<false>();
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, scale >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, scale & 0xffff);
#ifdef CASCADE_FUSED_GQA
    constexpr uint32_t row_pairs = 1;
#else
    constexpr uint32_t row_pairs = 4;
#endif
    for (uint32_t pair = 0; pair < row_pairs; ++pair) {
        constexpr uint32_t src = first_tile * DEST_TILE_SIZE_RAW;
        constexpr uint32_t dst = (4 - first_tile) * DEST_TILE_SIZE_RAW;
        cascade_page_max_step<true, src>();
        cascade_page_max_step<false, src + DEST_TILE_SIZE_RAW>();
        cascade_page_max_step<false, src + 2 * DEST_TILE_SIZE_RAW>();
        cascade_page_max_step<false, src + 3 * DEST_TILE_SIZE_RAW>();
        horizontal_reduce_max();
        if (!initial) {
            // Earlier complete pages stored all eight lanes identically.
            TTI_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, dst + DEST_TILE_SIZE_RAW);
            TTI_SFPLOAD(p_sfpu::LREG5, mode, ADDR_MOD_7, dst + DEST_TILE_SIZE_RAW + 4);
#ifdef CASCADE_FIXED_PEAK
            // Keep the old peak for the delayed exponential. The same
            // FP32 subtraction and multiplication remain separate.
            TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG2, 0);
            TTI_SFPMOV(0, p_sfpu::LREG5, p_sfpu::LREG3, 0);
            horizontal_reduce_swap();
            TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_neg1, p_sfpu::LREG2, p_sfpu::LREG2, 0);
            TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LCONST_neg1, p_sfpu::LREG3, p_sfpu::LREG3, 0);
            TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
            TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
            TTI_SFPSTORE(p_sfpu::LREG2, mode, ADDR_MOD_7, dst + DEST_TILE_SIZE_RAW);
            TTI_SFPSTORE(p_sfpu::LREG3, mode, ADDR_MOD_7, dst + DEST_TILE_SIZE_RAW + 4);
#else
            horizontal_reduce_swap();
#endif
        }
        TTI_SFPSTORE(p_sfpu::LREG0, mode, ADDR_MOD_7, dst);
        TTI_SFPSTORE(p_sfpu::LREG4, mode, ADDR_MOD_7, dst + 4);
        cascade_page_center<p_sfpu::LREG0, src>();
        cascade_page_center<p_sfpu::LREG4, src + 4>();
        // The next pair starts at rows 8, 32 and 40 relative to
        // face zero. CalculationScope clears the offsets at exit.
        TTI_INCRWC(0, 8, 0, 0);
        if (pair == 1) {
            TTI_INCRWC(0, 8, 0, 0);
            TTI_INCRWC(0, 8, 0, 0);
        }
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <uint32_t scale>
inline void cascade_page_max(uint32_t scores, uint32_t peak, bool initial) {
    if (scores == 0) {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            cascade_page_max,
            (scale, 0),
            scores,
            peak,
            scores,
            VectorMode::None,
            initial)));
    } else {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            cascade_page_max,
            (scale, 4),
            scores,
            peak,
            scores,
            VectorMode::None,
            initial)));
    }
}
}  // namespace ckernel
