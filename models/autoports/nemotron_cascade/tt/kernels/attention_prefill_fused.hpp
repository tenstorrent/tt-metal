// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Apply the online correction to one or two tiles sharing the
// same factor. The separate multiply and add match prior rounding.
template <uint32_t tiles>
inline void cascade_rescale_add(uint32_t previous, uint32_t factor, uint32_t current) {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
#ifdef CASCADE_FUSED_GQA
    constexpr uint32_t row_bands = 2;
#else
    constexpr uint32_t row_bands = 8;
#endif
    for (uint32_t band = 0; band < row_bands; ++band) {
        const uint32_t off = (band >> 2) * FACE2_BASE + (band & 3) * ROW_BAND_STRIDE;
        const uint32_t src = off + previous * DEST_TILE_SIZE_RAW;
        TT_SFPLOAD(LREG_BCAST, mode, ADDR_MOD_7, off + factor * DEST_TILE_SIZE_RAW);
        TTI_REPLAY(REPLAY_SLOT_BROADCAST, REPLAY_LEN_BROADCAST, 0, 0);
        _broadcast_stage3_with_data_prefetch_(src, src + 2, src + 16, src + 18);
#pragma GCC unroll 2
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            if (tile) {
                const uint32_t a = src + tile * DEST_TILE_SIZE_RAW;
                TT_SFPLOAD(LREG_DATA0, mode, ADDR_MOD_7, a);
                TT_SFPLOAD(LREG_DATA1, mode, ADDR_MOD_7, a + 2);
                TT_SFPLOAD(LREG_DATA2, mode, ADDR_MOD_7, a + 16);
                TT_SFPLOAD(LREG_DATA3, mode, ADDR_MOD_7, a + 18);
            }
            const uint32_t output = off + (current + tile) * DEST_TILE_SIZE_RAW;
            TTI_SFPMUL(LREG_DATA0, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA0, 0);
            TTI_SFPMUL(LREG_DATA1, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA1, 0);
            TTI_SFPMUL(LREG_DATA2, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA2, 0);
            TTI_SFPMUL(LREG_DATA3, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA3, 0);
            TT_SFPLOAD(LREG_TMP, mode, ADDR_MOD_7, output);
            TT_SFPLOAD(p_sfpu::LREG7, mode, ADDR_MOD_7, output + 2);
            TTI_SFPADD(LREG_DATA0, p_sfpu::LCONST_1, LREG_TMP, LREG_DATA0, 0);
            TTI_SFPADD(LREG_DATA1, p_sfpu::LCONST_1, p_sfpu::LREG7, LREG_DATA1, 0);
            TT_SFPLOAD(LREG_TMP, mode, ADDR_MOD_7, output + 16);
            TT_SFPLOAD(p_sfpu::LREG7, mode, ADDR_MOD_7, output + 18);
            TTI_SFPADD(LREG_DATA2, p_sfpu::LCONST_1, LREG_TMP, LREG_DATA2, 0);
            TTI_SFPADD(LREG_DATA3, p_sfpu::LCONST_1, p_sfpu::LREG7, LREG_DATA3, 0);
            TT_SFPSTORE(LREG_DATA0, mode, ADDR_MOD_7, output);
            TT_SFPSTORE(LREG_DATA1, mode, ADDR_MOD_7, output + 2);
            TT_SFPSTORE(LREG_DATA2, mode, ADDR_MOD_7, output + 16);
            TT_SFPSTORE(LREG_DATA3, mode, ADDR_MOD_7, output + 18);
        }
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <uint32_t tiles>
inline void cascade_rescale_add(uint32_t current) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, cascade_rescale_add, (tiles), 5, 4, current, VectorMode::None)));
}
}  // namespace ckernel

#ifdef CASCADE_FIXED_PEAK
#include "attention_prefill_peak.hpp"
#else
#ifndef CASCADE_FUSED_GQA
#include "attention_prefill_overlap.hpp"
#endif
namespace cascade_prefill {
#ifdef CASCADE_FUSED_GQA
constexpr uint32_t heads = 1;
#endif
// Keep the P @ V product in DEST while applying the rescaled
// numerator from the preceding pages. Apply the same rescaling to
// the full tile of column sums before their final row reduction.
template <uint32_t scores, uint32_t v, uint32_t factor>
inline void output_page(uint32_t state, uint32_t next, bool initial) {
    const auto old = state + 2, out = next + 2;
    cb_wait_front(v, cascade_query::value_tiles);
    cb_wait_front(scores, heads * 4);
    if (!initial) {
        cb_wait_front(factor, heads);
        cb_wait_front(old, heads * 4);
        cb_wait_front(state + 1, heads);
        cb_wait_front(next + 1, heads);
    }
    cb_reserve_back(out, heads * 4);
    pack_reconfig_data_format(out);
    for (uint32_t h = 0; h < heads; ++h) {
#ifdef GQA_PAIRED_PV
        cascade_query::paired_value(scores, v, h, out);
#else
        reconfig_data_format(v, scores);
        matmul_block_init<true>(scores, v, false, 4, 1, 4);
        tile_regs_acquire();
        cascade_query::value_product(scores, v, h * 4, 0);
#endif
        if (!initial) {
            reconfig_data_format_srca(factor);
            copy_init(factor);
            copy_tile(factor, h, 4);
            for (uint32_t j = 0; j < 4; j += 2) {
                copy_tile(old, h * 4 + j, 5);
                copy_tile(old, h * 4 + j + 1, 6);
                sfpu_bcast_col_init();
                ckernel::cascade_rescale_add<2>(j);
            }
            // Slots 5 and 6 retire after the last numerator update.
            copy_tile(state + 1, h, 5);
            copy_tile(next + 1, h, 6);
            sfpu_bcast_col_init();
            ckernel::cascade_rescale_add<1>(6);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(j, out);
        }
        if (!initial) {
            pack_tile(6, next + 1);
        }
        tile_regs_release();
    }
    cb_pop_front(v, cascade_query::value_tiles);
    cb_pop_front(scores, heads * 4);
    cb_push_back(out, heads * 4);
    if (!initial) {
        cb_pop_front(old, heads * 4);
        cb_pop_front(state + 1, heads);
        cb_pop_front(factor, heads);
        cb_pop_front(next + 1, heads);
        cb_reserve_back(next + 1, heads);
        cb_push_back(next + 1, heads);
    }
}
}  // namespace cascade_prefill
#endif
