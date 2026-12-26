// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Match the probability exponential for every online scale, including
// the two sides of a tree merge and the correction on a masked page.
// Four iterations per face cover the eight live rows in decode.
template <uint32_t vectors>
inline void cascade_exp_column(uint32_t tile) {
    exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
    exp_tile<false, false, InputClamping::ClampToNegative, vectors>(tile, VectorMode::C);
}

template <uint32_t scale, uint32_t vectors = 8>
inline void cascade_factor(uint32_t old_peak, uint32_t peak, uint32_t factor, uint32_t count) {
#ifdef CASCADE_UNITY
    cb_wait_front(old_peak, count);
    cb_wait_front(peak, count);
    cb_reserve_back(factor, count);
    pack_reconfig_data_format(factor);
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        sdpa_load_fp32(old_peak, i, 0);
        sdpa_load_fp32(peak, i, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0, VectorMode::C);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale, VectorMode::C);
        cascade_exp_column<vectors>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, factor);
        tile_regs_release();
    }
    cb_push_back(factor, count);
#else
    sub_exp_block<scale>(old_peak, peak, factor, count);
#endif
}
