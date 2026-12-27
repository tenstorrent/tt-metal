// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "attention_max.hpp"

namespace cascade_attention {
// Use four slots for every QK tile and two for the previous and
// current peak. Only complete pages reach this path. All previous
// maxima are therefore broadcast across the eight active lanes.
inline void complete_scores(bool first, uint32_t state, uint32_t next) {
    cb_wait_front(k, cascade_query::key_tiles);
    if (!first) {
        cb_wait_front(state, 1);
        cb_reserve_back(f, 1);
    }
    cb_reserve_back(scores, 4);
    cb_reserve_back(next, 1);
    cb_reserve_back(next + 1, 1);
    pack_reconfig_data_format(scores);
    reconfig_data_format(k, q);
    matmul_block_init<true>(q, k, true, 4, 1, 4);
    tile_regs_acquire();
    cascade_query::product<1>(q, k, 0, 0);
    if (!first) {
        reconfig_data_format_srca(state);
        copy_init(state);
        copy_tile(state, 0, 5);
    }
    binary_max_tile_init();
    ckernel::cascade_page_max<scale>(0, 4, first);
    if (!first) {
        sub_binary_tile_init();
        sub_binary_tile(5, 4, 5, VectorMode::C);
        binop_with_scalar_tile_init();
        mul_unary_tile(5, scale, VectorMode::C);
#ifdef CASCADE_UNITY
        cascade_exp_column<4>(5);
#else
        exp_tile_init<false>();
        MATH((exp_tile_first_column<false, 0x3F80>(5)));
#endif
    }
    exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
    for (uint32_t t = 0; t < 4; ++t) {
        exp_tile<false, false, InputClamping::ClampToNegative, 4>(t, VectorMode::R);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(4, next);
    if (!first) {
        pack_tile(5, f);
    }
    PACK((llk_pack_relu_config(ReluConfig::zero())));
    for (uint32_t t = 0; t < 4; ++t) {
        pack_tile(t, scores);
    }
    pack_tile<true>(0, next + 1, 0);
    PACK((llk_pack_reconfig_l1_acc(1)));
    for (uint32_t t = 1; t < 4; ++t) {
        pack_tile<true>(t, next + 1, 0);
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
    PACK((llk_pack_relu_config(ReluConfig::none())));
    tile_regs_release();
    cb_pop_front(k, cascade_query::key_tiles);
    if (!first) {
        cb_pop_front(state, 1);
        cb_push_back(f, 1);
    }
    cb_push_back(scores, 4);
    cb_push_back(next, 1);
    cb_push_back(next + 1, 1);
    reconfig_data_format(scores, next);
    online_reduce_sum_fp32(next + 1, 1);
}
}  // namespace cascade_attention
