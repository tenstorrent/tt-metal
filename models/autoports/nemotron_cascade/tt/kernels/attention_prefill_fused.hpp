// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_state.hpp"

namespace cascade_prefill {
// A complete page has no future keys. Retain its 32 x 128 QK
// product in FP32 DEST through the maximum and exponential. Only
// the probabilities that feed P @ V are materialized in L1.
template <uint32_t q, uint32_t k, uint32_t scores, uint32_t factor, uint32_t scale>
inline void score_page(uint32_t state, uint32_t next, bool initial) {
    cb_wait_front(k, 16);
    if (!initial) {
        cb_wait_front(state, heads);
        cb_reserve_back(factor, heads);
    }
    cb_reserve_back(scores, heads * 4);
    cb_reserve_back(next, heads);
    cb_reserve_back(next + 1, heads);
    pack_reconfig_data_format(scores);
    for (uint32_t h = 0; h < heads; ++h) {
        reconfig_data_format(k, q);
        matmul_block_init(q, k, true, 4, 1, 4);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) {
            matmul_block(q, k, h * 4 + i, i * 4, 0, true, 4, 1, 4);
        }
        binary_max_tile_init();
        binary_max_tile(0, 1, 4);
        binary_max_tile(4, 2, 4);
        binary_max_tile(4, 3, 4);
        sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
        sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_ROW>(4);
        if (!initial) {
            reconfig_data_format_srca(state);
            copy_init(state);
            copy_tile(state, h, 5);
            binary_max_tile_init();
            binary_max_tile(4, 5, 4, VectorMode::C);
        }
        sfpu_bcast_col_init();
        for (uint32_t j = 0; j < 4; ++j) {
            sfpu_sub_bcast_col(j, 4);
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_unary_tile(j, scale);
        }
        exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
        for (uint32_t j = 0; j < 4; ++j) {
            exp_tile<false, false, InputClamping::ClampToNegative, 32>(j, VectorMode::None);
        }
        if (!initial) {
            sub_binary_tile_init();
            sub_binary_tile(5, 4, 5, VectorMode::C);
            binop_with_scalar_tile_init();
            mul_unary_tile(5, scale, VectorMode::C);
            exp_tile_init<false>();
            MATH((exp_tile_first_column<false, 0x3F80>(5)));
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(4, next);
        if (!initial) {
            pack_tile(5, factor);
        }
        PACK((llk_pack_relu_config(ReluConfig::zero())));
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(j, scores);
        }
        pack_tile<true>(0, next + 1, h);
        PACK((llk_pack_reconfig_l1_acc(1)));
        for (uint32_t j = 1; j < 4; ++j) {
            pack_tile<true>(j, next + 1, h);
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        PACK((llk_pack_relu_config(ReluConfig::none())));
        tile_regs_release();
    }
    cb_pop_front(k, 16);
    if (!initial) {
        cb_pop_front(state, heads);
        cb_push_back(factor, heads);
    }
    cb_push_back(scores, heads * 4);
    cb_push_back(next, heads);
    cb_push_back(next + 1, heads);
}

// Keep the P @ V product in DEST while applying the rescaled
// numerator from the preceding pages. Apply the same rescaling to
// the full tile of column sums before their final row reduction.
template <uint32_t scores, uint32_t v, uint32_t factor>
inline void output_page(uint32_t state, uint32_t next, bool initial) {
    const auto old = state + 2, out = next + 2;
    cb_wait_front(v, 16);
    cb_wait_front(scores, heads * 4);
    if (!initial) {
        cb_wait_front(factor, heads);
        cb_wait_front(old, heads * 4);
    }
    cb_reserve_back(out, heads * 4);
    pack_reconfig_data_format(out);
    for (uint32_t h = 0; h < heads; ++h) {
        reconfig_data_format(v, scores);
        matmul_block_init(scores, v, false, 4, 1, 4);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) {
            matmul_block(scores, v, h * 4 + i, i * 4, 0, false, 4, 1, 4);
        }
        if (!initial) {
            reconfig_data_format_srca(factor);
            copy_init(factor);
            copy_tile(factor, h, 4);
            for (uint32_t j = 0; j < 4; ++j) {
                copy_tile(old, h * 4 + j, 5);
                sfpu_bcast_col_init();
                sfpu_mul_bcast_col(5, 4);
                add_binary_tile_init();
                add_binary_tile(5, j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(j, out);
        }
        tile_regs_release();
    }
    cb_pop_front(v, 16);
    cb_pop_front(scores, heads * 4);
    cb_push_back(out, heads * 4);
    if (!initial) {
        cb_pop_front(old, heads * 4);
        online_mul_add_fp32<heads, 1, true, true>(state + 1, factor, next + 1);
    }
}
}  // namespace cascade_prefill
