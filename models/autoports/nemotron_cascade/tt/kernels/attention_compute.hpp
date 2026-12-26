// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_common.hpp"
#define EXP_APPROX_MODE 0
#define SDPA_FP32_ONLINE_STATE 1
#define SDPA_FP32_SCORE_MATH 1
#define SDPA_FP32_ONLINE_BF16_OUTPUT 1
#include "attention_state.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"

#ifndef GQA_PROBE
#define GQA_PROBE 0
#endif
namespace cascade_attention {
constexpr uint32_t scale = 0x3db504f3;  // 1/sqrt(128) as float32.
constexpr uint32_t q = 11, k = 13, v = 14, mask = 15, scores = 16;
constexpr uint32_t f = 26, child_f = 27;

#if (GQA_PROBE & 4)
// Decode has eight live query heads in rows 0..7. The upper two faces
// contain every live score. Keep the exact FP32 exponential, but load a
// shared broadcast maximum per pair of columns and skip the lower faces.
inline void probabilities(uint32_t maximum, uint32_t sum) {
    cb_wait_front(scores, 4);
    cb_wait_front(maximum, 1);
    cb_reserve_back(sum, 1);
    PACK((llk_pack_relu_config(ReluConfig::zero())));
    for (uint32_t u = 0; u < 2; ++u) {
        tile_regs_acquire();
        sdpa_load_fp32(scores, 0, 0);
        sdpa_load_fp32(scores, 1, 1);
        sdpa_load_fp32<BroadcastType::COL>(maximum, 0, 2);
        sub_binary_tile_init();
        sub_binary_tile(0, 2, 0, VectorMode::R);
        sub_binary_tile(1, 2, 1, VectorMode::R);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale, VectorMode::R);
        mul_unary_tile(1, scale, VectorMode::R);
        exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
        exp_tile<false, false, InputClamping::ClampToNegative, 8>(0, VectorMode::R);
        exp_tile<false, false, InputClamping::ClampToNegative, 8>(1, VectorMode::R);
        tile_regs_commit();
        cb_pop_front(scores, 2);
        cb_reserve_back(scores, 2);
        tile_regs_wait();
        pack_reconfig_data_format(scores);
        pack_tile(0, scores);
        pack_tile(1, scores);
        cb_push_back(scores, 2);
        pack_reconfig_data_format(sum);
        if (u) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        pack_tile<true>(0, sum, 0);
        if (!u) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        pack_tile<true>(1, sum, 0);
        tile_regs_release();
        PACK((llk_pack_reconfig_l1_acc(0)));
    }
    cb_push_back(sum, 1);
    PACK((llk_pack_relu_config(ReluConfig::none())));
}

#endif
// Alternate the producer and consumer banks instead of copying all six
// FP32 tiles back to a fixed address after every cache page and merge.
inline void page_step(bool first, bool masked, uint32_t m, uint32_t new_m) {
    const uint32_t new_l = new_m + 1, new_o = new_m + 2;
    reconfig_data_format(k, q);
    pack_reconfig_data_format(scores);
    matmul_blocks(q, k, scores, 1, 4, 4, 1, 1, 4, 1, 4, true);
    if (masked) {
        add_mask_block_fp32(scores, mask, 4);
        cb_pop_front(mask, 4);
    }
    reduce_max_row_fp32<scores, 1>(new_m, m, 4, !first);
#if (GQA_PROBE & 4)
    reconfig_data_format(scores, new_m);
    pack_reconfig_data_format(scores);
    probabilities(new_m, new_l);
#else
    reconfig_data_format(scores, new_m);
    pack_reconfig_data_format(scores);
    sub_exp_block_bcast_cols_inplace<scores, 1, scale, true, true, VectorMode::RC>(new_m, new_l, 4);
#endif
    online_reduce_sum_fp32(new_l, 1);
    reconfig_data_format(v, scores);
    pack_reconfig_data_format(new_o);
    matmul_blocks(scores, v, new_o, 1, 4, 4, 1, 1, 4, 1, 4, false);
    cb_pop_front(scores, 4);
    if (!first) {
#if (GQA_PROBE & 8)
        sub_exp_block<scale>(m, new_m, f, 1);
        cb_pop_front(m, 1);
        cascade_state::accumulate<1, VectorMode::R>(m, f, new_m);
#else
        sub_exp_block<scale>(m, new_m, f, 1);
        cb_pop_front(m, 1);
        online_mul_add_fp32<1, 1, true, false>(m + 1, f, new_l);
        online_mul_add_fp32<1, 4, true, true>(m + 2, f, new_o);
#endif
    }
}

__attribute__((noinline, noclone)) void merge_child(uint32_t m, uint32_t new_m, uint32_t child_m = 23) {
    const uint32_t child_l = child_m + 1, child_o = child_m + 2;
    const uint32_t l = m + 1, o = m + 2, new_l = new_m + 1, new_o = new_m + 2;
#if (GQA_PROBE & 2)
    // The denominator and four numerator tiles use the same two
    // factors. Multiply both halves in one DEST acquisition and pack
    // once, without materializing a full scaled partial in L1.
    // Derive the new maximum and both factors from the same two
    // previous maxima. Only the first column of each tile is used.
    cb_wait_front(m, 1);
    cb_wait_front(child_m, 1);
    cb_reserve_back(new_m, 1);
    cb_reserve_back(f, 1);
    cb_reserve_back(child_f, 1);
    reconfig_data_format_srca(m);
    copy_init(m);
    pack_reconfig_data_format(new_m);
    tile_regs_acquire();
    copy_tile(m, 0, 0);
    copy_tile(child_m, 0, 1);
    binary_max_tile_init();
    binary_max_tile(0, 1, 2, VectorMode::C);
    sub_binary_tile_init();
    sub_binary_tile(0, 2, 0, VectorMode::C);
    sub_binary_tile(1, 2, 1, VectorMode::C);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, scale, VectorMode::C);
    mul_unary_tile(1, scale, VectorMode::C);
    exp_tile_init<false>();
    MATH((exp_tile_first_column<false, 0x3F80>(0)));
    MATH((exp_tile_first_column<false, 0x3F80>(1)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(2, new_m);
    pack_tile(0, f);
    pack_tile(1, child_f);
    tile_regs_release();
    cb_push_back(new_m, 1);
    cb_push_back(f, 1);
    cb_push_back(child_f, 1);
#else
    // The denominator and four numerator tiles use the same two
    // factors. Multiply both halves in one DEST acquisition and pack
    // once, without materializing a full scaled partial in L1.
    reconfig_data_format_srca(m);
    pack_reconfig_data_format(new_m);
    max_block<VectorMode::C>(m, child_m, new_m, 1);
    sub_exp_block<scale>(m, new_m, f, 1);
    sub_exp_block<scale>(child_m, new_m, child_f, 1);
#endif
    cb_wait_front(f, 1);
    cb_wait_front(child_f, 1);
    cb_wait_front(l, 1);
    cb_wait_front(child_l, 1);
    cb_wait_front(o, 4);
    cb_wait_front(child_o, 4);
    cb_reserve_back(new_l, 1);
    cb_reserve_back(new_o, 4);
    reconfig_data_format_srca(l);
    copy_init(l);
    pack_reconfig_data_format(new_l);
    for (uint32_t j = 0; j < 5; ++j) {
        tile_regs_acquire();
        const uint32_t tile = j ? j - 1 : 0;
        copy_tile(j ? o : l, tile, 0);
        copy_tile(f, 0, 1);
        copy_tile(j ? child_o : child_l, tile, 2);
        copy_tile(child_f, 0, 3);
        sfpu_bcast_col_init();
        sfpu_mul_bcast_col(0, 1, VectorMode::R);
        sfpu_mul_bcast_col(2, 3, VectorMode::R);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0, VectorMode::R);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, j ? new_o : new_l);
        tile_regs_release();
    }
    cb_push_back(new_l, 1);
    cb_push_back(new_o, 4);
    cb_pop_front(l, 1);
    cb_pop_front(child_l, 1);
    cb_pop_front(o, 4);
    cb_pop_front(child_o, 4);
    cb_pop_front(f, 1);
    cb_pop_front(child_f, 1);
    cb_pop_front(m, 1);
    cb_pop_front(child_m, 1);
}
__attribute__((noinline, noclone)) void stack_push(uint32_t state, uint32_t saved) {
    reconfig_data_format_srca(state);
    pack_reconfig_data_format(saved);
    move_block<true>(state, saved, 1);
    move_block<true>(state + 1, saved + 1, 1);
    move_block<true>(state + 2, saved + 2, 4);
}
}  // namespace cascade_attention

inline void mixer(uint32_t core) {
    using namespace cascade_attention;
    cb_wait_front(10, 1);
    const uint32_t pos = read_tile_value(10, 0, 0);
    cb_pop_front(10, 1);
    const uint32_t lane = core % group, pages = pages_for(pos), n = workers(pages);
    cb_wait_front(4, 40);
    if (lane < n) {
        cb_wait_front(q, 4);
        matmul_init(q, k);
        uint32_t state = 20;
        const auto width = span(pages);
        const auto end = stop(pages, lane);
        for (uint32_t leaf = lane * width; leaf < end; ++leaf) {
            state = 20;
            for (uint32_t page = leaf; page < pages; page += 96) {
                page_step(page == leaf, page == pages - 1 && pos % 128 != 127, state, 37 - state);
                state = 37 - state;
            }
            for (uint32_t stride = 1, level = 0; stride < width; stride *= 2, ++level) {
                const uint32_t saved = 37 + level * 3;
                if (leaf & stride) {
                    merge_child(saved, 37 - state, state);
                    state = 37 - state;
                } else if (leaf + 1 < end) {
                    stack_push(state, saved);
                    break;
                }
            }
        }
        cb_pop_front(q, 4);
        for (uint32_t stride = 1; stride < n; stride *= 2) {
            if (lane & stride) {
                break;
            }
            if (lane + stride < n) {
                merge_child(state, 37 - state);
                state = 37 - state;
            }
        }
        if (lane == 0) {
            const uint32_t m = state, l = m + 1, o = m + 2;
            reconfig_data_format(l, l);
            pack_reconfig_data_format(l);
            recip_block_inplace(l, 1);
            online_mul_add_fp32<1, 4, false, true, true>(o, l, 28);
            cb_pop_front(m, 1);
        } else {
            // Signal only after the final state has been packed.
            cb_reserve_back(29, 1);
            cb_push_back(29, 1);
        }
        reconfig_data_format(3, 5);
        pack_reconfig_data_format(6);
    }
    cb_pop_front(4, 40);
}
