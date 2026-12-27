// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_common.hpp"
#define EXP_APPROX_MODE 0
#define SDPA_FP32_ONLINE_STATE 1
#define SDPA_FP32_SCORE_MATH 1
#define SDPA_FP32_ONLINE_BF16_OUTPUT 1
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"
#include "attention_correction.hpp"
#include "attention_output.hpp"
#include "attention_query_compute.hpp"

#include "attention_pair.hpp"
#include "attention_state.hpp"
namespace cascade_attention {
constexpr uint32_t scale = 0x3db504f3;  // 1/sqrt(128) as float32.
constexpr uint32_t q = 11, k = 13, v = 14, mask = 15, scores = 16;
constexpr uint32_t f = 26;
#if defined(CASCADE_UNITY) && CASCADE_UNITY == 2
constexpr uint32_t factor_vectors = 8;
#else
constexpr uint32_t factor_vectors = 4;
#endif

#ifdef CASCADE_FUSED_GQA
}  // namespace cascade_attention
#include "attention_scores.hpp"
#include "attention_prefill_fused.hpp"
namespace cascade_attention {
#endif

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
        sub_binary_tile<ckernel::DstRoundingMode::Default, true, 4>(0, 2, 0, VectorMode::R);
        sub_binary_tile<ckernel::DstRoundingMode::Default, true, 4>(1, 2, 1, VectorMode::R);
        binop_with_scalar_tile_init();
        mul_unary_tile<true, 4>(0, scale, VectorMode::R);
        mul_unary_tile<true, 4>(1, scale, VectorMode::R);
        exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
        exp_tile<false, false, InputClamping::ClampToNegative, 4>(0, VectorMode::R);
        exp_tile<false, false, InputClamping::ClampToNegative, 4>(1, VectorMode::R);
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

// Alternate the producer and consumer banks instead of copying all six
// FP32 tiles back to a fixed address after every cache page and merge.
inline void page_step(bool first, bool masked, uint32_t m, uint32_t new_m) {
    const uint32_t new_l = new_m + 1, new_o = new_m + 2;
#ifdef CASCADE_FUSED_GQA
    if (!masked) {
        complete_scores(first, m, new_m);
    } else
#endif
    {
        reconfig_data_format(k, q);
        pack_reconfig_data_format(scores);
        cascade_query::materialize<1>(q, k, scores);
        if (masked) {
            add_mask_block_fp32(scores, mask, 4);
            cb_pop_front(mask, 4);
        }
        reduce_max_row_fp32<scores, 1>(new_m, m, 4, !first);
        reconfig_data_format(scores, new_m);
        pack_reconfig_data_format(scores);
        probabilities(new_m, new_l);
        online_reduce_sum_fp32(new_l, 1);
#ifdef CASCADE_FUSED_GQA
        if (!first) {
            cascade_factor<scale, factor_vectors>(m, new_m, f, 1);
            cb_pop_front(m, 1);
        }
#endif
    }
#ifdef CASCADE_FUSED_GQA
    cascade_prefill::output_page<scores, v, f>(m, new_m, first);
#else
    reconfig_data_format(v, scores);
    pack_reconfig_data_format(new_o);
    matmul_blocks(scores, v, new_o, 1, 4, 4, 1, 1, 4, 1, 4, false);
    cb_pop_front(scores, 4);
    if (!first) {
        cascade_factor<scale, factor_vectors>(m, new_m, f, 1);
        cb_pop_front(m, 1);
        update_page(m, f, new_m);
    }
#endif
}

__attribute__((noinline, noclone)) void merge_child(uint32_t m, uint32_t new_m, uint32_t child_m = 23) {
    const uint32_t child_l = child_m + 1, child_o = child_m + 2;
    const uint32_t l = m + 1, o = m + 2, new_l = new_m + 1, new_o = new_m + 2;
    // Hold both factors in SFPU registers across the denominator and
    // four numerator tiles. Each numerator pair fits in one DEST half.
    // Derive the new maximum and both factors from the same two
    // previous maxima. Only the first column of each tile is used.
    cb_wait_front(m, 1);
    cb_wait_front(child_m, 1);
    cb_reserve_back(new_m, 1);
    reconfig_data_format_srca(m);
    copy_init(m);
    pack_reconfig_data_format(new_m);
    tile_regs_acquire();
    copy_tile(m, 0, 0);
    copy_tile(child_m, 0, 1);
    binary_max_tile_init();
    ckernel::cascade_merge_factors<scale>();
#ifdef CASCADE_UNITY
    exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
    exp_tile<false, false, InputClamping::ClampToNegative, factor_vectors>(0, VectorMode::C);
    exp_tile<false, false, InputClamping::ClampToNegative, factor_vectors>(1, VectorMode::C);
#else
    exp_tile_init<false>();
    ckernel::cascade_exp_eight(0);
    ckernel::cascade_exp_eight(1);
#endif

    ckernel::cascade_save_factors<true>();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(2, new_m);
    tile_regs_release();
    cb_push_back(new_m, 1);
    cb_wait_front(l, 1);
    cb_wait_front(child_l, 1);
    cb_reserve_back(new_l, 1);
    tile_regs_acquire();
    copy_tile(l, 0, 0);
    copy_tile(child_l, 0, 1);
    ckernel::cascade_apply_factors<true, false>();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, new_l);
    tile_regs_release();
    cb_wait_front(o, 4);
    cb_wait_front(child_o, 4);
    cb_reserve_back(new_o, 4);
    update_values<true>(o, child_o, new_o);
    cb_push_back(new_l, 1);
    cb_push_back(new_o, 4);
    cb_pop_front(l, 1);
    cb_pop_front(child_l, 1);
    cb_pop_front(o, 4);
    cb_pop_front(child_o, 4);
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
    const uint32_t packed_lane = adaptive ? read_tile_value(10, 0, 1) : 0;
    cb_pop_front(10, 1);
    const uint32_t slots = adaptive ? packed_lane >> 8 : group;
    const uint32_t lane = adaptive ? packed_lane & 255u : core % group;
    const uint32_t pages = pages_for(pos), n = workers(pages, slots);
    cb_wait_front(4, cascade_query::stride);
    if (lane < n) {
        cb_wait_front(q, cascade_query::tiles);
        matmul_init(q, k);
        uint32_t state = 20;
        const auto width = span(pages, slots);
        const auto end = stop(pages, lane, slots);
        for (uint32_t leaf = lane * width; leaf < end; ++leaf) {
            state = 20;
            // On complete subtrees write the last page or merged right
            // sibling directly into the saved left-child slot. The last
            // leaf still uses ordinary parity for the tree's writer.
#ifdef CASCADE_FUSED_GQA
            const bool save = leaf + 1 < end;
#else
            constexpr bool save = false;
#endif
            for (uint32_t page = leaf; page < pages; page += 96) {
                const bool direct = save && !(leaf & 1) && page + 96 >= pages;
                const uint32_t next = direct ? 37 : 37 - state;
                page_step(page == leaf, page == pages - 1 && pos % 128 != 127, state, next);
                state = next;
            }
            for (uint32_t stride = 1, level = 0; stride < width; stride *= 2, ++level) {
                const uint32_t saved = 37 + level * 3;
                if (leaf & stride) {
                    const bool direct = save && !(leaf & (stride * 2));
                    const uint32_t next = direct ? saved + 3 : 37 - state;
                    merge_child(saved, next, state);
                    state = next;
                } else if (leaf + 1 < end) {
#ifndef CASCADE_FUSED_GQA
                    stack_push(state, saved);
#endif
                    break;
                }
            }
        }
        cb_pop_front(q, cascade_query::tiles);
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
            attention_output<1>(o, l, 28);
            cb_pop_front(m, 1);
        } else {
            // Signal only after the final state has been packed.
            cb_reserve_back(29, 1);
            cb_push_back(29, 1);
        }
        reconfig_data_format(3, 5);
        pack_reconfig_data_format(6);
    }
    cb_pop_front(4, cascade_query::stride);
}
