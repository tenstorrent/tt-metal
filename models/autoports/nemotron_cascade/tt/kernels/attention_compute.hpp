// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_common.hpp"
#define EXP_APPROX_MODE 0
#define SDPA_FP32_ONLINE_STATE 1
#define SDPA_FP32_SCORE_MATH 1
#define SDPA_FP32_ONLINE_BF16_OUTPUT 1
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"

namespace cascade_attention {
constexpr uint32_t scale = 0x3db504f3;  // 1/sqrt(128) as float32.
constexpr uint32_t q = 11, k = 13, v = 14, mask = 15, scores = 16;
constexpr uint32_t m = 17, l = 18, o = 19, new_m = 20, new_l = 21, new_o = 22;
constexpr uint32_t child_m = 23, child_l = 24, child_o = 25, f = 26, child_f = 27;

// These CBs each contain exactly one state. Copying the new state back
// keeps its L1 address invariant for the asynchronous reduction tree.
__attribute__((noinline, noclone)) void replace(uint32_t in, uint32_t out, uint32_t n) {
    reconfig_data_format_srca(in);
    pack_reconfig_data_format(out);
    move_block<true>(in, out, n);
}

inline void page_step(bool first, bool masked) {
    reconfig_data_format(k, q);
    pack_reconfig_data_format(scores);
    matmul_blocks(q, k, scores, 1, 4, 4, 1, 1, 4, 1, 4, true);
    if (masked) {
        add_mask_block_fp32(scores, mask, 4);
        cb_pop_front(mask, 4);
    }
    reduce_max_row_fp32<scores, 1>(new_m, m, 4, !first);
    reconfig_data_format(scores, new_m);
    pack_reconfig_data_format(scores);
    sub_exp_block_bcast_cols_inplace<scores, 1, scale, true, true, VectorMode::RC>(new_m, new_l, 4);
    online_reduce_sum_fp32(new_l, 1);
    reconfig_data_format(v, scores);
    pack_reconfig_data_format(o);
    matmul_blocks(scores, v, first ? o : new_o, 1, 4, 4, 1, 1, 4, 1, 4, false);
    cb_pop_front(scores, 4);
    if (!first) {
        sub_exp_block<scale>(m, new_m, f, 1);
        cb_pop_front(m, 1);
        online_mul_add_fp32<1, 1, true, false>(l, f, new_l);
        online_mul_add_fp32<1, 4, true, true>(o, f, new_o);
        replace(new_o, o, 4);
    }
    replace(new_m, m, 1);
    replace(new_l, l, 1);
}

inline void merge_child() {
    reconfig_data_format_srca(m);
    pack_reconfig_data_format(new_m);
    max_block<VectorMode::C>(m, child_m, new_m, 1);
    sub_exp_block<scale>(m, new_m, f, 1);
    sub_exp_block<scale>(child_m, new_m, child_f, 1);
    online_mul_add_fp32<1, 1, false, false>(l, f, new_l);
    online_mul_add_fp32<1, 1, true, false>(child_l, child_f, new_l);
    online_mul_add_fp32<1, 4, false, true>(o, f, new_o);
    online_mul_add_fp32<1, 4, true, true>(child_o, child_f, new_o);
    cb_pop_front(m, 1);
    cb_pop_front(child_m, 1);
    replace(new_o, o, 4);
    replace(new_m, m, 1);
    replace(new_l, l, 1);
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
        for (uint32_t page = lane; page < pages; page += group) {
            page_step(page == lane, page == pages - 1 && pos % 128 != 127);
        }
        cb_pop_front(q, 4);
        for (uint32_t stride = 1; stride < n; stride *= 2) {
            if (lane & stride) {
                break;
            }
            if (lane + stride < n) {
                merge_child();
            }
        }
        if (lane == 0) {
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
