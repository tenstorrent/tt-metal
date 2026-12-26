// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/matmul.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "attention_prefill_common.hpp"
#define EXP_APPROX_MODE 0
#define SDPA_FP32_ONLINE_STATE 1
#define SDPA_FP32_SCORE_MATH 1
#define SDPA_FP32_ONLINE_BF16_OUTPUT 1
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"

void kernel_main() {
    using namespace cascade_prefill;
    constexpr uint32_t q = 4, k = 5, v = 6, mask = 7, out = 8, scores = 9, f = 16;
    constexpr uint32_t scale = 0x3db504f3;
    const auto core = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(q, k, scores);
    cb_wait_front(3, 1);
    const uint32_t start = read_tile_value(3, 0, 0);
    const uint32_t length = read_tile_value(3, 0, 1);
    const uint32_t total = count(length);
    cb_pop_front(3, 1);
    matmul_init(q, k);
    for (uint32_t i = core; i < total; i += 100) {
        const uint32_t row = task(i, total) / groups * 32;
        const uint32_t first = start + row;
        const uint32_t end = start + minimum(row + 32, length);
        uint32_t state = 10, next = 13;
        cb_wait_front(q, heads * 4);
        for (uint32_t page = 0; page * 128 < end; ++page) {
            reconfig_data_format(k, q);
            pack_reconfig_data_format(scores);
            matmul_blocks(q, k, scores, heads, 4, 4, heads, 1, 4, 1, 4, true);
            if (page * 128 + 128 > first + 1) {
                add_mask_block_fp32(scores, mask, heads * 4);
                cb_pop_front(mask, heads * 4);
            }
            reduce_max_row_fp32<scores, heads>(next, state, 4, page != 0);
            reconfig_data_format(scores, next);
            pack_reconfig_data_format(scores);
            sub_exp_block_bcast_cols_inplace<scores, heads, scale, true, true, VectorMode::RC>(next, next + 1, 4);
            reconfig_data_format(v, scores);
            pack_reconfig_data_format(next + 2);
            matmul_blocks(scores, v, next + 2, heads, 4, 4, heads, 1, 4, 1, 4, false);
            cb_pop_front(scores, heads * 4);
            if (page != 0) {
                sub_exp_block<scale>(state, next, f, heads);
                cb_pop_front(state, heads);
                online_mul_add_fp32<heads, 1, true, false>(state + 1, f, next + 1);
                online_mul_add_fp32<heads, 4, true, true>(state + 2, f, next + 2);
            }
            uint32_t last = state;
            state = next;
            next = last;
        }
        cb_pop_front(q, heads * 4);
        online_reduce_sum_fp32(state + 1, heads);
        recip_block_inplace(state + 1, heads);
        online_mul_add_fp32<heads, 4, false, true, true>(state + 2, state + 1, out);
        cb_pop_front(state, heads);
    }
}
