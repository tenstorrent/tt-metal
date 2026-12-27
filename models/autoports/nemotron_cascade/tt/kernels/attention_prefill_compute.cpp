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
#include "attention_correction.hpp"
#include "attention_output.hpp"
#include "attention_query_compute.hpp"

#include "attention_prefill_fused.hpp"

template <uint32_t nheads, uint32_t scale>
inline void masked_page(uint32_t state, uint32_t next, bool prior) {
    constexpr uint32_t q = 4, k = 5, v = 6, mask = 7, scores = 9;
    reconfig_data_format(k, q);
    pack_reconfig_data_format(scores);
    cascade_query::materialize<nheads>(q, k, scores);
    add_mask_block_fp32(scores, mask, nheads * 4);
    cb_pop_front(mask, nheads * 4);
    reduce_max_row_fp32<scores, nheads>(next, state, 4, prior);
    reconfig_data_format(scores, next);
    pack_reconfig_data_format(scores);
    sub_exp_block_bcast_cols_inplace<scores, nheads, scale, true, true, VectorMode::RC>(next, next + 1, 4);
    reconfig_data_format(v, scores);
    pack_reconfig_data_format(next + 2);
    matmul_blocks(scores, v, next + 2, nheads, 4, 4, nheads, 1, 4, 1, 4, false);
    cb_pop_front(scores, nheads * 4);
}

template <uint32_t scale>
inline void merge_pair(uint32_t state, uint32_t child_m, uint32_t next) {
    using namespace cascade_prefill;
    constexpr uint32_t f = 16, child_f = 20;
    const uint32_t child_l = child_m + 1, child_o = child_m + 2;
    reconfig_data_format_srca(state);
    pack_reconfig_data_format(next);
    max_block<VectorMode::C>(state, child_m, next, heads);
    cascade_factor<scale>(state, next, f, heads);
    cascade_factor<scale>(child_m, next, child_f, heads);
    online_mul_add_fp32<heads, 1, false, false>(state + 1, f, next + 1);
    online_mul_add_fp32<heads, 1, true, false>(child_l, child_f, next + 1);
    online_mul_add_fp32<heads, 4, false, true>(state + 2, f, next + 2);
    online_mul_add_fp32<heads, 4, true, true>(child_o, child_f, next + 2);
    cb_pop_front(state, heads);
    cb_pop_front(child_m, heads);
}

inline void save_state(uint32_t source, uint32_t saved) {
    using namespace cascade_prefill;
    reconfig_data_format_srca(source);
    copy_init(source);
    pack_reconfig_data_format(saved);
    for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t n = i == 2 ? 4 * heads : heads;
        cb_wait_front(source + i, n);
        cb_reserve_back(saved + i, n);
        for (uint32_t t = 0; t < n; ++t) {
            tile_regs_acquire();
            copy_tile(source + i, t, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, saved + i);
            tile_regs_release();
        }
        cb_pop_front(source + i, n);
        cb_push_back(saved + i, n);
    }
}

void kernel_main() {
    using namespace cascade_prefill;
    constexpr uint32_t q = 4, k = 5, v = 6, out = 8, scores = 9, f = 16;
    constexpr uint32_t scale = 0x3db504f3;
    const auto core = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(q, k, scores);
    cb_wait_front(3, 1);
    const uint32_t start = read_tile_value(3, 0, 0);
    const uint32_t length = read_tile_value(3, 0, 1);
    const uint32_t total = count(length);
    cb_pop_front(3, 1);
    matmul_init(q, k);
    if (single_page(start, length)) {
        if (core < ((length + 31) / 32) * 8) {
            cb_wait_front(q, cascade_query::tiles);
            masked_page<1, scale>(10, 13, false);
            cb_pop_front(q, cascade_query::tiles);
            online_reduce_sum_fp32(14, 1);
            recip_block_inplace(14, 1);
            attention_output<1>(15, 14, out);
            cb_pop_front(13, 1);
        }
        return;
    }
    for (uint32_t work = first_work(core); (serial || core < wave) && work < work_limit(total, lanes);
         work += next_work) {
        const uint32_t i = work / lanes;
        const uint32_t lane = work % lanes;
        const uint32_t row = first_row(work_item(core, i, total));
        const uint32_t first = start + row;
        const uint32_t end = start + minimum(end_row(work_item(core, i, total)), length);
        const uint32_t n = active(first);
        if (lane >= n) {
            continue;
        }
        uint32_t state = 10, next = 13;

#ifdef CASCADE_FIXED_PEAK
        // The writer derives the state bank from total page parity.
        // Accumulate all full pages into the numerator bank needed by
        // the last of those pages. A masked tail alternates as usual.
        const uint32_t full = (first + 1) / 128;
        const uint32_t num = (((full + n - 1 - lane) / n) % 2) ? 15 : 12;
#endif
        cb_wait_front(q, heads * cascade_query::tiles);

        for (uint32_t page = lane; page * 128 < end; page += n) {
            if (page * 128 + 128 <= first + 1) {
                const bool initial = page == lane;
                score_page<q, k, scores, f, scale>(state, next, initial);
#ifdef CASCADE_FIXED_PEAK
                output_page<scores, v, f>(state, next, initial, num);
#else
                output_page<scores, v, f>(state, next, initial);
#endif
                uint32_t last = state;
                state = next;
                next = last;
                continue;
            }
            masked_page<heads, scale>(state, next, page != lane);
            if (page != lane) {
                cascade_factor<scale>(state, next, f, heads);
                cb_pop_front(state, heads);
                online_mul_add_fp32<heads, 1, true, false>(state + 1, f, next + 1);
                online_mul_add_fp32<heads, 4, true, true>(state + 2, f, next + 2);
            }
            uint32_t last = state;
            state = next;
            next = last;
        }
        cb_pop_front(q, heads * cascade_query::tiles);
        online_reduce_sum_fp32(state + 1, heads);
        if constexpr (serial) {
            // The saved state at level L represents the completed left
            // subtree of size 2^L. Even an incomplete right subtree must
            // climb to every ancestor before normalizing its output.
            for (uint32_t stride = 1, level = 0; stride < n; stride *= 2, ++level) {
                const uint32_t saved = 24 + level * 3;
                if (lane & stride) {
                    merge_pair<scale>(saved, state, next);
                    const auto old = state;
                    state = next;
                    next = old;
                } else if (lane + 1 < n) {
                    // The sibling of this completed subtree starts at
                    // lane + 1, even if that sibling is a partial subtree.
                    save_state(state, saved);
                    break;
                }
            }
            if (lane + 1 < n) {
                continue;
            }
        } else if constexpr (lanes > 1) {
            for (uint32_t stride = 1; stride < n; stride *= 2) {
                if (lane & stride) {
                    break;
                }
                if (lane + stride < n) {
                    merge_pair<scale>(state, 17, next);
                    uint32_t last = state;
                    state = next;
                    next = last;
                }
            }
            if (lane) {
                cb_reserve_back(21, 1);
                cb_push_back(21, 1);
                if (total * lanes > wave) {
                    cb_wait_front(23, 1);
                    cb_pop_front(23, 1);
                    cb_pop_front(state, heads);
                    cb_pop_front(state + 1, heads);
                    cb_pop_front(state + 2, heads * 4);
                }
                continue;
            }
        }
        recip_block_inplace(state + 1, heads);
        attention_output<heads>(state + 2, state + 1, out);
        cb_pop_front(state, heads);
    }
}
