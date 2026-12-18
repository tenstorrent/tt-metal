// SPDX-License-Identifier: Apache-2.0
// Two row groups of eight suffice for sixteen users. The weight stream is
// shared between groups. Accumulate independently in DST until K is complete.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr auto up = get_compile_time_arg_val(0);
    constexpr auto down = get_compile_time_arg_val(1);
    constexpr auto dk = get_compile_time_arg_val(2);
    constexpr auto chunk = get_compile_time_arg_val(3);
    constexpr auto groups = get_compile_time_arg_val(4);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
#ifndef NEMO_BFP_UP
    matmul_init(0, 1);
#endif
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint32_t x = pass ? 2 : 0;
        const uint32_t y = pass ? 17 : 16;
#if defined(NEMO_SPLIT_VALUE) || defined(NEMO_REBALANCE)
        if (pass && !get_arg_val<uint32_t>(2)) {
            break;
        }
        const uint32_t cols = pass ? down : get_arg_val<uint32_t>(1);
#else
        const uint32_t cols = pass ? down : up;
#endif
        const uint32_t kt = pass ? dk : 96;
#ifdef NEMO_BFP_UP
#ifdef NEMO_PROTECT_V
        const uint32_t weight = pass || get_arg_val<uint32_t>(0) ? 19 : 1;
#else
        const uint32_t weight = pass ? 19 : 1;
#endif
        reconfig_data_format<SrcOrder::Reverse>(x, weight);
        matmul_init(x, weight);
#else
        constexpr uint32_t weight = 1;
#endif
        cb_wait_front(x, kt * groups);
#ifndef NEMO_FLUSH_COLS
        cb_reserve_back(y, cols * groups);
#endif
        for (uint32_t c = 0; c < cols; ++c) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < kt; i += chunk) {
                cb_wait_front(weight, chunk);
                for (uint32_t g = 0; g < groups; ++g) {
                    for (uint32_t k = 0; k < chunk; ++k) {
                        matmul_tiles(x, weight, g * kt + i + k, k, g);
                    }
                }
                cb_pop_front(weight, chunk);
            }
            tile_regs_commit();
#ifdef NEMO_FLUSH_COLS
            cb_reserve_back(y, groups);
#endif
            tile_regs_wait();
            for (uint32_t g = 0; g < groups; ++g) {
                pack_tile(g, y);
            }
            tile_regs_release();
#ifdef NEMO_FLUSH_COLS
            cb_push_back(y, groups);
#endif
        }
#ifndef NEMO_FLUSH_COLS
        cb_push_back(y, cols * groups);
#endif
        cb_pop_front(x, kt * groups);
    }
}
