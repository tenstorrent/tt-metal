// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t pass = get_compile_time_arg_val(4), chunk = get_compile_time_arg_val(6);
    constexpr uint32_t kt = pass ? get_compile_time_arg_val(1) : 96;
    constexpr uint32_t cols = pass ? get_compile_time_arg_val(3) : get_compile_time_arg_val(2);
    constexpr uint32_t m = get_compile_time_arg_val(0);
    static_assert(kt % chunk == 0 && (m == 2 || (pass && m == 4)));
#ifdef DSA_SHARED_STRIPS
    static_assert(!pass && kt == 96 && m == 2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(2, 1, 16);
#else
#ifdef NEMO_L1_X
    constexpr uint32_t activation = 52;
#else
    constexpr uint32_t activation = 0;
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(activation, 1, 2);
#endif
    for (uint32_t start = 0; start < get_arg_val<uint32_t>(0); start += m * 32) {
#ifndef DSA_SHARED_STRIPS
        fast_tilize_init<true>(activation, kt, 2);
        for (uint32_t i = 0; i < m; ++i) {
            cb_wait_front(activation, kt);
            cb_reserve_back(2, kt);
            fast_tilize_block<true>(activation, kt, 2);
            cb_push_back(2, kt);
            cb_pop_front(activation, kt);
        }
        fast_tilize_uninit<true>(activation, 2, kt);
#endif
        cb_wait_front(2, m * kt);
        matmul_block_init<true>(2, 1, 0, 1, m, kt);
        pack_reconfig_data_format(16);
        pack_untilize_dest_init<1, cols>(16);
        cb_reserve_back(16, m * cols);
        for (uint32_t c = 0; c < cols; ++c) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < kt; k += chunk) {
#ifdef DSA_RETAIN_DOWN
                static_assert(pass == 1 && kt == 32 && cols == 4);
                const auto off = c * kt + k;
                if (!start) {
                    cb_wait_front(1, off + chunk);
                }
                matmul_block_k<true>(2, 1, k, off, 0, 0, 1, m, kt, chunk, 1);
#else
                cb_wait_front(1, chunk);
#ifdef DSA_DIAGNOSTIC_SHORT_K
                // Probe only. Retain the first K chunk and all CB credits.
                if (k == 0)
#endif
                {
                    matmul_block_k<true>(2, 1, k, 0, 0, 0, 1, m, kt, chunk, 1);
                }
                cb_pop_front(1, chunk);
#endif
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<1, cols>(16, m, c);
            tile_regs_release();
        }
        cb_push_back(16, m * cols);
        cb_pop_front(2, m * kt);
        pack_untilize_uninit(16);
#ifndef DSA_SHARED_STRIPS
        pack_reconfig_data_format(2);
#endif
    }
#ifdef DSA_RETAIN_DOWN
    cb_pop_front(1, kt * cols);
#endif
}
