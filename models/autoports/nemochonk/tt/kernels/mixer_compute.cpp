// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t up_cols = get_compile_time_arg_val(0);
    constexpr uint32_t down_cols = get_compile_time_arg_val(1);
    constexpr uint32_t down_k = get_compile_time_arg_val(2);
    constexpr uint32_t chunk = get_compile_time_arg_val(3);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        uint32_t cols = pass ? down_cols : up_cols;
        uint32_t k_tiles = pass ? down_k : 96;
        uint32_t input = pass ? 2 : 0;
        uint32_t output = pass ? 17 : 16;
        cb_wait_front(input, k_tiles);
        cb_reserve_back(output, cols);
        for (uint32_t c = 0; c < cols; ++c) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < k_tiles; i += chunk) {
                cb_wait_front(1, chunk);
                for (uint32_t k = 0; k < chunk; ++k) {
                    matmul_tiles(input, 1, i + k, k, 0);
                }
                cb_pop_front(1, chunk);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, output);
            tile_regs_release();
        }
        cb_push_back(output, cols);
        cb_pop_front(input, k_tiles);
    }
}
