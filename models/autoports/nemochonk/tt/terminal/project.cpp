// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(0);
    constexpr uint32_t groups = get_compile_time_arg_val(1);
    constexpr uint32_t kt = 96;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1);
    cb_wait_front(0, groups * kt);
    for (uint32_t col = 0; col < cols; ++col) {
        tile_regs_acquire();
        cb_wait_front(1, kt);
        for (uint32_t g = 0; g < groups; ++g) {
            for (uint32_t k = 0; k < kt; ++k) {
                matmul_tiles(0, 1, g * kt + k, k, g);
            }
        }
        cb_pop_front(1, kt);
        tile_regs_commit();
        cb_reserve_back(16, groups);
        tile_regs_wait();
        for (uint32_t g = 0; g < groups; ++g) {
            pack_tile(g, 16);
        }
        tile_regs_release();
        cb_push_back(16, groups);
    }
    cb_pop_front(0, groups * kt);
}
