// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr auto layout = CustomMmDestLayout::DefaultSplitAcc;
    constexpr uint32_t cols = get_compile_time_arg_val(0);
    constexpr uint32_t kt = 96;
    custom_mm_block_init<false, layout>(0, 1, 16);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        cb_wait_front(0, kt);
        for (uint32_t col = 0; col < cols; ++col) {
            tile_regs_acquire();
            cb_wait_front(1, kt);
            custom_mm_block<layout>(0, 1, 0, 0, 0, kt);
            cb_pop_front(1, kt);
            if (pass == 0) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, 0x3d800000);  // 1/16
                tanh_tile_init();
                tanh_tile(0);
                relu_tile_init();
                relu_tile(0);
                mul_binary_tile_init();
                mul_binary_tile(0, 0, 0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, 0x43800000);  // 256
            }
            tile_regs_commit();
            cb_reserve_back(16, 1);
            tile_regs_wait();
            pack_tile(0, 16);
            tile_regs_release();
            cb_push_back(16, 1);
            if (pass == 0) {
                custom_mm_block_init_short<false, layout>(0, 1, 16);
            }
        }
        cb_pop_front(0, kt);
    }
    custom_mm_block_uninit<layout>(16);
}
