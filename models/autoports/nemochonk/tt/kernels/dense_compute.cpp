// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(0);
    constexpr uint32_t kt = 96;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        cb_wait_front(0, kt);
        for (uint32_t col = 0; col < cols; ++col) {
            tile_regs_acquire();
            cb_wait_front(1, kt);
            for (uint32_t k = 0; k < kt; ++k) {
                matmul_tiles(0, 1, k, k, 0);
            }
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
                matmul_init(0, 1);
            }
        }
        cb_pop_front(0, kt);
    }
}
