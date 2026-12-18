// SPDX-License-Identifier: Apache-2.0
// Projection flow adapted from ../gdp/projection/compute.cpp with the FFN nonlinearity.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0), cols = get_compile_time_arg_val(1);
    constexpr uint32_t chunk = get_compile_time_arg_val(2);
    compute_kernel_hw_startup(0, 1, 2);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t start = 0; start < get_arg_val<uint32_t>(0); start += m * 32) {
            tilize_init<true>(0, 32, 2);
            for (uint32_t i = 0; i < 3 * m; ++i) {
                cb_wait_front(0, 32);
                cb_reserve_back(2, 32);
                tilize_block<true>(0, 32, 2);
                cb_push_back(2, 32);
                cb_pop_front(0, 32);
            }
            tilize_uninit(0, 2);
            cb_wait_front(2, m * 96);
            matmul_init(2, 1);
            for (uint32_t c = 0; c < cols; ++c) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < 96; k += chunk) {
                    cb_wait_front(1, chunk);
                    for (uint32_t n = 0; n < chunk; ++n) {
                        for (uint32_t i = 0; i < m; ++i) {
                            matmul_tiles(2, 1, i * 96 + k + n, n, i);
                        }
                    }
                    cb_pop_front(1, chunk);
                }
                if (pass == 0) {
                    for (uint32_t i = 0; i < m; ++i) {
                        binop_with_scalar_tile_init();
                        mul_unary_tile(i, 0x3d800000);
                        tanh_tile_init();
                        tanh_tile(i);
                        relu_tile_init();
                        relu_tile(i);
                        mul_binary_tile_init();
                        mul_binary_tile(i, i, i);
                        binop_with_scalar_tile_init();
                        mul_unary_tile(i, 0x43800000);
                    }
                }
                tile_regs_commit();
                cb_reserve_back(16, m);
                tile_regs_wait();
                for (uint32_t i = 0; i < m; ++i) {
                    pack_tile(i, 16);
                }
                tile_regs_release();
                cb_push_back(16, m);
                if (pass == 0) {
                    matmul_init(2, 1);
                }
            }
            cb_pop_front(2, m * 96);
        }
    }
}
