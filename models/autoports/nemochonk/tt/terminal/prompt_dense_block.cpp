// SPDX-License-Identifier: Apache-2.0
// K-slice accumulation mirrors ../gdp/projection/block_compute.cpp.
// Apply the dense clamp before rounding the intermediate activations.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0), cols = get_compile_time_arg_val(1);
    constexpr uint32_t chunk = get_compile_time_arg_val(2);
    const uint32_t rows = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(2, 1, 18);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t start = 0; start < rows; start += 128) {
            reconfig_data_format<SrcOrder::Reverse>(2, 1);
            matmul_block_init<true>(2, 1, 0, 1, m, chunk);
            pack_reconfig_data_format(18);
            pack_reconfig_l1_acc(0);
            cb_reserve_back(18, m * cols);
            for (uint32_t k = 0; k < 96; k += chunk) {
                cb_wait_front(2, m * chunk);
                for (uint32_t c = 0; c < cols; ++c) {
                    cb_wait_front(1, chunk);
                    tile_regs_acquire();
                    matmul_block_k<true>(2, 1, 0, 0, 0, 0, 1, m, chunk, chunk, 1);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < m; ++i) {
                        pack_tile<true>(i, 18, c * m + i);
                    }
                    tile_regs_release();
                    cb_pop_front(1, chunk);
                }
                if (k == 0) {
                    pack_reconfig_l1_acc(1);
                }
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::PACK));
                cb_pop_front(2, m * chunk);
            }
            pack_reconfig_l1_acc(0);
            cb_push_back(18, m * cols);
            cb_wait_front(18, m * cols);
            reconfig_data_format_srca(18);
            copy_init(18);
            if (!pass) {
                pack_reconfig_data_format(54);
                cb_reserve_back(54, m * cols);
                for (uint32_t c = 0; c < cols; ++c) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < m; ++i) {
                        copy_tile(18, c * m + i, i);
                    }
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
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < m; ++i) {
                        pack_tile<true>(i, 54, i * cols + c);
                    }
                    tile_regs_release();
                }
                cb_push_back(54, m * cols);
            } else {
                pack_reconfig_data_format(16);
                pack_untilize_dest_init<1, cols>(16);
                for (uint32_t i = 0; i < m; ++i) {
                    cb_reserve_back(16, cols);
                    for (uint32_t c = 0; c < cols; ++c) {
                        tile_regs_acquire();
                        copy_tile(18, c * m + i, 0);
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_untilize_dest<1, cols>(16, 1, c);
                        tile_regs_release();
                    }
                    cb_push_back(16, cols);
                }
                pack_untilize_uninit(16);
            }
            cb_pop_front(18, m * cols);
        }
    }
}
