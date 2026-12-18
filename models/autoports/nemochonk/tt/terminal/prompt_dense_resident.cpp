// SPDX-License-Identifier: Apache-2.0
// Keep four accumulators live over the full inner dimension. The two
// columns are contiguous in each 32-row page of intermediate activations.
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

void kernel_main() {
    constexpr uint32_t chunk = get_compile_time_arg_val(2);
    static_assert(chunk == 24);
    const uint32_t rows = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(2, 1, 54);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        matmul_block_init<true>(2, 1, 0, 1, 2, chunk);
        if (pass) {
            pack_reconfig_data_format(16);
            pack_untilize_dest_init<1, 2>(16);
        }
        cb_wait_front(1, 192);
        const uint32_t output = pass ? 16 : 54;
        for (uint32_t start = 0; start < rows; start += 64) {
            cb_reserve_back(output, 4);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 96; k += chunk) {
                cb_wait_front(2, 2 * chunk);
                for (uint32_t c = 0; c < 2; ++c) {
                    matmul_block_k<true>(2, 1, 0, c * 96 + k, 2 * c, 0, 1, 2, chunk, chunk, 1);
                }
                cb_pop_front(2, 2 * chunk);
            }
            if (!pass) {
                for (uint32_t i = 0; i < 4; ++i) {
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
            tile_regs_wait();
            if (pass) {
                pack_untilize_dest<1, 2>(16, 2, 0, 0);
                pack_untilize_dest<1, 2>(16, 2, 1, 2);
            } else {
                for (uint32_t i = 0; i < 4; ++i) {
                    pack_tile<true>(i, 54, 2 * (i % 2) + i / 2);
                }
            }
            tile_regs_release();
            cb_push_back(output, 4);
        }
        cb_pop_front(1, 192);
    }
    pack_untilize_uninit(16);
}
