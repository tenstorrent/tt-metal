// SPDX-License-Identifier: Apache-2.0
// Three output columns share every input read. Keep each destination
// live across the full K dimension, including all activation CB wraps.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#ifdef NEMO_PROMPT_ACTIVATION
#include "../moe/prompt/activation.hpp"
#endif

void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr bool down = get_compile_time_arg_val(1);
    constexpr uint32_t chunk = get_compile_time_arg_val(3), output = down ? 16 : 52;
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(2, 1, output);
    matmul_block_init<true>(2, 1, 0, 1, m, chunk);
    cb_wait_front(1, 288);
    if constexpr (down) {
        pack_untilize_dest_init<1, 3>(output);
    }
    for (uint32_t start = 0; start < rows; start += m * 32) {
        cb_reserve_back(output, m * 3);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 96; k += chunk) {
#ifdef NEMO_DENSE_DUAL
            const uint32_t input = 2 + ((k / chunk) & 1);
#else
            constexpr uint32_t input = 2;
#endif
            cb_wait_front(input, m * chunk);
            for (uint32_t c = 0; c < 3; ++c) {
                matmul_block_k<true>(input, 1, 0, c * 96 + k, m * c, 0, 1, m, chunk, chunk, 1);
            }
            cb_pop_front(input, m * chunk);
        }
        if constexpr (!down) {
            for (uint32_t i = 0; i < 3 * m; ++i) {
#ifdef NEMO_PROMPT_ACTIVATION
                tanh_tile_init();
                activate_prompt<32>(i);
#else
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
#endif
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (down) {
            for (uint32_t c = 0; c < 3; ++c) {
                pack_untilize_dest<1, 3>(output, m, c, m * c);
            }
        } else {
            for (uint32_t i = 0; i < 3 * m; ++i) {
                pack_tile<true>(i, output, 3 * (i % m) + i / m);
            }
        }
        tile_regs_release();
        cb_push_back(output, m * 3);
    }
    if constexpr (down) {
        pack_untilize_uninit(output);
    }
    cb_pop_front(1, 288);
}
