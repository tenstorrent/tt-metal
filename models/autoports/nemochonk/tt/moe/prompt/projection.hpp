// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/tilize.h"
#include "api/compute/reconfig_data_format.h"

namespace projection {
constexpr uint32_t kind = get_compile_time_arg_val(0);
constexpr uint32_t batch = get_compile_time_arg_val(2);
constexpr uint32_t blocks = kind == 0 ? 2 : 1;
constexpr uint32_t input = 25, weights = 26, tilized = 27, result = 28;

void run() {
    if (!get_arg_val<uint32_t>(0)) {
        return;
    }
    compute_kernel_hw_startup(input, weights, tilized);
    for (uint32_t pass = 0; pass < (kind == 0 ? 3 : 1); ++pass) {
        const uint32_t stripes = pass == 0 ? 3 : 1;
        const uint32_t cols = pass == 0 ? 1 : 3;
        const uint32_t kt = pass == 0 ? 96 : (pass == 1 ? 32 : 24);
        for (uint32_t row = 0; row < batch; row += 32 * blocks) {
            pack_reconfig_data_format(tilized);
            tilize_init<true>(input, 32, tilized);
            for (uint32_t i = 0; i < stripes * blocks; ++i) {
                cb_wait_front(input, 32);
                cb_reserve_back(tilized, 32);
                tilize_block<true>(input, 32, tilized);
                cb_push_back(tilized, 32);
                cb_pop_front(input, 32);
            }
            tilize_uninit(input, tilized);
            cb_wait_front(tilized, 32 * stripes * blocks);
            matmul_init(tilized, weights);
            pack_reconfig_data_format(result);
            for (uint32_t c = 0; c < cols; ++c) {
                tile_regs_acquire();
                for (uint32_t off = 0; off < kt; off += 8) {
                    cb_wait_front(weights, 8);
                    for (uint32_t n = 0; n < 8; ++n) {
                        for (uint32_t i = 0; i < blocks; ++i) {
                            matmul_tiles(tilized, weights, i * 32 * stripes + off + n, n, i);
                        }
                    }
                    cb_pop_front(weights, 8);
                }
                if constexpr (kind == 24) {
                    sigmoid_tile_init();
                    sigmoid_tile(0);
                }
                if constexpr (kind == 0) {
                    if (pass == 0) {
                        for (uint32_t i = 0; i < blocks; ++i) {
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
                }
                tile_regs_commit();
                cb_reserve_back(result, blocks);
                tile_regs_wait();
                for (uint32_t i = 0; i < blocks; ++i) {
                    pack_tile(i, result);
                }
                tile_regs_release();
                cb_push_back(result, blocks);
            }
            cb_pop_front(tilized, 32 * stripes * blocks);
        }
    }
}
}  // namespace projection
