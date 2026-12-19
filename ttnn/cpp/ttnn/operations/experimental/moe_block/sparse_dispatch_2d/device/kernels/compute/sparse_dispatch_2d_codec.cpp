// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/sparse_dispatch_2d/device/kernels/sparse_dispatch_2d_transport.hpp"

// Native BFP8_b packing matches the expert injector's rounding and groups of 16.
void kernel_main() {
    using namespace sparse_dispatch;
    constexpr uint32_t cb_input = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kInputCb);
    constexpr uint32_t cb_encoded = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kEncodedCb);
    compute_kernel_hw_startup(cb_input, cb_encoded);
    copy_init(cb_input);
    for (uint32_t i = 0; i < waves * pieces; ++i) {
        cb_wait_front(cb_input, piece_tiles);
        tile_regs_acquire();
        for (uint32_t j = 0; j < piece_tiles; ++j) {
            copy_tile(cb_input, j, j);
        }
        tile_regs_commit();
        cb_reserve_back(cb_encoded, piece_tiles);
        tile_regs_wait();
        for (uint32_t j = 0; j < piece_tiles; ++j) {
            pack_tile(j, cb_encoded);
        }
        tile_regs_release();
        cb_push_back(cb_encoded, piece_tiles);
        cb_pop_front(cb_input, piece_tiles);
    }
}
