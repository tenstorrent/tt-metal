// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes block scores, compute (fp32 dest): per live item the tile sum over devices d of relu(query_d x key^T); the
// tile's rows are the lanes' rows, its columns the item's 32 blocks.  The common score gate is a positive constant,
// which cannot change the order of the blocks, so it is left out.  Compile-time args: 0 devices.
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "scores.h"

void kernel_main() {
    constexpr uint32_t devices = get_compile_time_arg_val(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_Q, CB_K, CB_OUT);
    cb_wait_front(CB_COUNT, 1);
    const uint32_t live = read_tile_value(CB_COUNT, 0, 0);
    cb_wait_front(CB_Q, devices * KEY_TILES);
    for (uint32_t i = 0; i < live; ++i) {
        cb_wait_front(CB_K, KEY_TILES);
        tile_regs_acquire();
        matmul_init(CB_Q, CB_K, 1);
        for (uint32_t d = 0; d < devices; ++d) {
            for (uint32_t c = 0; c < KEY_TILES; ++c) {
                matmul_tiles(CB_Q, CB_K, d * KEY_TILES + c, c, d);
            }
        }
        relu_tile_init();
        for (uint32_t d = 0; d < devices; ++d) {
            relu_tile(d);
        }
        add_binary_tile_init();
        for (uint32_t d = 1; d < devices; ++d) {
            add_binary_tile(0, d, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_OUT, 1);
        pack_tile(0, CB_OUT);
        cb_push_back(CB_OUT, 1);
        tile_regs_release();
        cb_pop_front(CB_K, KEY_TILES);
    }
}
