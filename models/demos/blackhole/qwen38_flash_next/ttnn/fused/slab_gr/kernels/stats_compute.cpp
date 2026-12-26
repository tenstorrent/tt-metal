// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR stats, compute: per unit sum of squares over the hidden tiles: the squares accumulate in one 32-bit DEST tile, the
// row sum of that tile is one matmul with a column of ones, packed fp32 (column 0).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden");
    constexpr uint32_t cb_x = 0, cb_ones = 1, cb_sq = 2, cb_out = 16;
    CircularBuffer x(cb_x), ones(cb_ones), sq(cb_sq), out(cb_out);
    compute_kernel_hw_startup(cb_x, cb_x, cb_sq);
    ones.wait_front(1);
    for (uint32_t u = 0; u < count; ++u) {
        x.wait_front(hidden);
        reconfig_data_format(cb_x, cb_x);
        pack_reconfig_data_format(cb_sq);
        mul_init(cb_x, cb_x, true);
        tile_regs_acquire();
        for (uint32_t i = 0; i < hidden; ++i) {
            mul_tiles(cb_x, cb_x, i, i, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        sq.reserve_back(1);
        pack_tile(0, cb_sq);
        tile_regs_release();
        sq.push_back(1);
        x.pop_front(hidden);
        sq.wait_front(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
        pack_reconfig_data_format(cb_out);
        matmul_init(cb_sq, cb_ones);
        tile_regs_acquire();
        matmul_tiles(cb_sq, cb_ones, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(1);
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
        sq.pop_front(1);
    }
}
