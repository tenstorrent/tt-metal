// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// MoE decode weighted sum over k (tt/fused/moe_ksum.py), compute. Per output column: tilize the row_tiles row-major
// blocks of the combine output's slice (cb_rm -> cb_flat), then out = sum_b S_b @ F_b with the selector tiles of the
// reader (cb_sel, kept for every column), accumulated in DST (fp32 with fp32_dest_acc_en), packed to cb_out.
//
// Named compile-time args: cb_rm, cb_flat, cb_sel, cb_out, row_tiles.
// Runtime args: 0 columns.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    const uint32_t columns = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_rm = get_named_compile_time_arg_val("cb_rm");
    constexpr uint32_t cb_flat = get_named_compile_time_arg_val("cb_flat");
    constexpr uint32_t cb_sel = get_named_compile_time_arg_val("cb_sel");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");

    CircularBuffer sel(cb_sel);
    CircularBuffer flat(cb_flat);
    CircularBuffer out(cb_out);

    compute_kernel_hw_startup(cb_rm, cb_flat);
    sel.wait_front(row_tiles);
    for (uint32_t c = 0; c < columns; ++c) {
        // row_tiles blocks of one tile each: 32 rows x 32 values -> one tile of F.
        compute_kernel_lib::tilize<1, cb_rm, cb_flat>(row_tiles);

        reconfig_data_format(cb_flat, cb_sel);  // matmul: in1 (F) in SrcA, in0 (S) in SrcB
        pack_reconfig_data_format(cb_out);
        matmul_init(cb_sel, cb_flat, false);
        flat.wait_front(row_tiles);
        tile_regs_acquire();
        for (uint32_t b = 0; b < row_tiles; ++b) {
            matmul_tiles(cb_sel, cb_flat, b, b, 0);
        }
        tile_regs_commit();
        flat.pop_front(row_tiles);
        out.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
    }
    sel.pop_front(row_tiles);
}
