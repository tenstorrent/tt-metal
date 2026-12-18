// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version of matmul.cpp: named compile-time args and DataflowBuffer bindings
// "in0" / "in1" (consumer) and "out" (producer).

#include <cstdint>

#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t block_tile_dim = get_arg(args::block_tile_dim);
    constexpr uint32_t dst_tile_rows = get_arg(args::dst_tile_rows);
    constexpr uint32_t dst_tile_cols = get_arg(args::dst_tile_cols);
    constexpr uint32_t block_cnt = get_arg(args::block_cnt);
    constexpr uint32_t in0_block_tile_cnt = get_arg(args::in0_block_tile_cnt);
    constexpr uint32_t in1_block_tile_cnt = get_arg(args::in1_block_tile_cnt);
    constexpr uint32_t out_block_tile_cnt = get_arg(args::out_block_tile_cnt);

    DataflowBuffer dfb0(dfb::in0);
    DataflowBuffer dfb1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
    matmul_init(dfb::in0, dfb::in1);

    tile_regs_acquire();
    for (uint32_t b = 0; b < block_cnt; ++b) {
        dfb0.wait_front(in0_block_tile_cnt);
        dfb1.wait_front(in1_block_tile_cnt);
        int dst_tile_index = 0;
        int in0_block_tile_index = 0;
        for (uint32_t r = 0; r < dst_tile_rows; ++r) {
            for (uint32_t c = 0; c < dst_tile_cols; ++c) {
                int in1_block_tile_index = 0;
                for (uint32_t i = 0; i < block_tile_dim; ++i) {
                    matmul_tiles(
                        dfb::in0, dfb::in1, in0_block_tile_index + i, in1_block_tile_index + c, dst_tile_index);
                    in1_block_tile_index += dst_tile_cols;
                }
                dst_tile_index++;
            }
            in0_block_tile_index += block_tile_dim;
        }
        dfb0.pop_front(in0_block_tile_cnt);
        dfb1.pop_front(in1_block_tile_cnt);
    }

    tile_regs_commit();
    tile_regs_wait();

    // Pack out
    dfb_out.reserve_back(out_block_tile_cnt);
    for (uint32_t i = 0; i < out_block_tile_cnt; ++i) {
        pack_tile(i, dfb::out);
    }

    dfb_out.push_back(out_block_tile_cnt);

    tile_regs_release();
}
