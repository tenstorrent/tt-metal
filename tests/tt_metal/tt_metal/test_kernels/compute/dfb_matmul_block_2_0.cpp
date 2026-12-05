// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Metal 2.0 block matmul: each rt_dim x kt_dim block of in0 times a kt_dim x ct_dim block of in1 gives rt_dim x ct_dim
// tiles of out. The in0 and in1 rings may be bank-major; the matmul finds each tile wherever the ring stores it.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t rt_dim = get_arg(args::rt_dim);
    constexpr uint32_t ct_dim = get_arg(args::ct_dim);
    constexpr uint32_t kt_dim = get_arg(args::kt_dim);
    constexpr uint32_t num_blocks = get_arg(args::num_blocks);
    constexpr bool transpose = get_arg(args::transpose) != 0;  // transposes each in1 tile
    constexpr uint32_t in0_block_tiles = rt_dim * kt_dim;
    constexpr uint32_t in1_block_tiles = kt_dim * ct_dim;
    constexpr uint32_t out_block_tiles = rt_dim * ct_dim;

    DataflowBuffer dfb0(dfb::in0);
    DataflowBuffer dfb1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);

    // Matmul maps in0 -> SrcB and in1 -> SrcA, the reverse of other ops, hence SrcOrder::Reverse.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
    matmul_block_init(dfb::in0, dfb::in1, transpose, ct_dim, rt_dim, kt_dim);

    for (uint32_t b = 0; b < num_blocks; ++b) {
        dfb0.wait_front(in0_block_tiles);
        dfb1.wait_front(in1_block_tiles);
        dfb_out.reserve_back(out_block_tiles);
        tile_regs_acquire();
        // Step k multiplies in0 column k (tiles r * kt_dim + k) by in1 row k (tiles k * ct_dim + c).
        matmul_block_k(
            dfb::in0,
            dfb::in1,
            0 /*in0_tile_index*/,
            0 /*in1_tile_index*/,
            0 /*idst*/,
            transpose,
            ct_dim,
            rt_dim,
            kt_dim,
            kt_dim /*k_steps*/,
            ct_dim /*in1_k_stride*/);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < out_block_tiles; ++i) {
            pack_tile(i, dfb::out);
        }
        tile_regs_release();
        dfb_out.push_back(out_block_tiles);
        dfb0.pop_front(in0_block_tiles);
        dfb1.pop_front(in1_block_tiles);
    }
}
