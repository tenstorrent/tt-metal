// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include <cstdint>

void kernel_main() {
    // Number of tiles this node processes (a per-node runtime argument).
    const uint32_t n_tiles = get_arg(args::n_tiles);

    // We are going to read from these two dataflow buffers
    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    // and write to the output dataflow buffer
    DataflowBuffer out(dfb::out);
    // The destination register.
    // Quote the doc: "This register is an array of 16 tiles of 32x32 elements
    // each." If you are familiar with the concept of rotating register file
    // from computer architecture. Think it like that. Later on we will ensure
    // that registers are free and then we will submit compute to the FPU/SFPU
    // that writes to the register. see:
    // https://docs.tenstorrent.com/tt-metal/latest/tt-metalium/tt_metal/apis/kernel_apis/compute/acquire_dst.html#acquire-dst
    constexpr uint32_t dst_reg = 0;

    // Configure the compute engines for the dataflow buffers in0, in1 and out.
    compute_kernel_hw_startup(dfb::in0, dfb::in1, dfb::out);
    // And we are going to add tiles. This function is only called if we ever
    // need to switch operation to something else. Since we are only adding
    // tiles, this function is only called once before the loop.
    add_init(dfb::in0, dfb::in1);

    // Loop over the assigned tiles and perform the computation
    for (uint32_t i = 0; i < n_tiles; i++) {
        // Wait until there is a tile in both input dataflow buffers
        in0.wait_front(1);
        in1.wait_front(1);
        // Make sure there is a valid register we can use.
        tile_regs_acquire();
        // Add the tiles from the input dataflow buffers and write the result to
        // the destination register
        add_tiles(dfb::in0, dfb::in1, 0, 0, dst_reg);
        tile_regs_commit();

        // Make sure there is space in the output dataflow buffer
        out.reserve_back(1);
        tile_regs_wait();
        // Copy the result from adding the tiles to the output dataflow buffer
        pack_tile(dst_reg, dfb::out);
        tile_regs_release();

        // Mark the output tile as ready and pop the input tiles
        out.push_back(1);
        in0.pop_front(1);
        in1.pop_front(1);
    }
}
