// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // Compile-time argument set by the host (KernelSpec::compile_time_args).
    constexpr uint32_t n_tiles = get_arg(args::n_tiles);

    // We are going to read from these two dataflow buffers
    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    // and write to the output dataflow buffer
    DataflowBuffer out(dfb::out);

    // The destination register is a set of 16 tiles, which the matrix engine (FPU) can output
    // to. For our case, we are going perform the addition of two tiles and write the result
    // to destination register 0.
    constexpr uint32_t dst_reg = 0;

    // Configure the compute engines for the dataflow buffers in0, in1 and out.
    compute_kernel_hw_startup(dfb::in0, dfb::in1, dfb::out);
    // And we are going to add tiles. This function is only called if we ever need to
    // switch operation to something else. Since we are only adding tiles, this function
    // is only called once before the loop.
    add_init(dfb::in0, dfb::in1);

    // Loop over all the tiles and perform the computation
    for (uint32_t i = 0; i < n_tiles; i++) {
        // Wait until there is a tile in both input DFBs
        in0.wait_front(1);
        in1.wait_front(1);
        // Make sure there are registers we can use and hold them. The registers can be in use by other
        // components, so we need to be sure before we use them. Thus even though there are 16 registers, each
        // time we acquire registers, we get 8 of them that we can use until released.
        tile_regs_acquire();
        // Add the tiles from the input DFBs and write the result to the destination register
        add_tiles(dfb::in0, dfb::in1, 0, 0, dst_reg);
        // Hand the registers over to the packer
        tile_regs_commit();
        tile_regs_wait();
        // Make sure there is space in the output DFB
        out.reserve_back(1);
        // Copy the result from adding the tiles to the output DFB
        pack_tile(dst_reg, dfb::out);
        // Mark the output tile as ready and pop the input tiles
        out.push_back(1);
        in0.pop_front(1);
        in1.pop_front(1);
        // Release the held registers
        tile_regs_release();
    }
}
