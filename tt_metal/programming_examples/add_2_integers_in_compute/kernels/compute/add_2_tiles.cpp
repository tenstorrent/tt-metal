// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    // The dataflow buffers bound to this kernel on the host (dfb::in0, dfb::in1, dfb::out).
    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    DataflowBuffer out(dfb::out);

    // The following sequence of operations are compiled onto the 3 compute cores (Unpack, Math, Pack) in the Tensix
    // core. They work together to perform the addition of two input tiles and store the result in the output tile of
    // the output dataflow buffer, which is then picked up by the writer kernel and written back to DRAM.

    // Metalium API Calls                                Involved Cores
    compute_kernel_hw_startup(dfb::in0, dfb::in1, dfb::out);  // Unpack, Math, Pack
    add_init(dfb::in0, dfb::in1);                             // Unpack, Math

    // wait for a tile to be ready in the input DFBs
    in0.wait_front(1);  // Unpack
    in1.wait_front(1);  // Unpack

    // acquire 8 tile registers to perform the addition
    tile_regs_acquire();  // Math

    // Take the tile at offset 0 of in0 and the tile at offset 0 of in1, add them together and store the result in
    // tile register 0.
    add_tiles(dfb::in0, dfb::in1, 0, 0, 0);  // Unpack, Math

    // signal the packer
    tile_regs_commit();  // Math

    // packer waits here
    tile_regs_wait();  // Pack
    // Copy the result from tile register 0 to the output DFB (also called packing)
    out.reserve_back(1);     // Pack
    pack_tile(0, dfb::out);  // Pack
    // packer releases
    tile_regs_release();  // Pack

    in0.pop_front(1);  // Unpack
    in1.pop_front(1);  // Unpack

    out.push_back(1);  // Pack
}
