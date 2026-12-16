// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // This node's slice of the work (per-node runtime arguments)
    const uint32_t n_tiles = get_arg(args::n_tiles);
    const uint32_t start_tile_id = get_arg(args::start_tile_id);

    // The dataflow buffers to read the tiles into
    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);

    // Get the entry size of the dataflow buffers. The host sized the entries to one tile, which is also the page size
    // of the tensors (TILE layout).
    const uint32_t tile_size_bytes = in0.get_entry_size();

    // Accessors for the input tensors. They turn a page (tile) index into the address of that page in its DRAM bank.
    TensorAccessor a(tensor::a);
    TensorAccessor b(tensor::b);

    // Calculate the range of tiles this node should process
    const uint32_t end_tile_id = start_tile_id + n_tiles;

    Noc noc;

    // Now we loop over the assigned tiles and read them into the dataflow buffers
    for (uint32_t i = start_tile_id; i < end_tile_id; i++) {
        // First we make sure there is space in the dataflow buffers
        in0.reserve_back(1);
        in1.reserve_back(1);  // wait until we have 1 free slot. This blocks if the
                              // other kernels cannot consume the tiles fast enough.
                              // Deciding how large the buffer should be is a tradeoff.
        noc.async_read(a, in0, tile_size_bytes, {.page_id = i}, {});  // read the tile into the dataflow buffer
        noc.async_read(b, in1, tile_size_bytes, {.page_id = i}, {});  // We can overlap async reads and writes
                                                                      // to reduce the data movement overhead.

        noc.async_read_barrier();  // Wait until tile reads are done
        in0.push_back(1);
        in1.push_back(1);  // mark the tiles as ready. From this point forward
                           // kernels calling `wait_front` will see this tile
    }
}
