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

    // The dataflow buffer that we are going to read from and write to DRAM
    DataflowBuffer out(dfb::out);
    const uint32_t tile_size_bytes = out.get_entry_size();

    // Accessor for the output tensor.
    TensorAccessor c(tensor::c);

    // Calculate the range of tiles this node should process
    const uint32_t end_tile_id = start_tile_id + n_tiles;

    Noc noc;

    // Loop over the assigned tiles and write them to the output tensor
    for (uint32_t i = start_tile_id; i < end_tile_id; i++) {
        // Make sure there is a tile in the dataflow buffer
        out.wait_front(1);
        // write the tile to DRAM
        noc.async_write(out, c, tile_size_bytes, {}, {.page_id = i});
        // This will wait until the write is done. As an alternative, async_writes_flushed()
        // can be faster because it waits until the write request is sent. In that case, you
        // have to use async_write_barrier() at least once at the end of data movement
        // kernel to make sure all writes are done.
        noc.async_write_barrier();
        // Mark the tile as consumed
        out.pop_front(1);
    }
}
