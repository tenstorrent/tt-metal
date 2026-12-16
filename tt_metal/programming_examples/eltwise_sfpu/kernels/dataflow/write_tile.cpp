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
    constexpr uint32_t n_tiles = get_arg(args::n_tiles);

    // The DFB to read results from, and the output tensor to write them to.
    DataflowBuffer out(dfb::out);
    TensorAccessor dst(tensor::dst);
    const uint32_t tile_size_bytes = out.get_entry_size();

    Noc noc;

    // Loop over all the tiles and write them to the output tensor
    for (uint32_t i = 0; i < n_tiles; i++) {
        // Make sure there is a tile in the dataflow buffer
        out.wait_front(1);
        // write the tile to DRAM
        noc.async_write(out, dst, tile_size_bytes, {}, {.page_id = i});
        noc.async_write_barrier();  // Wait until the write is done before the entry is reused
        // Mark the tile as consumed
        out.pop_front(1);
    }
}
