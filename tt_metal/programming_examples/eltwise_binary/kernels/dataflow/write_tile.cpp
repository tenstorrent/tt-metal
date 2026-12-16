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
    // Compile-time argument set by the host (KernelSpec::compile_time_args).
    constexpr uint32_t n_tiles = get_arg(args::n_tiles);

    // The dataflow buffer that we are going to read from, and the output tensor to write to
    DataflowBuffer out(dfb::out);
    TensorAccessor c(tensor::c);
    const uint32_t tile_size_bytes = out.get_entry_size();

    Noc noc;

    // Loop over all the tiles and write them to the output tensor
    for (uint32_t i = 0; i < n_tiles; i++) {
        // Make sure there is a tile in the dataflow buffer
        out.wait_front(1);
        // write the tile to DRAM
        noc.async_write(out, c, tile_size_bytes, {}, {.page_id = i});
        noc.async_write_barrier();  // This will wait until the write is done. As an alternative,
                                    // async_writes_flushed() can be faster because it waits
                                    // until the write request is sent. In that case, you have to
                                    // use async_write_barrier() at least once at the end of
                                    // data movement kernel to make sure all writes are done.
        // Mark the tile as consumed
        out.pop_front(1);
    }
}
