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
    const uint32_t start_id = get_arg(args::start_tile_id);      // starting tile ID for output tiles
    const uint32_t num_tiles = get_arg(args::num_output_tiles);  // number of output tiles to write

    // The output matrix (a tensor in TILE layout) and the dataflow buffer the results arrive in.
    TensorAccessor c(tensor::c);
    DataflowBuffer out(dfb::out);
    const uint32_t tile_size_bytes = out.get_entry_size();

    Noc noc;

    const uint32_t end_id = start_id + num_tiles;
    for (uint32_t i = start_id; i < end_id; ++i) {
        out.wait_front(1);
        noc.async_write(out, c, tile_size_bytes, {}, {.page_id = i});
        noc.async_write_barrier();  // This will wait until the write is done. As an alternative,
                                    // async_writes_flushed() can be faster because it waits
                                    // until the write request is sent. In that case, you have to
                                    // use async_write_barrier() at least once at the end of
                                    // data movement kernel to make sure all writes are done.
        out.pop_front(1);
    }
}
