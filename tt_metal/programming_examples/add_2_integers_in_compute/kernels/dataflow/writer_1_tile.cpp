// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    // The dataflow buffer to read the result from, and the output tensor in DRAM to write it to
    DataflowBuffer dfb_out(dfb::out);
    TensorAccessor dst(tensor::dst);
    const uint32_t tile_size_bytes = dfb_out.get_entry_size();

    Noc noc;

    // Make sure there is a tile in the DFB
    dfb_out.wait_front(1);
    // write the tile to DRAM
    noc.async_write(dfb_out, dst, tile_size_bytes, {}, {.page_id = 0});
    noc.async_write_barrier();  // This will wait until the write is done. As an alternative,
                                // async_writes_flushed() can be faster because it waits
                                // until the write request is sent. In that case, you have to
                                // use async_write_barrier() at least once at the end of
                                // data movement kernel to make sure all writes are done.
    // Mark the tile as consumed
    dfb_out.pop_front(1);
}
