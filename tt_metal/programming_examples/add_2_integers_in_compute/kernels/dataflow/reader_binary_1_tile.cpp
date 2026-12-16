// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    // Accessors for the input tensors in DRAM: they know the tensors' addresses and page layout, both supplied by the
    // host through this kernel's tensor bindings.
    TensorAccessor in0(tensor::src0);
    TensorAccessor in1(tensor::src1);

    // The dataflow buffers to read the tiles into
    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);

    // The size of one DFB entry. The host sized the entries to one tile, which is also the tensors' page size in
    // TILE layout.
    const uint32_t tile_size_bytes = dfb_in0.get_entry_size();

    Noc noc;

    // Read the tile from DRAM into the first DFB
    dfb_in0.reserve_back(1);                                            // wait for a free entry
    noc.async_read(in0, dfb_in0, tile_size_bytes, {.page_id = 0}, {});  // read
    noc.async_read_barrier();                                           // wait until the read is done
    dfb_in0.push_back(1);                                               // mark the tile as ready

    // same process for the second input (different DFB and input tensor)
    dfb_in1.reserve_back(1);
    noc.async_read(in1, dfb_in1, tile_size_bytes, {.page_id = 0}, {});
    noc.async_read_barrier();
    dfb_in1.push_back(1);
}
