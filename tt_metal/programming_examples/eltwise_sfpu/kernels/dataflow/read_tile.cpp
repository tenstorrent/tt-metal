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

    // The input tensor (address and page layout come from the kernel's tensor binding) and the DFB to read into.
    TensorAccessor src(tensor::src);
    DataflowBuffer in(dfb::in);

    // One DFB entry is one tile, which is also the tensor's page size.
    const uint32_t tile_size_bytes = in.get_entry_size();

    Noc noc;

    // Loop over all the tiles and read them into the dataflow buffer
    for (uint32_t i = 0; i < n_tiles; i++) {
        // First make sure there is space in the dataflow buffer to be written to.
        in.reserve_back(1);
        // read the tile into the dataflow buffer
        noc.async_read(src, in, tile_size_bytes, {.page_id = i}, {});

        noc.async_read_barrier();  // Wait until the tile read is done
        in.push_back(1);           // mark the tile as ready. From this point forward kernels
                                   // calling `wait_front` will see this tile
    }
}
