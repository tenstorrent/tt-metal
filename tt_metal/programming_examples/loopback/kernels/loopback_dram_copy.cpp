// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // Number of tiles to copy: a named runtime argument, set by the host in ProgramRunArgs.
    const uint32_t num_tiles = get_arg(args::num_tiles);

    // Accessors for the source and destination tensors in DRAM. The tensors' addresses and page layout come from the
    // kernel's tensor bindings.
    TensorAccessor input(tensor::input);
    TensorAccessor output(tensor::output);

    // The L1 staging area. The host sized it to one tile, which is also the tensors' page size (TILE layout).
    Scratchpad<uint8_t> staging(scratch::staging);
    const uint32_t tile_size_bytes = staging.size_in_bytes();

    Noc noc;
    for (uint32_t i = 0; i < num_tiles; i++) {
        // Issue a read to the NoC and write to the L1 scratchpad. This operation is asynchronous,
        // thus a barrier is needed to ensure that the read is complete before the write.
        noc.async_read(input, staging, tile_size_bytes, {.page_id = i}, {});
        noc.async_read_barrier();
        // Write back the tile to the destination DRAM tensor.
        // Again, this is an asynchronous operation, so we need a barrier to ensure the write
        // is complete before the next iteration overwrites the scratchpad.
        noc.async_write(staging, output, tile_size_bytes, {}, {.page_id = i});
        noc.async_write_barrier();
    }
}
