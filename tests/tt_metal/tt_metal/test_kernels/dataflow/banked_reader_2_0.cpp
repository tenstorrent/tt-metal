// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 host-API version of banked_reader.cpp. Reads the pages of a banked (interleaved) tensor through a
// TensorAccessor built from the tensor binding "src_tensor" and pushes them, one entry per page, into the
// DataflowBuffer bound as "out". The legacy CircularBuffer path remains in banked_reader.cpp.
//
// Runtime args (named):
//   num_tiles: number of pages to read

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    std::uint32_t num_tiles = get_arg(args::num_tiles);

    DataflowBuffer dfb(dfb::out);
    Noc noc;

    const uint32_t ublock_size_tiles = 1;
    uint32_t tile_bytes = dfb.get_entry_size();
    const auto tensor_accessor = TensorAccessor(tensor::src_tensor);

    // read tiles from src to DFB
    for (uint32_t i = 0; i < num_tiles; i += ublock_size_tiles) {
        dfb.reserve_back(ublock_size_tiles);
        noc.async_read(tensor_accessor, dfb, tile_bytes, {.page_id = i}, {});
        noc.async_read_barrier();
        dfb.push_back(ublock_size_tiles);
    }
}
