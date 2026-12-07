// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 host-API version of banked_writer.cpp. Pops entries from the DataflowBuffer bound as "in" and writes
// them, one page per entry, to a banked (interleaved) tensor through a TensorAccessor built from the tensor binding
// "dst_tensor". The legacy CircularBuffer path remains in banked_writer.cpp.
//
// Runtime args (named):
//   num_tiles: number of pages to write

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    std::uint32_t num_tiles = get_arg(args::num_tiles);

    DataflowBuffer dfb(dfb::in);
    Noc noc;

    const uint32_t ublock_size_tiles = 1;
    uint32_t tile_bytes = dfb.get_entry_size();
    const auto tensor_accessor = TensorAccessor(tensor::dst_tensor);

    // Write tiles from DFB to the banked (interleaved) tensor
    for (uint32_t i = 0; i < num_tiles; i += ublock_size_tiles) {
        dfb.wait_front(ublock_size_tiles);
        noc.async_write(dfb, tensor_accessor, tile_bytes, {}, {.page_id = i});
        noc.async_write_barrier();
        dfb.pop_front(ublock_size_tiles);
    }
}
