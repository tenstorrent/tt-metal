// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/cpp/ttnn/kernel_lib/index_tile_dataflow.hpp"
#if defined(TOPK_PAD_LAST_TILE_W) || defined(TOPK_PAD_TILES)
#include "topk_fill_width_padding.hpp"
#endif
#ifdef TOPK_PAD_TILES
#include "api/scratchpad.h"
#endif

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

#include <cstdint>

void kernel_main() {
    // Runtime arguments
    const uint32_t start_ht = get_arg(args::start_ht);             // Starting height tile index
    const uint32_t start_wt = get_arg(args::start_wt);             // Starting width tile index for this core
    const bool is32_bit_data = get_arg(args::is32_bit_data) == 1;  // Flag indicating if indices data is 32-bit

    // Compile time args
    constexpr uint32_t Ht = get_arg(args::Ht);              // Total height tiles in tensor
    constexpr uint32_t Wt_local = get_arg(args::Wt_local);  // Width tiles assigned to this core
    constexpr uint32_t Wt = get_arg(args::Wt);              // Total width tiles in tensor

    // Constants
    constexpr uint32_t onetile = 1;

    // DRAM tensor accessor
    const auto s = TensorAccessor(tensor::input);

    const Noc noc;
    DataflowBuffer dfb_in0(dfb::input);
    DataflowBuffer dfb_in1(dfb::index);
    const uint32_t tile_bytes_in0 = dfb_in0.get_entry_size();

#if not GENERATE_INDICES
    // Precomputed indices tensor accessor
    const auto indices_accessor = TensorAccessor(tensor::indices);
    const uint32_t tile_bytes_in1 = dfb_in1.get_entry_size();
#endif  // not GENERATE_INDICES

#ifdef TOPK_PAD_TILES
    // Tiles past the end of the row (the host padded the multi-core width up to a power of two) are copies of one
    // pad tile, filled once: filling each of them in place takes ~15 us of scalar stores.
    Scratchpad<topk_pad_t> pad_tile(scratch::pad_tile);
    if (start_wt + Wt_local > Wt) {
        topk_fill_pad_tile(reinterpret_cast<uint32_t>(&pad_tile.local_mem()[0]));
    }
#endif

    for (uint32_t i = start_ht; i < Ht; ++i) {
        for (uint32_t j = start_wt; j < start_wt + Wt_local; ++j) {
            // Stream input value tile from DRAM to local circular buffer
            dfb_in0.reserve_back(onetile);
            if (j < Wt) {
                noc.async_read(s, dfb_in0, tile_bytes_in0, {.page_id = (i * Wt) + j}, {.offset_bytes = 0});
                noc.async_read_barrier();
#ifdef TOPK_PAD_LAST_TILE_W
                if (j == Wt - 1) {
                    topk_fill_width_padding(dfb_in0.get_write_ptr());
                }
#endif
            }
#ifdef TOPK_PAD_TILES
            else {
                noc.async_read(pad_tile, dfb_in0, tile_bytes_in0, {.offset_bytes = 0}, {.offset_bytes = 0});
                noc.async_read_barrier();
            }
#endif
            dfb_in0.push_back(onetile);
#if GENERATE_INDICES
            // Generate corresponding index tile for position tracking during sort
            if (is32_bit_data) {
                dataflow_kernel_lib::generate_index_tile<uint32_t>(
                    dfb_in1, j);  // Generate indices for width position j
            } else {
                dataflow_kernel_lib::generate_index_tile<uint16_t>(
                    dfb_in1, j);  // Generate indices for width position j
            }
#else
            // Read precomputed indices to circular buffer
            dfb_in1.reserve_back(onetile);
            noc.async_read(indices_accessor, dfb_in1, tile_bytes_in1, {.page_id = i * Wt + j}, {.offset_bytes = 0});
            noc.async_read_barrier();
            dfb_in1.push_back(onetile);
#endif  // GENERATE_INDICES
        }  // j loop
    }  // i loop
}
