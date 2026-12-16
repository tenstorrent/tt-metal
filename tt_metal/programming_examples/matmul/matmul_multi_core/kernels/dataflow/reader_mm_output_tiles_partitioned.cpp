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
    constexpr uint32_t Kt = get_arg(args::Kt);                           // number of tiles in K dimension
    constexpr uint32_t Nt = get_arg(args::Nt);                           // number of tiles in N dimension
    const uint32_t output_tile_start_id = get_arg(args::start_tile_id);  // starting tile ID for output tiles
    const uint32_t num_output_tiles = get_arg(args::num_output_tiles);   // number of output tiles to read

    // The input matrices (tensors in TILE layout: one tile per page) and the dataflow buffers to read them into.
    TensorAccessor a(tensor::a);
    TensorAccessor b(tensor::b);
    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    const uint32_t tile_size_bytes = in0.get_entry_size();

    Noc noc;

    // For each output tile this node computes, read the row of A tiles and the column of B tiles it depends on.
    for (uint32_t output_tile = 0; output_tile < num_output_tiles; output_tile++) {
        uint32_t current_tile_id = output_tile_start_id + output_tile;

        uint32_t out_row = current_tile_id / Nt;  // Which row in output
        uint32_t out_col = current_tile_id % Nt;  // Which col in output

        for (uint32_t k = 0; k < Kt; k++) {
            uint32_t tile_A = out_row * Kt + k;  // A is MK, so we stride by Kt
            {
                in0.reserve_back(1);
                noc.async_read(a, in0, tile_size_bytes, {.page_id = tile_A}, {});
                noc.async_read_barrier();
                in0.push_back(1);
            }

            uint32_t tile_B = k * Nt + out_col;  // B is KN, so we stride by Nt
            {
                in1.reserve_back(1);
                noc.async_read(b, in1, tile_size_bytes, {.page_id = tile_B}, {});
                noc.async_read_barrier();
                in1.push_back(1);
            }
        }
    }
}
