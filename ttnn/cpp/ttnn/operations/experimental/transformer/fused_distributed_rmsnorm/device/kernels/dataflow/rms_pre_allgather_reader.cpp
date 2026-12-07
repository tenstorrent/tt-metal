// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * This kernel reads the layernorm inputs from interleaved dram.
 */

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "api/debug/assert.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t num_tile_cols = get_arg(args::num_tile_cols);
    constexpr uint32_t block_size = get_arg(args::block_size);

    const uint32_t tile_row_start = get_arg(args::tile_row_start);
    const uint32_t tile_row_end = get_arg(args::tile_row_end);

    const auto input_accessor = TensorAccessor(tensor::input);

    Noc noc;
    DataflowBuffer dfb_input(dfb::input);

    const uint32_t input_tile_bytes = dfb_input.get_tile_size();

    // Generate constant tiles for reduce scalar
    DataflowBuffer dfb_reduce_scalar(dfb::reduce_scalar);
    dataflow_kernel_lib::
        calculate_and_prepare_reduce_scaler<dfb::reduce_scalar, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            dfb_reduce_scalar);

    for (uint32_t tile_row = tile_row_start; tile_row < tile_row_end; tile_row++) {
        uint32_t input_tile_idx = tile_row * num_tile_cols;
        // read input tiles
        for (uint32_t col_tile = 0; col_tile < num_tile_cols; col_tile += block_size) {
            dfb_input.reserve_back(block_size);
            uint32_t input_wr_offset = 0;
            for (uint32_t r = 0; r < block_size && col_tile + r < num_tile_cols; r++) {
                noc.async_read(
                    input_accessor,
                    dfb_input,
                    input_tile_bytes,
                    {.page_id = input_tile_idx},
                    {.offset_bytes = input_wr_offset});
                input_wr_offset += input_tile_bytes;
                input_tile_idx++;
            }
            noc.async_read_barrier();
            dfb_input.push_back(block_size);
        }
    }
}
