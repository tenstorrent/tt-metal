// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

void kernel_main() {
    constexpr std::uint32_t tile_rows = get_arg(args::tile_rows);
    constexpr std::uint32_t tile_cols = get_arg(args::tile_cols);
    constexpr std::uint32_t tensor_tile_cols = get_arg(args::tensor_tile_cols);
    constexpr std::uint32_t chunk_cols = get_arg(args::chunk_cols);
    constexpr std::uint32_t num_neos = get_arg(args::num_neos);
    constexpr std::uint32_t rows_per_neo = tile_rows / num_neos;
    const std::uint32_t first_tile_row = get_arg(args::first_tile_row);
    const std::uint32_t first_tile_col = get_arg(args::first_tile_col);

    dataflow_kernel_lib::prepare_reduce_scaler<dfb::scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_COL>(
        1.0f);

    const auto in_accessor = TensorAccessor(tensor::in);
    DataflowBuffer dfb_in(dfb::in);
    Noc noc;
    auto read_tile = [&](std::uint32_t j, std::uint32_t neo, std::uint32_t col) {
        const std::uint32_t tile_row = first_tile_row + j * num_neos + neo;
        noc.async_read<NocOptions::TXN_ID>(
            in_accessor, dfb_in, {.page_id = tile_row * tensor_tile_cols + first_tile_col + col}, {});
    };

    // Statistics pass, in the Neos' (column chunk, row, column) order.
    for (std::uint32_t first_col = 0; first_col < tile_cols; first_col += chunk_cols) {
        const std::uint32_t num_cols = std::min(chunk_cols, tile_cols - first_col);
        for (std::uint32_t j = 0; j < rows_per_neo; ++j) {
            for (std::uint32_t c = 0; c < num_cols; ++c) {
                for (std::uint32_t neo = 0; neo < num_neos; ++neo) {
                    read_tile(j, neo, first_col + c);
                }
            }
        }
    }

    // Apply pass, column by column so one (a, b) pair serves a run of tiles.
    for (std::uint32_t col = 0; col < tile_cols; ++col) {
        for (std::uint32_t j = 0; j < rows_per_neo; ++j) {
            for (std::uint32_t neo = 0; neo < num_neos; ++neo) {
                read_tile(j, neo, col);
            }
        }
    }

    dfb_in.finish();
}
