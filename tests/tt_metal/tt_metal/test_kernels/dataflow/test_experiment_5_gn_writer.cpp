// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr std::uint32_t tile_rows = get_arg(args::tile_rows);
    constexpr std::uint32_t tile_cols = get_arg(args::tile_cols);
    constexpr std::uint32_t tensor_tile_cols = get_arg(args::tensor_tile_cols);
    constexpr std::uint32_t num_neos = get_arg(args::num_neos);
    constexpr std::uint32_t rows_per_neo = tile_rows / num_neos;
    const std::uint32_t first_tile_row = get_arg(args::first_tile_row);
    const std::uint32_t first_tile_col = get_arg(args::first_tile_col);

    const auto out_accessor = TensorAccessor(tensor::out);
    DataflowBuffer dfb_out(dfb::out);
    Noc noc;

    for (std::uint32_t col = 0; col < tile_cols; ++col) {
        for (std::uint32_t j = 0; j < rows_per_neo; ++j) {
            for (std::uint32_t neo = 0; neo < num_neos; ++neo) {
                const std::uint32_t tile_row = first_tile_row + j * num_neos + neo;
                noc.async_write<NocOptions::TXN_ID>(
                    dfb_out, out_accessor, {}, {.page_id = tile_row * tensor_tile_cols + first_tile_col + col});
            }
        }
    }

    dfb_out.finish();
    dfb_out.write_barrier(noc);
}
