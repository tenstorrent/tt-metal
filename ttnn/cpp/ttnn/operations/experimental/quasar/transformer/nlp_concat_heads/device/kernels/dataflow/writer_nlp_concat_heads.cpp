// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr std::uint32_t num_heads = get_arg(args::num_heads);
    constexpr std::uint32_t head_dim = get_arg(args::head_dim);
    const std::uint32_t start_seq_tile = get_arg(args::start_seq_tile);
    const std::uint32_t num_seq_tiles = get_arg(args::num_seq_tiles);

    constexpr std::uint32_t tile_width = 32;
    constexpr std::uint32_t row_tiles = num_heads * (head_dim / tile_width);

    const std::uint32_t num_threads = get_num_threads();
    const std::uint32_t thread_id = get_my_thread_id();
    const std::uint32_t num_tiles = num_seq_tiles * row_tiles;
    const std::uint32_t first_page = start_seq_tile * row_tiles;

    const auto out_accessor = TensorAccessor(tensor::out);
    DataflowBuffer dfb_in(dfb::in);
    Noc noc;

    // STRIDED pairs reader p with writer p % num_threads, so writer t receives output tiles t, t + num_threads, ...
    for (std::uint32_t k = thread_id; k < num_tiles; k += num_threads) {
        noc.async_write<NocOptions::TXN_ID>(dfb_in, out_accessor, {}, {.page_id = first_page + k});
    }

    dfb_in.finish();
    dfb_in.write_barrier(noc);
}
