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
    constexpr std::uint32_t seq_tiles = get_arg(args::seq_tiles);
    const std::uint32_t start_seq_tile = get_arg(args::start_seq_tile);
    const std::uint32_t num_seq_tiles = get_arg(args::num_seq_tiles);

    constexpr std::uint32_t tile_width = 32;
    constexpr std::uint32_t head_tiles = head_dim / tile_width;
    constexpr std::uint32_t row_tiles = num_heads * head_tiles;
    constexpr std::uint32_t head_stride_tiles = seq_tiles * head_tiles;

    const std::uint32_t num_threads = get_num_threads();
    const std::uint32_t thread_id = get_my_thread_id();
    const std::uint32_t num_tiles = num_seq_tiles * row_tiles;

    const auto in_accessor = TensorAccessor(tensor::in);
    DataflowBuffer dfb_in(dfb::in);
    Noc noc;

    // Tiles are produced in output order; thread t takes every num_threads-th one.
    for (std::uint32_t k = thread_id; k < num_tiles; k += num_threads) {
        const std::uint32_t seq_tile = start_seq_tile + k / row_tiles;
        const std::uint32_t col = k % row_tiles;
        const std::uint32_t head = col / head_tiles;
        const std::uint32_t head_col = col % head_tiles;
        const std::uint32_t page_id = head * head_stride_tiles + seq_tile * head_tiles + head_col;
        noc.async_read<NocOptions::TXN_ID>(in_accessor, dfb_in, {.page_id = page_id}, {});
    }

    dfb_in.finish();
}
