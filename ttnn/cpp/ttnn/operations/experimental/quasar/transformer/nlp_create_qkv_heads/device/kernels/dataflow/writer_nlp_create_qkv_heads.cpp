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
    constexpr std::uint32_t num_q_heads = get_arg(args::num_q_heads);
    constexpr std::uint32_t num_kv_heads = get_arg(args::num_kv_heads);
    constexpr std::uint32_t head_dim = get_arg(args::head_dim);
    constexpr std::uint32_t seq_tiles = get_arg(args::seq_tiles);
    const std::uint32_t start_unit = get_arg(args::start_unit);
    const std::uint32_t num_units = get_arg(args::num_units);

    constexpr std::uint32_t tile_width = 32;
    constexpr std::uint32_t head_tiles = head_dim / tile_width;
    constexpr std::uint32_t num_sections = num_kv_heads > 0 ? 3 : 1;
    constexpr std::uint32_t unit_tiles = num_sections * head_tiles;

    const std::uint32_t num_threads = get_num_threads();
    const std::uint32_t thread_id = get_my_thread_id();
    const std::uint32_t num_tiles = num_units * unit_tiles;

    const auto q_accessor = TensorAccessor(tensor::q);
    const auto k_accessor = TensorAccessor(tensor::k);
    const auto v_accessor = TensorAccessor(tensor::v);
    DataflowBuffer dfb_in(dfb::in);
    Noc noc;

    // STRIDED pairs reader p with writer p % num_threads, so writer t receives tiles t, t + num_threads, ...
    for (std::uint32_t k = thread_id; k < num_tiles; k += num_threads) {
        const std::uint32_t unit = start_unit + k / unit_tiles;
        const std::uint32_t seq_tile = unit / num_q_heads;
        const std::uint32_t head = unit % num_q_heads;
        const std::uint32_t section = (k % unit_tiles) / head_tiles;
        const std::uint32_t head_col = k % head_tiles;
        const std::uint32_t page_id = (head * seq_tiles + seq_tile) * head_tiles + head_col;
        if (section == 0) {
            noc.async_write<NocOptions::TXN_ID>(dfb_in, q_accessor, {}, {.page_id = page_id});
        } else if (section == 1) {
            noc.async_write<NocOptions::TXN_ID>(dfb_in, k_accessor, {}, {.page_id = page_id});
        } else {
            noc.async_write<NocOptions::TXN_ID>(dfb_in, v_accessor, {}, {.page_id = page_id});
        }
    }

    dfb_in.finish();
    dfb_in.write_barrier(noc);
}
