// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Token ids and probabilities of 32 rows, each as line 0 of one FP32 tile, zeros below.
//
// Compile-time args: 0.. accessors of the token and probability tensors. Common runtime args: 0-1 their addresses.
// Runtime args: 0 tile row, which is the page of both outputs.

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "stats.hpp"

void kernel_main() {
    using namespace sampler;
    constexpr auto token_args = TensorAccessorArgs<0>();
    constexpr auto probability_args = TensorAccessorArgs<token_args.next_compile_time_args_offset()>();
    const auto token = TensorAccessor(token_args, get_common_arg_val<uint32_t>(0));
    const auto probability = TensorAccessor(probability_args, get_common_arg_val<uint32_t>(1));
    const uint32_t page = get_arg_val<uint32_t>(0);

    const uint32_t scratch = get_write_ptr(CB_SCRATCH);
    Noc noc;
    noc.async_write_zeros(CoreLocalMem<uint32_t>(scratch), 2 * TILE_BYTES);
    noc.write_zeros_l1_barrier();

    cb_wait_front(CB_MERGED, 1);
    auto* merged = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_MERGED));
    auto* tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t i = 0; i < ROWS; ++i) {
        tiles[first_line_word(i)] = merged[ID * BLOCK_BYTES / 4 + block_word(i)];
        tiles[TILE_BYTES / 4 + first_line_word(i)] = merged[PEAK * BLOCK_BYTES / 4 + block_word(i)];
    }
    noc_async_write(scratch, token.get_noc_addr(page), TILE_BYTES);
    noc_async_write(scratch + TILE_BYTES, probability.get_noc_addr(page), TILE_BYTES);
    noc_async_write_barrier();
    cb_pop_front(CB_MERGED, 1);
}
