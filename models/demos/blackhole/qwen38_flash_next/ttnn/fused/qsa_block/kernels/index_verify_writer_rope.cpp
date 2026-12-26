// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// index_verify, rope core writer: the rotated query tiles 0, 1 into the index query; rows b < blocks of the rotated
// pooled-key tiles 0, 1 into compressed cache rows index_b, columns 0..63.
// Compile-time args: 0 blocks, then TensorAccessorArgs: index query, cache, index 0, index 1.
// Runtime args: 0 index query, 1 cache, 2 index 0, 3 index 1 addresses.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "index_verify_rows.h"

using namespace index_verify;

void kernel_main() {
    constexpr uint32_t blocks = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    constexpr auto cache_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto index0_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto index1_args = TensorAccessorArgs<index0_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0));
    const auto cache = TensorAccessor(cache_args, get_arg_val<uint32_t>(1));
    const auto index0 = TensorAccessor(index0_args, get_arg_val<uint32_t>(2));
    const auto index1 = TensorAccessor(index1_args, get_arg_val<uint32_t>(3));
    const Noc noc;
    CircularBuffer(cb_stage).reserve_back(1);  // scratch: reserved once and never pushed
    const uint32_t stage_l1 = (CircularBuffer(cb_stage).get_write_ptr() + 63) & ~uint32_t{63};
    const uint32_t index_l1 = read_block_indices(noc, index0, index1, blocks);

    CircularBuffer(cb_out_q).wait_front(rope_tiles);
    for (uint32_t t = 0; t < rope_tiles; ++t) {
        noc.async_write(
            CircularBuffer(cb_out_q),
            out,
            out.get_aligned_page_size(),
            {.offset_bytes = t * tile_bytes},
            {.page_id = t});
    }
    noc.async_write_barrier();
    CircularBuffer(cb_out_q).pop_front(rope_tiles);

    CircularBuffer(cb_out_k).wait_front(rope_tiles);
    write_cache_rows(noc, cache, CircularBuffer(cb_out_k).get_read_ptr(), stage_l1, rope_tiles, 0, index_l1, blocks);
    CircularBuffer(cb_out_k).pop_front(rope_tiles);
}
