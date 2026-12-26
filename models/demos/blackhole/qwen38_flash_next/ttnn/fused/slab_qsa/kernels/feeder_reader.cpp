// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Feeder, reader: this feeder's chunks of cache rows, ROW_MAJOR.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "attn_common.h"
void kernel_main() {
    const uint32_t position_addr = get_arg_val<uint32_t>(0), cache_addr = get_arg_val<uint32_t>(1),
                   feeder = get_arg_val<uint32_t>(2);
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows"),
                       feeders = get_named_compile_time_arg_val("feeders");
    constexpr uint32_t row_bytes = 2 * DIM_TILES * 64;
    constexpr auto position_args = TensorAccessorArgs<0>();
    constexpr auto cache_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    const auto position = TensorAccessor(position_args, position_addr);
    const auto cache = TensorAccessor(cache_args, cache_addr);
    cb_reserve_back(cb_scratch, 1);
    const uint32_t scratch = get_write_ptr(cb_scratch);
    noc_async_read(position.get_noc_addr(0), scratch, 4);
    noc_async_read_barrier();
    const uint32_t chunks = chunks_of(*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch), rows);
    cb_reserve_back(cb_ctl, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl)) =
        chunks > feeder ? (chunks - feeder + feeders - 1) / feeders : 0;
    cb_push_back(cb_ctl, 1);
    for (uint32_t c = feeder; c < chunks; c += feeders) {
        cb_reserve_back(cb_rm, KV_TILES);
        uint32_t l1 = get_write_ptr(cb_rm);
        for (uint32_t r = c * CHUNK_ROWS; r < (c + 1) * CHUNK_ROWS; ++r, l1 += row_bytes) {
            noc_async_read(cache.get_noc_addr(r), l1, row_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_rm, KV_TILES);
    }
    noc_async_read_barrier();
}
