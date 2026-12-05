// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// B2-QSA (new file; replaces the stock ttnn.embedding "diagonal" gather): one core per output row copies a byte range
// of one row-major source row into the output row (the wide indexer's row r holds [users x block_rows] scores; row r's
// own user segment is the one the top-k needs). Compile-time args: TensorAccessorArgs src, dst. Runtime args: 0 src, 1
// dst addresses, 2 row, 3 source byte offset, 4 bytes to copy. CB 0: scratch (one page of >= `bytes`, never pushed).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t row = get_arg_val<uint32_t>(2);
    const uint32_t src_offset = get_arg_val<uint32_t>(3);
    const uint32_t bytes = get_arg_val<uint32_t>(4);
    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_addr);
    const auto dst = TensorAccessor(dst_args, dst_addr);
    const Noc noc;
    CircularBuffer(0).reserve_back(1);
    const CoreLocalMem<volatile uint32_t> scratch(CircularBuffer(0).get_write_ptr());
    noc.async_read(src, scratch, bytes, {.page_id = row, .offset_bytes = src_offset}, {});
    noc.async_read_barrier();
    noc.async_write(scratch, dst, bytes, {}, {.page_id = row, .offset_bytes = 0});
    noc.async_write_barrier();
}
