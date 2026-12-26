// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ids accept: lane u's count a_u = its leading rows j whose argmax equals its draft j (where the draft mask is
// set), then its next token argmax[u R + a_u]. The counts go to the persistent row (its pad lanes stay) and count tiles
// (element 0 of tile u), and with the next tokens to a new row [a_0 .. | t_0 .. ]. Compile-time args: 0 lanes, 1 rows,
// then TensorAccessorArgs argmax, drafts, mask, count row, count tiles, out. Runtime args: those six addresses.
#include "lane_ids.h"
#include "../../kernels/settle.h"

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    constexpr auto argmax_args = TensorAccessorArgs<2>();
    constexpr auto drafts_args = TensorAccessorArgs<argmax_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<drafts_args.next_compile_time_args_offset()>();
    constexpr auto row_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto tiles_args = TensorAccessorArgs<row_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<tiles_args.next_compile_time_args_offset()>();
    const uint32_t argmax = get_write_ptr(0), drafts = argmax + ROW_BYTES, mask = argmax + 2 * ROW_BYTES;
    const uint32_t row = argmax + 3 * ROW_BYTES, out = argmax + 4 * ROW_BYTES, tiles = argmax + 5 * ROW_BYTES;
    const auto counts = TensorAccessor(row_args, get_arg_val<uint32_t>(3));
    const auto count_tiles = TensorAccessor(tiles_args, get_arg_val<uint32_t>(4));
    noc_async_read(TensorAccessor(argmax_args, get_arg_val<uint32_t>(0)).get_noc_addr(0), argmax, ROW_BYTES);
    noc_async_read(TensorAccessor(drafts_args, get_arg_val<uint32_t>(1)).get_noc_addr(0), drafts, ROW_BYTES);
    noc_async_read(TensorAccessor(mask_args, get_arg_val<uint32_t>(2)).get_noc_addr(0), mask, ROW_BYTES);
    noc_async_read(counts.get_noc_addr(0), row, ROW_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t w = 0; w < 16 * lanes; ++w) {
        words(tiles)[w] = 0;
    }
    for (uint32_t u = 0; u < lanes; ++u) {
        uint32_t count = 0;
        while (count + 1 < rows && words(mask)[u * rows + count] != 0 &&
               words(argmax)[u * rows + count] == words(drafts)[u * rows + count]) {
            ++count;
        }
        words(row)[u] = words(out)[u] = words(tiles)[16 * u] = fp32_of(count);
        words(out)[lanes + u] = words(argmax)[u * rows + count];
    }
    fence();
    settle(out + (2 * lanes - 1) * 4);
    noc_async_write(row, counts.get_noc_addr(0), ROW_BYTES);
    for (uint32_t u = 0; u < lanes; ++u) {
        noc_async_write(tiles + 64 * u, count_tiles.get_noc_addr(u), 64);
    }
    noc_async_write(out, TensorAccessor(out_args, get_arg_val<uint32_t>(5)).get_noc_addr(0), 2 * lanes * 4);
    noc_async_write_barrier();
}
