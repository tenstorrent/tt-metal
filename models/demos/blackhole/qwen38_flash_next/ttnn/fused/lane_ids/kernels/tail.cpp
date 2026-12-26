// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ids tail of a verify pass: with row u R + a_u the lane's last committed row, the first draft (the alignment
// argmax there), the readback row [a | next token | first draft | argmax | alignment argmax] and the positions P_u +
// (a_u + 1) active_u. Other cores of the program pick the residual rows (pick.cpp). Compile-time args: 0 lanes, 1 rows,
// then TensorAccessorArgs accept row, argmax, alignment argmax, active, positions,
//   readback. Runtime args: those six addresses.
#include "lane_ids.h"
#include "../../kernels/settle.h"

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    constexpr auto accept_args = TensorAccessorArgs<2>();
    constexpr auto argmax_args = TensorAccessorArgs<accept_args.next_compile_time_args_offset()>();
    constexpr auto alignment_args = TensorAccessorArgs<argmax_args.next_compile_time_args_offset()>();
    constexpr auto active_args = TensorAccessorArgs<alignment_args.next_compile_time_args_offset()>();
    constexpr auto positions_args = TensorAccessorArgs<active_args.next_compile_time_args_offset()>();
    constexpr auto readback_args = TensorAccessorArgs<positions_args.next_compile_time_args_offset()>();
    constexpr uint32_t readback_bytes = 3 * lanes * 4 + 2 * ROW_BYTES;
    const uint32_t accept = get_write_ptr(0), argmax = accept + ROW_BYTES, alignment = accept + 2 * ROW_BYTES;
    const uint32_t active = accept + 3 * ROW_BYTES, position = accept + 4 * ROW_BYTES,
                   readback = accept + 5 * ROW_BYTES;
    const auto positions = TensorAccessor(positions_args, get_arg_val<uint32_t>(4));
    noc_async_read(TensorAccessor(accept_args, get_arg_val<uint32_t>(0)).get_noc_addr(0), accept, 2 * lanes * 4);
    noc_async_read(TensorAccessor(argmax_args, get_arg_val<uint32_t>(1)).get_noc_addr(0), argmax, ROW_BYTES);
    noc_async_read(TensorAccessor(alignment_args, get_arg_val<uint32_t>(2)).get_noc_addr(0), alignment, ROW_BYTES);
    noc_async_read(TensorAccessor(active_args, get_arg_val<uint32_t>(3)).get_noc_addr(0), active, ROW_BYTES);
    noc_async_read(positions.get_noc_addr(0), position, ROW_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t* out = words(readback);
    for (uint32_t u = 0; u < lanes; ++u) {
        const uint32_t count = int_of(words(accept)[u]);
        out[u] = words(accept)[u];
        out[lanes + u] = words(accept)[lanes + u];
        out[2 * lanes + u] = words(alignment)[u * rows + count];
        words(position)[u] += (count + 1) * words(active)[u];
    }
    for (uint32_t r = 0; r < 32; ++r) {
        out[3 * lanes + r] = words(argmax)[r];
        out[3 * lanes + 32 + r] = words(alignment)[r];
    }
    fence();
    settle(readback + (3 * lanes + 63) * 4);
    noc_async_write(readback, TensorAccessor(readback_args, get_arg_val<uint32_t>(5)).get_noc_addr(0), readback_bytes);
    noc_async_write(position, positions.get_noc_addr(0), ROW_BYTES);
    noc_async_write_barrier();
}
