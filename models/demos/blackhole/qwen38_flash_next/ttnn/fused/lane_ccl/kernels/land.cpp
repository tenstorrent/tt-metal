// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ccl gather, a landing core: BRISC copies its group of the device's own tiles into the gathered pages, NCRISC the
// three peers' once they landed.
// Compile-time args: 0 output of 32-row tiles, then TensorAccessorArgs hidden, output.
// Runtime args: 0 rank, 1 group, 2 hidden, 3 output, 4 landing addresses, 5-7 the counters.
#include "lane_ccl.h"

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0), group = get_arg_val<uint32_t>(1), tiles = group_size(group);
    constexpr bool whole_tiles = get_compile_time_arg_val(0) != 0;
    constexpr auto hidden_args = TensorAccessorArgs<1>();
    constexpr auto out_args = TensorAccessorArgs<hidden_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(3));
    // rows 16 .. 31: zeros, so nothing stale enters a product of rows
    const uint32_t zeros = get_write_ptr(cb_out) + (noc_index + 1) * group_tiles * half_bytes;
    for (uint32_t done = 0; done < half_bytes; done += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), zeros + done, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    const auto write = [&](uint32_t q, uint32_t from) {
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t page = q * slice_tiles + group_first(group) + t;
            noc_async_write(from + t * half_bytes, out.get_noc_addr(page), half_bytes);
            if constexpr (whole_tiles) {
                noc_async_write(zeros, out.get_noc_addr(page, half_bytes), half_bytes);
            }
        }
    };
#if defined(COMPILE_FOR_BRISC)
    const auto hidden = TensorAccessor(hidden_args, get_arg_val<uint32_t>(2));
    const uint32_t own = get_write_ptr(cb_out);
    for (uint32_t t = 0; t < tiles; ++t) {
        noc_async_read(hidden.get_noc_addr(group_first(group) + t), own + t * half_bytes, half_bytes);
    }
    noc_async_read_barrier();
    write(rank, own);
#else
    Counters counters;
    counters.load(5);
    const uint32_t call = counters.call();
    counters.wait(call, devices - 1);
    for (uint32_t q = 0; q < devices; ++q) {
        if (q != rank) {
            write(q, landing_slot(get_arg_val<uint32_t>(4), call, q));
        }
    }
    counters.step(call);
#endif
    noc_async_write_barrier();
}
