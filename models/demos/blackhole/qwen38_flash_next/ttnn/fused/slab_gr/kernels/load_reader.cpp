// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR load, reader: the slice's residual tiles into the resident buffer, where they stay for the down program.
#include "slices.h"
void kernel_main() {
    const uint32_t residual_addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1),
                   count = get_arg_val<uint32_t>(2), branch = get_arg_val<uint32_t>(3),
                   offset = get_arg_val<uint32_t>(4);
    constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden"),
                       slice = get_named_compile_time_arg_val("slice"),
                       tile_rows = get_named_compile_time_arg_val("tile_rows"), cb_x = 0, AHEAD = 2;
    constexpr auto residual_args = TensorAccessorArgs<0>();
    const auto residual = TensorAccessor(residual_args, residual_addr);
    const uint32_t bytes = get_tile_size(cb_x), base = get_write_ptr(cb_x);
    const auto read = [&](uint32_t r) {
        noc_async_read_set_trid(1 + r % AHEAD);
        read_pages(
            residual,
            (branch * tile_rows + first + r) * hidden + offset,
            slice,
            base + r * slice * bytes,
            bytes);
    };
    for (uint32_t r = 0; r < AHEAD && r < count; ++r) {
        read(r);
    }
    for (uint32_t r = 0; r < count; ++r) {
        noc_async_read_barrier_with_trid(1 + r % AHEAD);
        cb_push_back(cb_x, slice);
        if (r + AHEAD < count) {
            read(r + AHEAD);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
}
