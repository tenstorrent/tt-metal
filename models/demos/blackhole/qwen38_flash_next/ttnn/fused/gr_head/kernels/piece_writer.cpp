// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// A down helper's writer in the GR head: row 0 of its `tiles` per-branch fp32 partial tiles (row_pieces.h) into the
// exchange core's staging CB (one address on every core that declares it) at piece offsets first + i * stride, then
// one increment of the exchange core's staged semaphore.
// Compile-time args: 0 src cb, 1 tiles, 2 half-row bytes, 3 face bytes, 4 staging cb, 5 staged semaphore id.
// Runtime args: 0-1 the exchange core's NoC (x, y), 2 first piece offset, 3 piece stride (bytes).

#include "row_pieces.h"

void kernel_main() {
    constexpr uint32_t src_cb = get_compile_time_arg_val(0);
    constexpr uint32_t tiles = get_compile_time_arg_val(1);
    constexpr uint32_t half_row_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t staging_cb = get_compile_time_arg_val(4);
    constexpr uint32_t staged_sem = get_compile_time_arg_val(5);
    const uint32_t x = get_arg_val<uint32_t>(0);
    const uint32_t y = get_arg_val<uint32_t>(1);
    cb_wait_front(src_cb, tiles);
    ship_row_pieces<half_row_bytes, face_bytes>(
        get_read_ptr(src_cb),
        get_tile_size(src_cb),
        tiles,
        x,
        y,
        get_write_ptr(staging_cb) + get_arg_val<uint32_t>(2),
        get_arg_val<uint32_t>(3));
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(staged_sem)), 1);
    noc_async_atomic_barrier();
    cb_pop_front(src_cb, tiles);
}
