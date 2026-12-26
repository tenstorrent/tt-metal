// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// A lead's writer when the GR head runs inside gdn_core (the exchange core casts every row; row_pieces.h): two posts
// of the exchange core's staged counter, in the order gdn_in/kernels/xchg.cpp counts them:
//   1. row 0 of branch c's u tiles into the staging's u region at c x width x 64 B and row 0 of its stats tile at
//      piece c of the GR slot, then one post (the u row and the stats are ready);
//   2. row 0 of the core's low-rank tiles into the low-rank/normalized region at c x columns x 64 B and row 0 of
//      branch c's normalized tiles after the low-rank row at c x width x 64 B, then one post; the lead holding the
//      injection columns also writes the injection tile to its tensor.
// Compile-time args: 0 stats cb, 1 u cb, 2 low-rank cb, 3 injection cb (0xFF none), 4 normalized cb, 5 width tiles,
//   6 columns, 7 staged sem, 8 piece bytes, 9 u region, 10 low-rank/normalized region (staging offsets), 11 low-rank
//   tiles (whole row), 12.. TensorAccessorArgs (injection).
// Runtime args: 0-1 exchange core NoC (x, y), 2 lead index c, 3 staging addr, 4 injection addr.

#include "row_pieces.h"

constexpr uint32_t c_sout = get_compile_time_arg_val(0);
constexpr uint32_t c_u = get_compile_time_arg_val(1);
constexpr uint32_t c_lr = get_compile_time_arg_val(2);
constexpr uint32_t c_inj = get_compile_time_arg_val(3);
constexpr uint32_t c_nout = get_compile_time_arg_val(4);
constexpr uint32_t width_tiles = get_compile_time_arg_val(5);
constexpr uint32_t columns = get_compile_time_arg_val(6);
constexpr uint32_t staged_sem = get_compile_time_arg_val(7);
constexpr uint32_t piece_bytes = get_compile_time_arg_val(8);
constexpr uint32_t u_region = get_compile_time_arg_val(9);
constexpr uint32_t ln_region = get_compile_time_arg_val(10);
constexpr uint32_t lowrank_tiles = get_compile_time_arg_val(11);
constexpr uint32_t row_bytes = 64;  // a bf16 row piece

void kernel_main() {
    constexpr auto inj_args = TensorAccessorArgs<12>();
    const uint32_t xx = get_arg_val<uint32_t>(0);
    const uint32_t xy = get_arg_val<uint32_t>(1);
    const uint32_t lead = get_arg_val<uint32_t>(2);
    const uint32_t staging = get_arg_val<uint32_t>(3);
    const uint64_t staged = get_noc_addr(xx, xy, get_semaphore(staged_sem));
    {
        cb_wait_front(c_u, width_tiles);
        ship_row_pieces<32, 512>(
            get_read_ptr(c_u),
            get_tile_size(c_u),
            width_tiles,
            xx,
            xy,
            staging + u_region + lead * width_tiles * row_bytes,
            row_bytes);
        cb_wait_front(c_sout, 1);
        ship_row_pieces<32, 512>(
            get_read_ptr(c_sout), get_tile_size(c_sout), 1, xx, xy, staging + lead * piece_bytes, 0);
        noc_async_write_barrier();
        noc_semaphore_inc(staged, 1);
        noc_async_atomic_barrier();
        cb_pop_front(c_u, width_tiles);
        cb_pop_front(c_sout, 1);
    }
    {
        cb_wait_front(c_lr, columns);
        ship_row_pieces<32, 512>(
            get_read_ptr(c_lr),
            get_tile_size(c_lr),
            columns,
            xx,
            xy,
            staging + ln_region + lead * columns * row_bytes,
            row_bytes);
        cb_wait_front(c_nout, width_tiles);
        ship_row_pieces<32, 512>(
            get_read_ptr(c_nout),
            get_tile_size(c_nout),
            width_tiles,
            xx,
            xy,
            staging + ln_region + lowrank_tiles * row_bytes + lead * width_tiles * row_bytes,
            row_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(staged, 1);
        noc_async_atomic_barrier();
        cb_pop_front(c_lr, columns);
        cb_pop_front(c_nout, width_tiles);
    }
    if constexpr (c_inj != 0xFF) {
        const auto injection = TensorAccessor(inj_args, get_arg_val<uint32_t>(4));
        cb_wait_front(c_inj, 1);
        noc_async_write(get_read_ptr(c_inj), injection.get_noc_addr(0), get_tile_size(c_inj));
        noc_async_write_barrier();
        cb_pop_front(c_inj, 1);
    }
}
