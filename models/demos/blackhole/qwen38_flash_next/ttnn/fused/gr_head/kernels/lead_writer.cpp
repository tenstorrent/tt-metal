// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// A lead's writer in the GR head, four phases in order:
//   1. row 0 of branch c's stats tile into the exchange core's staging CB at piece c (row_pieces.h), then `staged`;
//   2. the u row (width tiles) multicast into the down helpers' in0 CB at tile offset c x width (mcast_phase.h);
//   3. the core's low-rank tiles multicast into the gate helpers' low-rank CB at tile offset c x columns, and, on the
//      lead holding the injection columns, the injection tile to its tensor as the phase's extra stream;
//   4. normalized: tile j into gate helper j's normalized CB at tile offset c, then that helper's semaphore.
// Compile-time args: 0 stats cb, 1 staging cb, 2 staged sem, 3 u cb, 4 down in0 cb, 5 width tiles, 6 u sem, 7 low-rank
//   cb, 8 gate low-rank cb, 9 columns, 10 injection cb (0xFF none), 11 gate low-rank sem, 12 normalized cb, 13 gate
//   normalized cb, 14 normalized sem, 15 piece bytes, 16.. two TensorAccessorArgs (injection, injection).
// Runtime args: 0-1 exchange core NoC (x, y), 2 lead index c, 3-15 the u phase, 16-28 the low-rank phase (each
//   mcast_phase.h's layout), 29.. the gate helpers' NoC (x, y), one pair per normalized tile.

#include "../../gr_read/kernels/mcast_phase.h"
#include "row_pieces.h"

constexpr uint32_t c_sout = get_compile_time_arg_val(0);
constexpr uint32_t c_staging = get_compile_time_arg_val(1);
constexpr uint32_t staged_sem = get_compile_time_arg_val(2);
constexpr uint32_t c_u = get_compile_time_arg_val(3);
constexpr uint32_t c_down_in0 = get_compile_time_arg_val(4);
constexpr uint32_t width_tiles = get_compile_time_arg_val(5);
constexpr uint32_t u_sem = get_compile_time_arg_val(6);
constexpr uint32_t c_lr = get_compile_time_arg_val(7);
constexpr uint32_t c_gate_lr = get_compile_time_arg_val(8);
constexpr uint32_t columns = get_compile_time_arg_val(9);
constexpr uint32_t c_inj = get_compile_time_arg_val(10);
constexpr uint32_t gate_lr_sem = get_compile_time_arg_val(11);
constexpr uint32_t c_nout = get_compile_time_arg_val(12);
constexpr uint32_t c_gate_norm = get_compile_time_arg_val(13);
constexpr uint32_t norm_sem = get_compile_time_arg_val(14);
constexpr uint32_t piece_bytes = get_compile_time_arg_val(15);
constexpr uint32_t accessor_base = 16;
constexpr uint32_t gates_first_arg = 29;

void kernel_main() {
    constexpr auto inj_args = TensorAccessorArgs<accessor_base>();
    constexpr auto inj_args2 = TensorAccessorArgs<inj_args.next_compile_time_args_offset()>();
    const uint32_t xx = get_arg_val<uint32_t>(0);
    const uint32_t xy = get_arg_val<uint32_t>(1);
    const uint32_t lead = get_arg_val<uint32_t>(2);
    {
        cb_wait_front(c_sout, 1);
        ship_row_pieces<32, 512>(
            get_read_ptr(c_sout), get_tile_size(c_sout), 1, xx, xy, get_write_ptr(c_staging) + lead * piece_bytes, 0);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(xx, xy, get_semaphore(staged_sem)), 1);
        noc_async_atomic_barrier();
        cb_pop_front(c_sout, 1);
    }
    {
        mcast_phase<c_u, c_down_in0, width_tiles, 0, 0xFF, u_sem>(inj_args, inj_args2, 3);
    }
    {
        mcast_phase<c_lr, c_gate_lr, columns, 0, c_inj, gate_lr_sem>(inj_args, inj_args2, 16);
    }
    {
        const uint32_t tile_bytes = get_tile_size(c_nout);
        const uint32_t dst = get_write_ptr(c_gate_norm) + lead * tile_bytes;
        cb_wait_front(c_nout, width_tiles);
        const uint32_t src = get_read_ptr(c_nout);
        for (uint32_t j = 0; j < width_tiles; ++j) {
            const uint32_t x = get_arg_val<uint32_t>(gates_first_arg + 2 * j);
            const uint32_t y = get_arg_val<uint32_t>(gates_first_arg + 2 * j + 1);
            noc_async_write(src + j * tile_bytes, get_noc_addr(x, y, dst), tile_bytes);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j < width_tiles; ++j) {
            const uint32_t x = get_arg_val<uint32_t>(gates_first_arg + 2 * j);
            const uint32_t y = get_arg_val<uint32_t>(gates_first_arg + 2 * j + 1);
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(norm_sem)), 1);
        }
        noc_async_atomic_barrier();
        cb_pop_front(c_nout, width_tiles);
    }
}
