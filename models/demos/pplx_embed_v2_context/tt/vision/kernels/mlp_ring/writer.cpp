// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// mlp_ring, writer (NOC 1): the two weight slices down the grid column, the ring reduction, the output tiles.
// Ring: at step s this core holds output piece (col + s) mod G of its rows; after adding its own share it sends the piece
// to the core left of it, in two parts (CUT tiles, the rest). The partial sums live in the circular buffer PART (NS slots of SL tiles, same address on every
// core): step s uses slot s % NS, and the packer adds this core's share in place. A slot is sent only after the
// receiver has freed it (semaphore 5 counts its freed slots). Semaphores: 2 w1 landed, 3 w2 landed, 4 arrived, 5 freed.
// CTAs: Kt1, Kt, G, SL, NS, NB (DRAM banks), grid rows, runs per piece, Q1, PRE, Q2 (see slice.hpp), TensorAccessorArgs w1, w2, residual map
// RTAs: w1, w2, y addrs, row0, nrows, grid row, NOC x of the column, NOC y of its first / last core, grid column,
//       columns of w1, rows of w2, next x y, prev x y, CUT, then the tiles of the piece at each of the G steps, then the runs of the final piece

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "../ln_split/residual.hpp"
#include "slice.hpp"

void kernel_main() {
    uint32_t a = 0;
    const uint32_t w1_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w2_addr = get_arg_val<uint32_t>(a++);
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t nr = get_arg_val<uint32_t>(a++);
    const uint32_t row = get_arg_val<uint32_t>(a++);
    const uint32_t cx = get_arg_val<uint32_t>(a++);
    const uint32_t yfirst = get_arg_val<uint32_t>(a++);
    const uint32_t ylast = get_arg_val<uint32_t>(a++);
    const uint32_t col = get_arg_val<uint32_t>(a++);
    const uint32_t cw1 = get_arg_val<uint32_t>(a++);
    const uint32_t cw2 = get_arg_val<uint32_t>(a++);
    const uint32_t nx = get_arg_val<uint32_t>(a++);
    const uint32_t ny = get_arg_val<uint32_t>(a++);
    const uint32_t px = get_arg_val<uint32_t>(a++);
    const uint32_t py = get_arg_val<uint32_t>(a++);
    const uint32_t cut = get_arg_val<uint32_t>(a++);
    const uint32_t pieces = a;

    constexpr uint32_t Kt1 = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t G = get_compile_time_arg_val(2);
    constexpr uint32_t SL = get_compile_time_arg_val(3);
    constexpr uint32_t NS = get_compile_time_arg_val(4);
    constexpr uint32_t NB = get_compile_time_arg_val(5);
    constexpr uint32_t NCOL = get_compile_time_arg_val(6);  // cores per grid column
    constexpr uint32_t NR = get_compile_time_arg_val(7);
    constexpr uint32_t Q1 = get_compile_time_arg_val(8), Q2 = get_compile_time_arg_val(10);
    constexpr bool PRE = get_compile_time_arg_val(9) != 0;  // w1 is already in its buffer
    constexpr auto w1_args = TensorAccessorArgs<11>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    using Res = Residual<w2_args.next_compile_time_args_offset()>;
    constexpr uint32_t cb_w1 = 1, cb_w2 = 2, cb_part = 25;

    const auto w1 = TensorAccessor(w1_args, w1_addr);
    const auto w2 = TensorAccessor(w2_args, w2_addr);
    const uint32_t wb = get_tile_size(cb_w1), pb = get_tile_size(cb_part);

    // One core of the grid column reads the slice and multicasts it to the others. No
    // ready handshake: the weight buffers are not used by anything else since this program started on any core.
    if constexpr (PRE) {
        cb_reserve_back(cb_w1, Kt1 * cw1);
        cb_push_back(cb_w1, Kt1 * cw1);
    }
    for (uint32_t m = PRE ? 1 : 0; m < 2; ++m) {
        const uint32_t cb = m ? cb_w2 : cb_w1;
        const uint32_t n = m ? cw2 * Kt : Kt1 * cw1;
        const bool send = row == (col + m) % NCOL;
        cb_reserve_back(cb, n);
        const uint32_t p = get_write_ptr(cb);
        if (send) {
            if (m) {
                read_slice<NB, Q2>(w2, col, n, p);
            } else {
                read_slice<NB, Q1>(w1, col, n, p);
            }
            noc_async_read_barrier();
            send_slice(p, n * wb, get_semaphore(2 + m), cx, yfirst, ylast, NCOL - 1);
        }
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2 + m)), 1);
        cb_push_back(cb, n);
    }

    // where the tiles of the final piece go: known before the ring starts, for a short end
    uint64_t home[SL];
    uint16_t from[SL];
    const uint32_t tiles = Res::template final_tiles<false>(pieces + G, NR, row0, Kt, col, row, y_addr, pb, home, from);

    const uint32_t part0 = get_read_ptr(cb_part);
    const uint32_t arrived_addr = get_semaphore(4), freed_addr = get_semaphore(5);
    volatile tt_l1_ptr uint32_t* freed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(freed_addr);
    for (uint32_t s = 0; s < G; ++s) {
        const uint32_t bytes = get_arg_val<uint32_t>(pieces + s) * pb;
        cb_wait_front(cb_part, s + 1 < G ? cut : SL);
        const uint32_t src = part0 + (s % NS) * SL * pb;
        if (s + 1 < G) {
            if (s + 2 > NS) {
                noc_semaphore_wait_min(freed, s + 2 - NS);
            }
            const uint32_t dst = part0 + ((s + 1) % NS) * SL * pb, b0 = bytes < cut * pb ? bytes : cut * pb;
            noc_async_write(src, get_noc_addr(nx, ny, dst), b0);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(nx, ny, arrived_addr), 1);
            cb_wait_front(cb_part, SL);
            if (bytes > b0) {
                noc_async_write(src + b0, get_noc_addr(nx, ny, dst + b0), bytes - b0);
                noc_async_write_barrier();
            }
            noc_semaphore_inc(get_noc_addr(nx, ny, arrived_addr), 1);
            cb_pop_front(cb_part, SL);
            noc_semaphore_inc(get_noc_addr(px, py, freed_addr), 1);
        } else {
            for (uint32_t t = 0; t < tiles; ++t) {
                noc_async_write(src + from[t] * pb, home[t], pb);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_part, SL);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
