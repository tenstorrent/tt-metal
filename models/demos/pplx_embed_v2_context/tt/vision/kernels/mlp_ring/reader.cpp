// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// mlp_ring, reader (NOC 0): x rows along the grid row, residual tiles of the final piece, arrival tokens of the ring.
// Every 2-row unit of x is read by one core of the row, which appends the "ones" tile (columns 0-2 all 1: they pick
// the bias rows of the weight) to each tile row and multicasts the unit. The cores take turns, and each reads its unit as soon
// as the slot of the unit in the circular buffer (NX units) is free, so the reads of several units overlap: issuing and
// waiting for one takes about as long as the matmul of one. With LOCAL the units lie ready in the L1 of the cores that send them (units.hpp).
// At the end it sends the tiles of the final piece that have the shorter way on NOC 0; the writer sends the others.
// Semaphores: 0 x ready, 1 x valid, 4 arrived.
// CTAs: Kt1, Kt, G, SL, runs per piece, NX, LOCAL, TensorAccessorArgs x, ones (bf16), ones (bfp8), residual map
// RTAs: x, residual, ones16, ones8 addrs, row0, nrows, grid column, column that sends unit 0,
//       NOC y of the row, NOC x of its G cores,
//       hidden stride, ones column in hidden (or 0xffff), y addr, grid row, the runs of the final piece

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "../ln_split/residual.hpp"
#include "../ln_split/units.hpp"

void kernel_main() {
    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t r_addr = get_arg_val<uint32_t>(a++);
    const uint32_t o16_addr = get_arg_val<uint32_t>(a++);
    const uint32_t o8_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t nr = get_arg_val<uint32_t>(a++);
    const uint32_t col = get_arg_val<uint32_t>(a++);
    const uint32_t first = get_arg_val<uint32_t>(a++);
    const uint32_t y = get_arg_val<uint32_t>(a++);
    const uint32_t xs = a;
    a += get_compile_time_arg_val(2);
    const uint32_t hs = get_arg_val<uint32_t>(a++);
    const uint32_t ones_col = get_arg_val<uint32_t>(a++);
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t grid_row = get_arg_val<uint32_t>(a++);
    const uint32_t runs = a;

    constexpr uint32_t Kt1 = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t G = get_compile_time_arg_val(2);
    constexpr uint32_t SL = get_compile_time_arg_val(3);
    constexpr uint32_t NR = get_compile_time_arg_val(4);
    constexpr uint32_t NX = get_compile_time_arg_val(5);
    constexpr bool LOCAL = get_compile_time_arg_val(6) != 0;
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto o16_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto o8_args = TensorAccessorArgs<o16_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_x = 0, cb_tok = 3, cb_res = 4, cb_done = 5, cb_h = 24, cb_part = 25;
    constexpr uint32_t UNIT = 2 * Kt1;

    const uint32_t xb = get_tile_size(cb_x), hb = get_tile_size(cb_h), rb = get_tile_size(cb_res);
    const auto xa = TensorAccessor(x_args, x_addr);
    using Res = Residual<o8_args.next_compile_time_args_offset()>;
    const auto o16 = TensorAccessor(o16_args, o16_addr);
    const auto o8 = TensorAccessor(o8_args, o8_addr);

    const uint32_t units = (nr + 1) / 2;
    uint32_t held = units;  // the unit in this core's L1
    // The ones tiles lie in one core: with a read per tile and core, all before the first unit, the cores waited 5k cycles for that one.
    // So a core reads each kind once, copies it, and the first unit does not wait for the tiles of the others.
    auto read_ones = [&]() { noc_async_read(o16.get_noc_addr(0), x_addr + Kt * xb, xb); };
    const uint32_t h0 = get_write_ptr(cb_h) + (ones_col == 0xffff ? 0 : ones_col) * hb;
    auto read_hidden_ones = [&]() {
        if (ones_col != 0xffff) {
            noc_async_read(o8.get_noc_addr(0), h0, hb);
        }
    };
    auto copy_hidden_ones = [&]() {
        if (ones_col != 0xffff) {
            for (uint32_t r = 1; r < nr; ++r) {
                noc_async_read(get_noc_addr(h0), h0 + r * hs * hb, hb);
            }
        }
    };
    if constexpr (LOCAL) {
        for (uint32_t u = 0; u < units; ++u) {
            if (unit_column(u, units, G) == col) {
                held = u;
            }
        }
        if (held == 0) {
            read_ones();
        }
    } else {
        read_hidden_ones();
        noc_async_read_barrier();
        copy_hidden_ones();
        noc_async_read_barrier();
    }

    const uint32_t ready_addr = get_semaphore(0), valid_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    const uint32_t x0 = get_arg_val<uint32_t>(xs), x1 = get_arg_val<uint32_t>(xs + G - 1);
    const uint32_t base = get_write_ptr(cb_x);
    // the next unit this core sends; with only two slots there is no room to read ahead and one core sends all units
    constexpr bool TURNS = NX > 2 && !LOCAL;
    uint32_t mine = TURNS ? (col + G - first) % G : (col == first ? 0 : units);
    bool issued = false;
    for (uint32_t u = 0; LOCAL && u < units; ++u) {
        cb_reserve_back(cb_x, UNIT);
        if (held == u) {
            noc_async_read_barrier();
            noc_async_read(get_noc_addr(x_addr + Kt * xb), x_addr + (Kt1 + Kt) * xb, xb);
            noc_async_read_barrier();
            noc_semaphore_wait(ready, G - 1);
            noc_semaphore_set(ready, 0);
            noc_async_write_multicast_loopback_src(
                x_addr, get_noc_multicast_addr(x0, y, x1, y, base + (u % NX) * UNIT * xb), ((nr - 2 * u) < 2 ? 1 : 2) * Kt1 * xb, G);
            *valid = 1;
            noc_semaphore_set_multicast(valid_addr, get_noc_multicast_addr(x0, y, x1, y, valid_addr), G - 1);
            noc_async_write_barrier();  // the own copy
        } else {
            noc_semaphore_set(valid, 0);
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(xs + unit_column(u, units, G)), y, ready_addr), 1);
            if (u == 0 && held < units) {
                read_ones();
            }
            noc_semaphore_wait(valid, 1);
        }
        cb_push_back(cb_x, UNIT);
        if (u == 0) {
            read_hidden_ones();
            noc_async_read_barrier();
            copy_hidden_ones();
            noc_async_read_barrier();
        }
    }
    for (uint32_t u = 0; !LOCAL && u < units; ++u) {
        // u units are pushed: the slot of unit `mine` is free if mine - u + 1 units fit
        if (!issued && mine < units && mine - u < NX && cb_pages_reservable_at_back(cb_x, (mine - u + 1) * UNIT)) {
            const uint32_t p = base + (mine % NX) * UNIT * xb, h = (nr - 2 * mine) < 2 ? 1 : 2;
            for (uint32_t i = 0; i < h; ++i) {
                for (uint32_t k = 0; k < Kt; ++k) {
                    noc_async_read(xa.get_noc_addr((row0 + 2 * mine + i) * Kt + k), p + (i * Kt1 + k) * xb, xb);
                }
                noc_async_read(o16.get_noc_addr(0), p + (i * Kt1 + Kt) * xb, xb);
            }
            issued = true;
        }
        cb_reserve_back(cb_x, UNIT);
        if (mine == u) {
            if (!issued) {  // the slot was not free at the last look
                --u;
                continue;
            }
            const uint32_t p = base + (u % NX) * UNIT * xb, h = (nr - 2 * u) < 2 ? 1 : 2;
            noc_async_read_barrier();
            noc_semaphore_wait(ready, G - 1);
            noc_semaphore_set(ready, 0);
            noc_async_write_multicast(p, get_noc_multicast_addr(x0, y, x1, y, p), h * Kt1 * xb, G - 1);
            *valid = 1;
            noc_semaphore_set_multicast(valid_addr, get_noc_multicast_addr(x0, y, x1, y, valid_addr), G - 1);
            noc_async_writes_flushed();
            mine += TURNS ? G : 1;
            issued = false;
        } else {
            noc_semaphore_set(valid, 0);
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(xs + (TURNS ? (first + u) % G : first)), y, ready_addr), 1);
            noc_semaphore_wait(valid, 1);
        }
        cb_push_back(cb_x, UNIT);
    }

    cb_reserve_back(cb_res, SL);
    uint32_t p = get_write_ptr(cb_res);
    for (uint32_t q = 0; q < NR; ++q) {
        const uint32_t col = 2 * get_arg_val<uint32_t>(runs + 3 * q), r0 = get_arg_val<uint32_t>(runs + 3 * q + 1);
        const uint32_t cnt = 2 * get_arg_val<uint32_t>(runs + 3 * q + 2);
        for (uint32_t t = 0; t < cnt; ++t) {
            noc_async_read(Res::addr((row0 + r0 + t / 2) * Kt + col + t % 2, r_addr, rb), p, rb);
            p += rb;
        }
    }
    uint64_t home[SL];
    uint16_t from[SL];
    const uint32_t tiles = Res::template final_tiles<true>(runs, NR, row0, Kt, col, grid_row, y_addr, rb, home, from);
    noc_async_read_barrier();
    cb_push_back(cb_res, SL);

    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    for (uint32_t s = 1; s <= 2 * (G - 1); ++s) {  // two parts per piece
        noc_semaphore_wait_min(arrived, s);
        cb_reserve_back(cb_tok, 1);
        cb_push_back(cb_tok, 1);
    }
    cb_wait_front(cb_done, 1);
    // the last step of the ring uses slot G - 1 of the two in turn; the write pointer never moves on this RISC
    const uint32_t src = get_write_ptr(cb_part) + (G - 1) % 2 * SL * rb;
    for (uint32_t t = 0; t < tiles; ++t) {
        noc_async_write(src + from[t] * rb, home[t], rb);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
