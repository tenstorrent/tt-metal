// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// mlp_ring, writer (NOC 1): the x rows down the grid column (row r from owner r % XS; the buffer is free from the start), the down-projection rows of this grid row, the ring of partial sums, the output tiles.
// x goes on NOC 1 since its multicasts and those of the gate/up weight held each other up on one NOC.
// S2 cores of the grid row, once x and the first gate/up panel are here (the weight is not needed before the last one), read a share of the weight slice each and multicast it along the row; its buffer is free from
// the start. Ring: at step s this core holds output piece (cy + s) mod GY of its rows in slot s % 2 of the partial sums;
// after the compute has added its share (token in cb_done) the piece goes to the core one grid row up. The slots use the
// memory of x: slot 1 is granted when the compute is done with x (the first token), slot 0 when step 0 has been sent.
// Semaphores: 9 .. 10 valid weight shares, 11 arrived, 12 freed slots of the next core, 13 value to send
// CTAs: N2, GX, GY, SL, S2, runs per piece, DBG, window of the weight reads, XS, Kt, window of the x reads, TensorAccessorArgs w2, y, x
// RTAs: w2, y addrs, row0, first hidden row, hidden rows, weight share (S2 or more: none), NOC y of the row, NOC x of its first /
//       last core, x addr, nrows, x owner index, NOC x of the column, NOC y of its first / last core, next x y, previous x y, tiles of the piece at each step, runs of the final piece

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "window.h"

void kernel_main() {
    uint32_t a = 0;
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t h0 = get_arg_val<uint32_t>(a++);
    const uint32_t hw = get_arg_val<uint32_t>(a++);
    const uint32_t share = get_arg_val<uint32_t>(a++);
    const uint32_t ry = get_arg_val<uint32_t>(a++);
    const uint32_t rx0 = get_arg_val<uint32_t>(a++);
    const uint32_t rx1 = get_arg_val<uint32_t>(a++);
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t nr = get_arg_val<uint32_t>(a++);
    const uint32_t xme = get_arg_val<uint32_t>(a++);
    const uint32_t cx = get_arg_val<uint32_t>(a++);
    const uint32_t cy0 = get_arg_val<uint32_t>(a++);
    const uint32_t cy1 = get_arg_val<uint32_t>(a++);
    const uint32_t nx = get_arg_val<uint32_t>(a++);
    const uint32_t ny = get_arg_val<uint32_t>(a++);
    const uint32_t px = get_arg_val<uint32_t>(a++);
    const uint32_t py = get_arg_val<uint32_t>(a++);
    const uint32_t pieces = a;
#ifdef MLP_RING_LOG
    volatile tt_l1_ptr uint32_t* lg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4)) + 8;
    const uint32_t t0 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#define LOG(i) lg[i] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - t0
#else
#define LOG(i)
#endif

    constexpr uint32_t N2 = get_compile_time_arg_val(0);
    constexpr uint32_t GX = get_compile_time_arg_val(1);
    constexpr uint32_t GY = get_compile_time_arg_val(2);
    constexpr uint32_t SL = get_compile_time_arg_val(3);
    constexpr uint32_t S2 = get_compile_time_arg_val(4);
    constexpr uint32_t NR = get_compile_time_arg_val(5);
    constexpr uint32_t DBG = get_compile_time_arg_val(6);
    constexpr auto w_args = TensorAccessorArgs<11>();
    constexpr auto y_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t XS = get_compile_time_arg_val(8), Kt = get_compile_time_arg_val(9), WX = get_compile_time_arg_val(10);
    constexpr auto x_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_x = 0, cb_w = 2, cb_done = 4, cb_part = 25;

    const auto wa = TensorAccessor(w_args, w_addr);
    const auto ya = TensorAccessor(y_args, y_addr);
    const uint32_t wb = get_tile_size(cb_w), pb = get_tile_size(cb_part);
    auto sem = [](uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)); };

    if (xme < XS && xme < nr) {
        const auto xa = TensorAccessor(x_args, x_addr);
        const uint32_t xb = get_tile_size(cb_x), xbase = get_write_ptr(cb_x), ca = get_semaphore(5 + xme);
        auto read_x = [&](uint32_t r) {
            if constexpr (!(DBG & 4)) {
                for (uint32_t k = 0; k < Kt; ++k) {
                    read_window<WX>();
                    noc_async_read(xa.get_noc_addr((row0 + r) * Kt + k), xbase + (r * Kt + k) * xb, xb);
                }
            }
        };
        read_x(xme);
        for (uint32_t r = xme; r < nr; r += XS) {
            noc_async_read_barrier();
            const uint32_t src = xbase + r * Kt * xb;
            if constexpr (!(DBG & 128)) {
                noc_async_write_multicast(src, get_noc_multicast_addr(cx, cy1, cx, cy0, src), Kt * xb, GY - 1);
            }
            *sem(5 + xme) = r / XS + 1;
            noc_semaphore_set_multicast(ca, get_noc_multicast_addr(cx, cy1, cx, cy0, ca), GY - 1);
            noc_async_writes_flushed();
            if (r + XS < nr) {
                read_x(r + XS);
            }
        }
    }

    const uint32_t wbase = get_write_ptr(cb_w);
    if (share < S2) {
        const uint32_t k0 = hw * share / S2, k1 = hw * (share + 1) / S2;
        const uint32_t src = wbase + k0 * N2 * wb;
        for (uint32_t o = 0; o < XS && o < nr; ++o) {
            noc_semaphore_wait_min(sem(5 + o), (nr - o + XS - 1) / XS);
        }
        noc_semaphore_wait_min(sem(1), 1);
        if constexpr (!(DBG & 2)) {
            for (uint32_t k = k0; k < k1; ++k) {
                for (uint32_t c = 0; c < N2; ++c) {
                    read_window<get_compile_time_arg_val(7)>();
                    noc_async_read(wa.get_noc_addr((h0 + k) * N2 + c), wbase + (k * N2 + c) * wb, wb);
                }
            }
            noc_async_read_barrier();
        }
        LOG(0);
        if constexpr (!(DBG & 256)) {  // a rectangle on NOC 1 is named from its far corner
            noc_async_write_multicast(src, get_noc_multicast_addr(rx1, ry, rx0, ry, src), (k1 - k0) * N2 * wb, GX - 1);
        }
        const uint32_t va = get_semaphore(9 + share);
        *sem(9 + share) = 1;
        noc_semaphore_set_multicast(va, get_noc_multicast_addr(rx1, ry, rx0, ry, va), GX - 1);
        noc_async_writes_flushed();
    }
    for (uint32_t i = 0; i < S2; ++i) {
        noc_semaphore_wait_min(sem(9 + i), 1);
    }
    cb_push_back(cb_w, hw * N2);
    LOG(1);

    const uint32_t part0 = get_read_ptr(cb_part);
    const uint32_t arrived_addr = get_semaphore(11), freed_addr = get_semaphore(12), word = get_semaphore(13);
    volatile tt_l1_ptr uint32_t* freed = sem(12);
    cb_wait_front(cb_done, 1);  // x is free
    cb_pop_front(cb_done, 1);
    LOG(2);
    noc_semaphore_inc(get_noc_addr(px, py, freed_addr), 1);
    for (uint32_t s = 0; s < GY; ++s) {
        cb_wait_front(cb_done, 1);
        cb_pop_front(cb_done, 1);
        LOG(s ? 4 : 3);
        const uint32_t src = part0 + (s % 2) * SL * pb;
        if (s + 1 < GY) {
            noc_semaphore_wait_min(freed, s + 1);
            noc_async_write(src, get_noc_addr(nx, ny, part0 + ((s + 1) % 2) * SL * pb),
                            get_arg_val<uint32_t>(pieces + s) * pb);
            *sem(13) = s + 1;
            noc_semaphore_set_remote(word, get_noc_addr(nx, ny, arrived_addr));  // stays behind the data
            noc_async_writes_flushed();
            noc_semaphore_inc(get_noc_addr(px, py, freed_addr), 1);
        } else if constexpr (!(DBG & 8)) {
            uint32_t p = src;
            for (uint32_t q = 0; q < NR; ++q) {
                const uint32_t b = pieces + GY + 3 * q;
                const uint32_t col = 2 * get_arg_val<uint32_t>(b), r0 = get_arg_val<uint32_t>(b + 1);
                const uint32_t cnt = 2 * get_arg_val<uint32_t>(b + 2);
                for (uint32_t t = 0; t < cnt; ++t) {
                    noc_async_write(p, ya.get_noc_addr((row0 + r0 + t / 2) * N2 + col + t % 2), pb);
                    p += pb;
                }
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
#ifdef MLP_RING_LOG
    LOG(5);
    const auto la = TensorAccessor(y_args, get_common_arg_val<uint32_t>(0), 64);
    noc_async_write(get_write_ptr(4), la.get_noc_addr(get_absolute_logical_y() * GX + get_absolute_logical_x()), 64);
    noc_async_write_barrier();
#endif
}
