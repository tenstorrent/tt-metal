// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// ln_split, writer: n to its pages and the partial sums of shared rows to the neighbour cores.
// With PRE the first weight slice of the MLP op that follows goes into an L1 buffer: two cores per grid column read it from DRAM, half of it each;
// the reader kernel of one multicasts half 0 to the column, and this kernel of the other one half 1, between its other duties.
// With HELP it first reads every second group of 4 tiles of b for the reader, on NOC 1.
// CTAs: Wt, unused, TensorAccessorArgs n, PRE, NB, Q, cores per column, TensorAccessorArgs w1,
// HELP, TensorAccessorArgs b, TARGET (0: n goes to its pages, 1: Units, 2: GroupRows of units.hpp), its map. RTAs: unused, n addr, t0, t1, previous core x y, next core x y, b addr [, buffer addr,
//       slice, tiles, half to send or 2, NOC x, y of the first / last core of the column]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "../mlp_ring/slice.hpp"
#include "order.hpp"
#include "units.hpp"

void kernel_main() {
    const uint32_t n_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(2);
    const uint32_t t1 = get_arg_val<uint32_t>(3);
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr auto n_args = TensorAccessorArgs<2>();
    constexpr uint32_t cb_n = 17, cb_send = 27, BLK = 4;
    const uint32_t tb = 2048, nb = get_tile_size(cb_n), pb = get_tile_size(cb_send);
    const auto n = TensorAccessor(n_args, n_addr);

    const uint32_t head = (Wt - t0 % Wt) % Wt, tail = t1 % Wt;
    constexpr uint32_t P = n_args.next_compile_time_args_offset();
    constexpr bool PRE = get_compile_time_arg_val(P) != 0;
    constexpr auto w_args = TensorAccessorArgs<P + 4>();
    constexpr uint32_t H = w_args.next_compile_time_args_offset();
    constexpr auto b_args = TensorAccessorArgs<H + 1>();
    constexpr uint32_t T = b_args.next_compile_time_args_offset(), TARGET = get_compile_time_arg_val(T);
    if constexpr (get_compile_time_arg_val(H) != 0) {
        const auto b = TensorAccessor(b_args, get_arg_val<uint32_t>(8));
        const uint32_t pb = get_write_ptr(1);  // the reader fills and pushes this buffer; nothing was pushed yet
        volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
        for (uint32_t i = BLK; i < t1 - t0; i += 2 * BLK) {
            const uint32_t t = tile_at(i, t0, t1, head, tail);
            for (uint32_t d = 0; d < BLK; ++d) {
                noc_async_read(b.get_noc_addr(t + d), pb + (i + d) * tb, tb);
            }
            noc_async_read_barrier();
            *done = i / BLK / 2 + 1;
        }
    }
    volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    uint32_t dst = 0, n1 = 0, x = 0, others = 0;
    bool pending = false;
    if constexpr (PRE) {
        constexpr uint32_t NB = get_compile_time_arg_val(P + 1), Q = get_compile_time_arg_val(P + 2), NCOL = get_compile_time_arg_val(P + 3);
        const uint32_t tiles = get_arg_val<uint32_t>(11), at = half_at<NB, Q>(tiles);
        dst = get_arg_val<uint32_t>(9) + at * 1088, n1 = tiles - at, x = get_arg_val<uint32_t>(13);
        pending = get_arg_val<uint32_t>(12) == 1;
        others = NCOL - 1;
    }
    auto forward = [&]() {  // the slice, once it is here
        if (pending && *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)) == 1) {
            send_slice(dst, n1 * 1088, get_semaphore(2), x, get_arg_val<uint32_t>(14), get_arg_val<uint32_t>(15), others);
            pending = false;
        }
        invalidate_l1_cache();
    };
    auto write = [&](uint32_t cb, uint32_t s, uint32_t e) {
        for (uint32_t t = s; t < e; t += BLK) {
            while (!cb_pages_available_at_front(cb, BLK)) {
                forward();
            }
            const uint32_t p = get_read_ptr(cb);
            if constexpr (TARGET == 1) {
                noc_async_write(p, Units<T + 1>::addr(t, n_addr, nb), BLK * nb);  // the block is in one row
            } else if constexpr (TARGET == 2) {
                noc_async_write(p, GroupRows<T + 1>::addr(t, n_addr, nb), BLK * nb);
            } else {
                for (uint32_t d = 0; d < BLK; ++d) {
                    noc_async_write(p + d * nb, n.get_noc_addr(t + d), nb);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb, BLK);
        }
    };
    uint32_t to_send = (head ? 1 : 0) + (tail ? 1 : 0), sent = 0;
    auto send = [&](uint32_t mailbox, uint32_t sem, uint32_t x, uint32_t yy) {
        cb_wait_front(cb_send, 2);
        noc_async_write(get_read_ptr(cb_send), get_noc_addr(x, yy, get_write_ptr(mailbox)), 2 * pb);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, yy, get_semaphore(sem)), 1);
        cb_pop_front(cb_send, 2);
    };
    // the partial sums first: the neighbours wait for them 
    auto send_next = [&]() {
        if (sent == 0 && head) {
            send(30, 1, get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5));
        } else {
            send(29, 0, get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7));
        }
        ++sent;
    };
    while (sent < to_send) {
        while (!cb_pages_available_at_front(cb_send, 2)) {
            forward();
        }
        send_next();
    }
    for (uint32_t t = t0 + head; t < t1 - tail; t += Wt) {
        forward();
        write(cb_n, t, t + Wt);
    }
    write(cb_n, t0, t0 + head);
    write(cb_n, t1 - tail, t1);
    if constexpr (PRE) {
        while (pending) {
            forward();
        }
        noc_semaphore_wait_min(landed, 1);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), 1);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
