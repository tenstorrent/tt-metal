// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// ln_split, reader: the tiles [t0, t1) of a and b (what lies in this core's own L1 is used in place: a if LOCAL, b if not ADD) of the [rows, Wt] tile grid. Order (same in all three kernels): head = end of
// a row shared with the previous core, tail = start of a row shared with the next core, then the full rows.
// With PRE two cores per grid column also read the first weight slice of the MLP op that follows from DRAM, half of it each. This kernel multicasts
// half 0 on NOC 0, the writer half 1 on NOC 1 once semaphore 3 is set: one multicast moves only about 32 bytes per cycle. The reads belong on NOC 0: with all columns loading at once
// a slice takes 1.5 times as long on NOC 1 (tests/perf/weight_read_probe.py).
// Tiles that cross the NOC are read in groups of 4, one group in flight per NOC: more of them congest it and take longer. With HELP (LOCAL = 2)
// the writer reads every second group of b on NOC 1 (it has nothing to write yet) and counts them in semaphore 4.
// CTAs: Wt, ADD, LOCAL, TensorAccessorArgs a, b, PRE, NB, Q, cores per column (unused here), TensorAccessorArgs w1.
// RTAs: a, b addrs, t0, t1 [, w1, buffer addrs, slice, tiles, half to send or 2, NOC x, y of the first / last core of the column]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "../mlp_ring/slice.hpp"
#include "order.hpp"

void kernel_main() {
    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(2);
    const uint32_t t1 = get_arg_val<uint32_t>(3);
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr bool ADD = get_compile_time_arg_val(1) != 0;
    constexpr bool LOCAL = get_compile_time_arg_val(2) != 0, HELP = get_compile_time_arg_val(2) == 2;
    constexpr auto a_args = TensorAccessorArgs<3>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_a = 0, cb_b = 1, cb_one = 2, BLK = 4;
    const uint32_t tb = get_tile_size(cb_a);
    const auto a = TensorAccessor(a_args, a_addr);
    const auto b = TensorAccessor(b_args, b_addr);

    constexpr uint32_t P = b_args.next_compile_time_args_offset();
    constexpr bool PRE = get_compile_time_arg_val(P) != 0;
    constexpr uint32_t NB = get_compile_time_arg_val(P + 1), Q = get_compile_time_arg_val(P + 2);
    constexpr auto w_args = TensorAccessorArgs<P + 4>();
    // The slice travels under a transaction id of its own: the barriers of this core's tiles do not wait for it.
    constexpr uint32_t SLICE = 1, TILES = 2;
    bool loading = false;
    if constexpr (PRE) {
        if (get_arg_val<uint32_t>(8) < 2) {
            noc_async_read_set_trid(SLICE);
            read_half<NB, Q>(TensorAccessor(w_args, get_arg_val<uint32_t>(4)), get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7),
                             get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(8));
            loading = true;
        }
    }
    noc_async_read_set_trid(TILES);
    auto forward = [&]() {
        if (loading && ncrisc_noc_read_with_transaction_id_flushed(noc_index, SLICE)) {
            if (get_arg_val<uint32_t>(8) == 1) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)) = 1;  // the writer sends it on
            } else {
                constexpr uint32_t NCOL = get_compile_time_arg_val(P + 3);
                send_slice(get_arg_val<uint32_t>(5), half_at<NB, Q>(get_arg_val<uint32_t>(7)) * 1088, get_semaphore(5), get_arg_val<uint32_t>(9),
                           get_arg_val<uint32_t>(10), get_arg_val<uint32_t>(11), NCOL - 1);
            }
            loading = false;
        }
    };

    const uint32_t head = (Wt - t0 % Wt) % Wt, tail = t1 % Wt;
    cb_reserve_back(cb_one, 1);
    volatile tt_l1_ptr uint32_t* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), get_write_ptr(cb_one), MEM_ZEROS_SIZE < 2048 ? MEM_ZEROS_SIZE : 2048);
    static_assert(MEM_ZEROS_SIZE >= 512);
    for (uint32_t at = MEM_ZEROS_SIZE; at < 2048; at += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), get_write_ptr(cb_one) + at, 2048 - at < MEM_ZEROS_SIZE ? 2048 - at : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier_with_trid(TILES);
    for (uint32_t f = 0; f < 4; ++f) {
        for (uint32_t i = 0; i < 8; ++i) {
            one[f * 128 + i] = 0x3F803F80;
        }
    }
    cb_push_back(cb_one, 1);
    if constexpr (ADD) {
        cb_reserve_back(cb_b, t1 - t0);
        const uint32_t pb = get_write_ptr(cb_b);
        volatile tt_l1_ptr uint32_t* other = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
        for (uint32_t i = 0; i < t1 - t0; i += BLK) {
            const uint32_t t = tile_at(i, t0, t1, head, tail);
            if (HELP && (i / BLK) % 2) {
                noc_semaphore_wait_min(other, i / BLK / 2 + 1);
            } else {
                for (uint32_t d = 0; d < BLK; ++d) {
                    noc_async_read(b.get_noc_addr(t + d), pb + (i + d) * tb, tb);
                }
                if constexpr (!LOCAL) {
                    cb_reserve_back(cb_a, BLK);
                    for (uint32_t d = 0; d < BLK; ++d) {
                        noc_async_read(a.get_noc_addr(t + d), get_write_ptr(cb_a) + d * tb, tb);
                    }
                }
                noc_async_read_barrier_with_trid(TILES);
            }
            forward();
            if constexpr (!LOCAL) {
                cb_push_back(cb_a, BLK);
            }
            cb_push_back(cb_b, BLK);
        }
    }
    // The neighbours' partial sums: their writers put them into our mailbox buffers. The compute kernel needs them long before the slice is here.
    bool left = head != 0, right = tail != 0;
    auto pass_on = [](bool& open, uint32_t sem, uint32_t mailbox) {
        if (open && *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem)) >= 1) {
            cb_reserve_back(mailbox, 2);
            cb_push_back(mailbox, 2);
            open = false;
        }
    };
    while (loading || left || right) {
        invalidate_l1_cache();
        forward();
        pass_on(left, 0, 29);
        pass_on(right, 1, 30);
    }
    noc_async_read_barrier();
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
}
