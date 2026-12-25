// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the split add + RMSNorm (compute_halves.cpp): the operand b (and a when it is not core-local) of the flattened tile
// range [t0, t1) in the order head (end of a row shared with the previous core), tail (start of a row shared with the next
// core), full rows. This kernel brings the even blocks of 4 tiles of b, writer_halves.cpp the odd ones over the other NoC;
// `depth` blocks are in flight, one transaction id each. Also the reduce scaler (1/W) and the arrival of the neighbours'
// partial sums (semaphores 0 / 1, written by their writer_halves.cpp).
// Compile-time args: Wt, depth, scaler (two bf16), a_local, accessors of a and b. Runtime args: a, b, t0, t1.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t D = get_compile_time_arg_val(1);
    constexpr uint32_t scaler2 = get_compile_time_arg_val(2);
    constexpr bool a_local = get_compile_time_arg_val(3) != 0;
    constexpr auto a_args = TensorAccessorArgs<4>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr uint32_t a_cb = 0, b_cb = 1, scaler_cb = 2, BLK = 4;
    const uint32_t a_addr = get_arg_val<uint32_t>(0), b_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(2), t1 = get_arg_val<uint32_t>(3);
    const uint32_t ab = get_tile_size(a_cb), bb = get_tile_size(b_cb);
    const auto a = TensorAccessor(a_args, a_addr);
    const auto b = TensorAccessor(b_args, b_addr);

    const uint32_t r_last = (t1 - 1) / Wt, c_head = t0 % Wt, c_tail = t1 - r_last * Wt;
    const uint32_t len_head = c_head ? Wt - c_head : 0, len_tail = c_tail != Wt ? c_tail : 0;
    const uint32_t step = a_local ? 2 : 1;  // a comes with every block, b with every second one
    const uint32_t blocks = ((t1 - t0) / BLK + step - 1) / step;
    const uint32_t abase = get_write_ptr(a_cb), bbase = get_write_ptr(b_cb);
    uint32_t issued = 0, pushed = 0;
    auto has_b = [&](uint32_t i) { return a_local || (i & 1) == 0; };
    auto issue = [&]() {
        while (issued < blocks && issued - pushed < D) {
            const uint32_t n = (issued - pushed + 1) * BLK, s = issued % D, p = issued * step * BLK;
            if constexpr (a_local) {
                cb_reserve_back(b_cb, n);
            } else {
                cb_reserve_back(a_cb, n);
            }
            const uint32_t page = p < len_head              ? t0 + p
                                  : p < len_head + len_tail ? r_last * Wt + (p - len_head)
                                                            : t0 + p - len_tail;
            noc_async_read_set_trid(1 + s);
            if constexpr (!a_local) {
                for (uint32_t d = 0; d < BLK; ++d) {
                    noc_async_read(a.get_noc_addr(page + d), abase + (s * BLK + d) * ab, ab);
                }
            }
            if (has_b(issued)) {
                const uint32_t sb = (a_local ? s : (issued >> 1) % D) * BLK;  // slot in b_cb
                for (uint32_t d = 0; d < BLK; ++d) {
                    noc_async_read(b.get_noc_addr(page + d), bbase + (sb + d) * bb, bb);
                }
            }
            issued++;
        }
    };
    issue();
    {
        cb_reserve_back(scaler_cb, 1);
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(scaler_cb));
        for (uint32_t f = 0; f < 4; ++f, s += 128) {
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 8; ++i) {
                s[i] = scaler2;
            }
#pragma GCC unroll 8
            for (uint32_t i = 8; i < 128; ++i) {
                s[i] = 0;
            }
        }
        cb_push_back(scaler_cb, 1);
    }
    while (pushed < blocks) {
        noc_async_read_barrier_with_trid(1 + pushed % D);
        if constexpr (!a_local) {
            cb_push_back(a_cb, BLK);
        }
        if (has_b(pushed)) {
            cb_push_back(b_cb, BLK);
        }
        pushed++;
        issue();
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    auto arrival = [](uint32_t cb, uint32_t sem) {
        cb_reserve_back(cb, 1);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem)), 1);
        cb_push_back(cb, 1);
    };
    if (len_head) {
        arrival(29, 0);
    }
    if (len_tail) {
        arrival(30, 1);
    }
}
