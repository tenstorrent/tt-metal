// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the split add + RMSNorm (compute_halves.cpp, order of the segments as in reader_halves.cpp). First the odd blocks of b
// and gamma: this core's row-major bf16 copy is read in one request and copied into row 0 of the tiles of the columns this
// core has (the compute kernel broadcasts the row). A core-local y is packed in place by the compute kernel; another y is
// written from the CB it is kept in (nobody pops it).
// Compile-time args: Wt, depth, y_local, accessors of y, n, gamma, b.
// Runtime args: y, n, t0, t1, gamma, gamma page, NoC x / y of the previous and of the next core, b.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t D = get_compile_time_arg_val(1);
    constexpr bool y_local = get_compile_time_arg_val(2) != 0;
    constexpr auto y_args = TensorAccessorArgs<3>();
    constexpr auto n_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<n_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr uint32_t gamma_cb = 3, b_cb = 4, stage_cb = 5, n_cb = 17, y_cb = 24, send_cb = 27, BLK = 4;
    const uint32_t y_addr = get_arg_val<uint32_t>(0), n_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(2), t1 = get_arg_val<uint32_t>(3);
    const uint32_t yb = get_tile_size(y_cb), nb = get_tile_size(n_cb), part = get_tile_size(send_cb);
    const auto y = TensorAccessor(y_args, y_addr);
    const auto n = TensorAccessor(n_args, n_addr);
    const auto g = TensorAccessor(g_args, get_arg_val<uint32_t>(4));

    const auto b = TensorAccessor(b_args, get_arg_val<uint32_t>(10));
    const uint32_t bb = get_tile_size(b_cb);

    const uint32_t r_last = (t1 - 1) / Wt, c_head = t0 % Wt, c_tail = t1 - r_last * Wt;
    const uint32_t len_head = c_head ? Wt - c_head : 0, len_tail = c_tail != Wt ? c_tail : 0;
    const uint32_t len = t1 - t0, shared = len_head + len_tail;

    auto page_of = [&](uint32_t p) {
        return p < len_head ? t0 + p : p < shared ? r_last * Wt + (p - len_head) : t0 + p - len_tail;
    };
    {
        constexpr uint32_t TRID_G = 15;
        cb_reserve_back(gamma_cb, Wt);
        const uint32_t stage = get_write_ptr(stage_cb), base = get_write_ptr(gamma_cb);
        const uint32_t blocks = len / BLK / 2, bbase = get_write_ptr(b_cb);
        uint32_t issued = 0, pushed = 0;
        auto issue = [&]() {
            while (issued < blocks && issued - pushed < D) {
                cb_reserve_back(b_cb, (issued - pushed + 1) * BLK);
                const uint32_t s = issued % D, page = page_of((2 * issued + 1) * BLK);
                noc_async_read_set_trid(1 + s);
                for (uint32_t d = 0; d < BLK; ++d) {
                    noc_async_read(b.get_noc_addr(page + d), bbase + (s * BLK + d) * bb, bb);
                }
                issued++;
            }
        };
        issue();
        noc_async_read_set_trid(TRID_G);
        noc_async_read(g.get_noc_addr(get_arg_val<uint32_t>(5)), stage, Wt * 64);
        auto place = [&]() {
            noc_async_read_barrier_with_trid(TRID_G);
            noc_async_read_set_trid(TRID_G);
            noc_async_read_one_packet_set_state(get_noc_addr(stage), 32);
            auto tiles = [&](uint32_t c0, uint32_t c1) {
                for (uint32_t s = stage + c0 * 64, d = base + c0 * 2048; s < stage + c1 * 64; s += 64, d += 2048) {
                    noc_async_read_one_packet_with_state(s, d);
                    noc_async_read_one_packet_with_state(s + 32, d + 512);
                }
            };
            if (len > shared) {
                tiles(0, Wt);
            } else {
                tiles(0, len_tail);
                tiles(len_head ? c_head : Wt, Wt);
            }
            noc_async_read_barrier_with_trid(TRID_G);
            cb_push_back(gamma_cb, Wt);
        };
        // the compute kernel takes gamma before the first full row, so it must not wait behind the blocks of that row
        const uint32_t before = shared / BLK / 2;
        while (pushed < blocks) {
            if (pushed == before) {
                place();
            }
            noc_async_read_barrier_with_trid(1 + pushed % D);
            cb_push_back(b_cb, BLK);
            pushed++;
            issue();
        }
        if (before >= blocks) {
            place();
        }
        noc_async_read_set_trid(0);
    }

    const uint32_t ybase = get_read_ptr(y_cb);
    auto write_y = [&](uint32_t p0, uint32_t p1) {  // the CB holds the tiles in the order of the pages
        if constexpr (!y_local) {
            for (uint32_t p = p0; p < p1; p += BLK) {
                cb_wait_front(y_cb, p + BLK);
                const uint32_t page = page_of(p);
                for (uint32_t d = 0; d < BLK; ++d) {
                    noc_async_write(ybase + (page - t0 + d) * yb, y.get_noc_addr(page + d), yb);
                }
            }
        }
    };
    auto write_n = [&](uint32_t p0, uint32_t p1) {
        for (uint32_t p = p0; p < p1; p += BLK) {
            cb_wait_front(n_cb, BLK);
            const uint32_t src = get_read_ptr(n_cb), page = page_of(p);
            for (uint32_t d = 0; d < BLK; ++d) {
                noc_async_write(src + d * nb, n.get_noc_addr(page + d), nb);
            }
            noc_async_writes_flushed();
            cb_pop_front(n_cb, BLK);
        }
    };
    // own partial sum of a shared row -> the neighbour's mailbox CB (same address on every core), then its semaphore
    // (same virtual channel: ordered behind the data; semaphore 2 holds the value 1)
    auto send = [&](uint32_t cb, uint32_t sem, uint32_t arg) {
        const uint32_t x = get_arg_val<uint32_t>(arg), yy = get_arg_val<uint32_t>(arg + 1);
        cb_wait_front(send_cb, 1);
        noc_async_write(get_read_ptr(send_cb), get_noc_addr(x, yy, get_write_ptr(cb)), part);
        noc_semaphore_set_remote(get_semaphore(2), get_noc_addr(x, yy, get_semaphore(sem)));
        noc_async_writes_flushed();
        cb_pop_front(send_cb, 1);
    };
    if (len_head) {
        send(30, 1, 6);
    }
    if (len_tail) {
        send(29, 0, 8);
    }
    write_y(0, shared);
    for (uint32_t p = shared; p < len; p += Wt) {
        write_y(p, p + Wt);
        write_n(p, p + Wt);
    }
    write_n(0, shared);
    noc_async_write_barrier();
}
