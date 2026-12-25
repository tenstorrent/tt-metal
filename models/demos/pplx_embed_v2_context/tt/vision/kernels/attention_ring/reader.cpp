// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of attention_ring (NOC 0). The cores of a group hold the same rows, one core per head. Three rings:
//  1. x: the group's rows; every core reads its share and passes on what comes from the previous core of the group.
//  2. keys and values: chunk t (from 1) is the one the previous core of the head worked on at step t - 1.
//  3. the attention outputs of the heads go around the group.
// Unicasts between neighbours use all links at once; a multicast per piece took several times as long.
// Compile-time args: M, Kc, H, Kt, reads per barrier, 1 if spare cores are used (layout.h),
// 1 if x_addr is the L1 address of the own rows on every core, TensorAccessorArgs(x), residual map of y
// Runtime args: x_addr, head, first row, rows, then x, y of: previous, next core of the head, previous, next core of the group,
// 1 if a spare core computes the attention of the last row, y addr, grid column, row, 1 if the writer passes the outputs on
// Semaphores: 0 ready, 1 valid, 2 count of ring 2; 3, 4, 5 the same of ring 1; 6 region of the next core free, 7 outputs in

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "layout.h"
#include "output.h"
#include "../global_attention/zone.h"

using namespace layout;

void kernel_main() {
    constexpr uint32_t M = get_compile_time_arg_val(0);
    constexpr uint32_t Kc = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr uint32_t Kt = get_compile_time_arg_val(3);
    constexpr uint32_t batch = get_compile_time_arg_val(4);
    constexpr bool spare = get_compile_time_arg_val(5) != 0;
    constexpr bool LOCAL = get_compile_time_arg_val(6) != 0;
    constexpr auto x_args = TensorAccessorArgs<7>();
    const uint32_t head = get_arg_val<uint32_t>(1);
    const uint32_t row = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3);
    auto sem = [](uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)); };
    auto core = [](uint32_t a, uint32_t addr) { return get_noc_addr(get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), addr); };
    volatile tt_l1_ptr uint32_t* count = sem(2);
    const uint32_t region = get_write_ptr(cb_x);
    const uint64_t group_next = core(10, 0);

    {
        ZONE("X IN");
        const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0));
        // Every core goes through the rows in its own order: its own ones, then those of the previous core, and so on. So the
        // next core gets the first rows of this core's order, all but the next core's own, behind its own ones.
        // Row e of the order is in slot e % SLOTS.
        const uint32_t xb = get_tile_size(cb_x), slot = Kt * xb;
        const uint32_t own = Piece::rows(rows, H, head), first = (row + Piece::first(rows, H, head)) * Kt;
        const uint32_t next_own = Piece::rows(rows, H, (head + 1) % H);
        cb_reserve_back(tok_x, own);
        if (LOCAL && own) {  // small images: some cores have no rows of their own, and a read of length 0 hangs the NOC
            noc_async_read(get_noc_addr(get_arg_val<uint32_t>(0)), region, own * slot);
        }
        for (uint32_t t = 0; !LOCAL && t < own * Kt; ++t) {
            noc_async_read(x.get_noc_addr(first + t), region + t * xb, xb);
            if ((t + 1) % batch == 0) {
                noc_async_read_barrier();
            }
        }
        noc_async_read_barrier();
        cb_push_back(tok_x, own);
        const uint64_t prev_ready = core(8, get_semaphore(3));
        const uint32_t to_get = rows - own, to_send = rows - next_own;
        uint32_t granted = 0, got = 0, sent = 0;  // slots offered to the previous core, rows that came, rows passed on
        while (got < to_get || sent < to_send) {
            if (granted < to_get) {
                const uint32_t e = own + granted;  // a slot is free when the compute kernel and the next core are done with it
                const bool passed = e < SLOTS || e - SLOTS < sent || e - SLOTS >= to_send;
                if (passed && cb_pages_reservable_at_back(tok_x, granted - got + 1)) {
                    noc_semaphore_inc(prev_ready, 1);
                    ++granted;
                }
            }
            invalidate_l1_cache();
            if (got < to_get && *sem(4) > got) {
                cb_reserve_back(tok_x, 1);
                cb_push_back(tok_x, 1);
                ++got;
            }
            if (sent < to_send && sent < own + got && *sem(3) > sent) {
                noc_async_write(
                    region + (sent % SLOTS) * slot, group_next | (region + ((next_own + sent) % SLOTS) * slot), slot);
                *sem(5) = ++sent;
                noc_semaphore_set_remote(get_semaphore(5), group_next | get_semaphore(4));
                noc_async_writes_flushed();
            }
        }
    }

    {
        constexpr uint32_t cb_k = 1, cb_v = 2;
        const uint32_t valid_addr = get_semaphore(1);
        volatile tt_l1_ptr uint32_t *ready = sem(0), *valid = sem(1);
        const uint64_t prev_ready = core(4, get_semaphore(0));
        const uint64_t next = core(6, 0);
        const uint32_t k_bytes = 2 * Kc * get_tile_size(cb_k);
        const uint32_t v_bytes = 3 * Kc * get_tile_size(cb_v);
        // The compute kernel has packed the own chunk into the first slots.
        cb_wait_front(tok_kv, 1);
        uint32_t k_src = get_write_ptr(cb_k);
        uint32_t v_src = get_write_ptr(cb_v);
        cb_reserve_back(cb_k, 2 * Kc);
        cb_reserve_back(cb_v, 3 * Kc);
        cb_push_back(cb_k, 2 * Kc);
        cb_push_back(cb_v, 3 * Kc);
        for (uint32_t t = 1; t < M; ++t) {
            cb_reserve_back(cb_k, 2 * Kc);
            cb_reserve_back(cb_v, 3 * Kc);
            if (spare && t == 2) {
                noc_semaphore_wait_min(sem(sem_kept), 1);  // this chunk replaces the own one
            }
            const uint32_t k_dst = get_write_ptr(cb_k);
            const uint32_t v_dst = get_write_ptr(cb_v);
            noc_semaphore_inc(prev_ready, 1);
            noc_semaphore_wait_min(ready, t);  // the next core has a free slot
            noc_async_write(k_src, next | k_dst, k_bytes);
            noc_async_write(v_src, next | v_dst, v_bytes);
            *count = t;
            noc_semaphore_set_remote(get_semaphore(2), next | valid_addr);
            noc_async_writes_flushed();  // before `count` and the source slot change
            noc_semaphore_wait_min(valid, t);
            cb_push_back(cb_k, 2 * Kc);
            cb_push_back(cb_v, 3 * Kc);
            k_src = k_dst;
            v_src = v_dst;
        }
    }

    {
        ZONE("GATHER");
        // Nothing may land here before this core has read its last weights.
        cb_wait_front(tok_free, 1);
        noc_semaphore_inc(core(8, get_semaphore(6)), 1);
        auto arrived = []() {
            cb_reserve_back(tok_all, 1);
            cb_push_back(tok_all, 1);
        };
        cb_wait_front(tok_own, 1);
        const uint32_t gb = get_tile_size(cb_g);
        if (get_arg_val<uint32_t>(12)) {
            noc_semaphore_wait_min(sem(sem_result), 1);
            noc_async_read(
                get_noc_addr(get_write_ptr(cb_keep) + Keep<Kc>::OUT * gb), region + (head * 2 * Kc + 2 * (rows - 1)) * gb, 2 * gb);
            noc_async_read_barrier();
        }
        arrived();
        *sem(sem_own) = 1;
        auto collect = [&](uint32_t t) {
            noc_semaphore_wait_min(sem(7), t);
            arrived();
        };
        if (get_arg_val<uint32_t>(16)) {  // the writer sends
            for (uint32_t t = 1; t < H; ++t) {
                collect(t);
            }
        } else {
            gather_send<H>(group_next, head, 2 * Kc, 2 * rows, collect);
        }
    }
    send_output<Residual<x_args.next_compile_time_args_offset()>, Kt, true>(
        tok_y, 1, get_arg_val<uint32_t>(13), row, rows, head, get_arg_val<uint32_t>(14), get_arg_val<uint32_t>(15));
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
