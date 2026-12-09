// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused expert attention: writer (NOC0). Core (h, c): kv head h, key chunk c; each head's C cores form one rectangle
// inside a contiguous run of NoC columns (Blackhole's worker columns jump 7 -> 10; a multicast spanning the gap hangs).
//   1. reads its V chunk; core c = 0 also reads the head's q rows and multicasts them to the rectangle (itself
//      included)
//   2. sends each query tile row's partials to the row's combiner cores, straight into their L1 circular buffers:
//      O tiles [jh*NJ, jh*NJ + NJ) -> combiner (qr, jh) slot c; m and l -> both combiners of qr; then bumps their
//      arrival semaphore
//   3. combiner cores (k = qr*2 + jh < 8): wait for all C chunks, hand them to compute, write the merged NJ tiles
//      into the concatenated-heads output
// Runtime args: q_addr, v_addr, out_addr, h, c, kt0, rot, mc_x0, mc_y0, mc_x1, mc_y1, comb_k (or 0xff), out_tile0,
//               then (x, y) NoC coordinates of the row's 8 combiners
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t KC = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr uint32_t St = get_compile_time_arg_val(2);
    constexpr uint32_t C = get_compile_time_arg_val(3);
    constexpr uint32_t NJ = get_compile_time_arg_val(4);  // output tiles per combiner (Ht / 2)
    constexpr uint32_t sem_q_id = get_compile_time_arg_val(5);
    constexpr uint32_t sem_p_id = get_compile_time_arg_val(6);
    constexpr auto ta_q = TensorAccessorArgs<7>();
    constexpr auto ta_v = TensorAccessorArgs<ta_q.next_compile_time_args_offset()>();
    constexpr auto ta_o = TensorAccessorArgs<ta_v.next_compile_time_args_offset()>();
    constexpr uint32_t RQ = 4, NCOMB = 8;

    uint32_t a = 0;
    const uint32_t q_addr = get_arg_val<uint32_t>(a++);
    const uint32_t v_addr = get_arg_val<uint32_t>(a++);
    const uint32_t o_addr = get_arg_val<uint32_t>(a++);
    const uint32_t h = get_arg_val<uint32_t>(a++);
    const uint32_t c = get_arg_val<uint32_t>(a++);
    const uint32_t kt0 = get_arg_val<uint32_t>(a++);
    const uint32_t rot = get_arg_val<uint32_t>(a++);
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);
    const uint32_t comb_k = get_arg_val<uint32_t>(a++);
    const uint32_t out_tile0 = get_arg_val<uint32_t>(a++);
    uint32_t cx[NCOMB], cy[NCOMB];
    for (uint32_t k = 0; k < NCOMB; ++k) {
        cx[k] = get_arg_val<uint32_t>(a++);
        cy[k] = get_arg_val<uint32_t>(a++);
    }

    constexpr uint32_t cb_q = 0, cb_v = 2, cb_o = 16, cb_mo = 17, cb_lo = 18;
    constexpr uint32_t cb_cm = 6, cb_cl = 7, cb_co = 8, cb_out = 19;
    const uint32_t tb = get_tile_size(cb_v);
    const uint32_t sem_q = get_semaphore(sem_q_id), sem_p = get_semaphore(sem_p_id);
    // combiner buffers sit at the same L1 address on every core of the program and are untouched until filled
    const uint32_t cm_base = get_write_ptr(cb_cm), cl_base = get_write_ptr(cb_cl), co_base = get_write_ptr(cb_co);

    // 1. V chunk (rotated start, see ex_attn_reader.cpp) and q
    const auto acc_v = TensorAccessor(ta_v, v_addr, tb);
    cb_reserve_back(cb_v, KC * Ht);
    {
        const uint32_t n = KC * Ht, base = (h * St + kt0) * Ht, pv = get_write_ptr(cb_v);
        uint32_t i = rot % n;
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_read_page(base + i, acc_v, pv + i * tb);
            i = (i + 1 == n) ? 0 : i + 1;
        }
    }
    cb_reserve_back(cb_q, RQ * Ht);
    const uint32_t pq = get_write_ptr(cb_q);
    if (c == 0) {
        const auto acc_q = TensorAccessor(ta_q, q_addr, tb);
        for (uint32_t i = 0; i < RQ * Ht; ++i) {
            noc_async_read_page(4 * h * Ht + i, acc_q, pq + i * tb);
        }
        noc_async_read_barrier();
        // the rectangle includes this core: write its own q in place (same address) and set its own flag too.
        // NOC1 routes the other way round, so its multicast rectangle runs from the far corner.
        const uint64_t mq = noc_index == 0 ? get_noc_multicast_addr(mx0, my0, mx1, my1, pq)
                                           : get_noc_multicast_addr(mx1, my1, mx0, my0, pq);
        const uint64_t ms = noc_index == 0 ? get_noc_multicast_addr(mx0, my0, mx1, my1, sem_q)
                                           : get_noc_multicast_addr(mx1, my1, mx0, my0, sem_q);
        noc_async_write_multicast_loopback_src(pq, mq, RQ * Ht * tb, C, true);
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_q);
        *s = 1;
        noc_semaphore_set_multicast_loopback_src(sem_q, ms, C);
    } else {
        noc_async_read_barrier();
    }
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_q), 1);
    cb_push_back(cb_v, KC * Ht);
    cb_push_back(cb_q, RQ * Ht);

    // 2. partials to the combiners
    for (uint32_t r = 0; r < RQ; ++r) {
        for (uint32_t j = 0; j < Ht; ++j) {
            const uint32_t k = r * 2 + j / NJ;
            cb_wait_front(cb_o, 1);
            noc_async_write(get_read_ptr(cb_o), get_noc_addr(cx[k], cy[k], co_base + (c * NJ + j % NJ) * tb), tb);
            noc_async_writes_flushed();
            cb_pop_front(cb_o, 1);
        }
        cb_wait_front(cb_mo, 1);
        cb_wait_front(cb_lo, 1);
        for (uint32_t k = r * 2; k < r * 2 + 2; ++k) {
            noc_async_write(get_read_ptr(cb_mo), get_noc_addr(cx[k], cy[k], cm_base + c * tb), tb);
            noc_async_write(get_read_ptr(cb_lo), get_noc_addr(cx[k], cy[k], cl_base + c * tb), tb);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_mo, 1);
        cb_pop_front(cb_lo, 1);
    }
    noc_async_write_barrier();
    for (uint32_t k = 0; k < NCOMB; ++k) {
        noc_semaphore_inc(get_noc_addr(cx[k], cy[k], sem_p), 1);
    }

    // 3. combiner
    if (comb_k < NCOMB) {
        cb_reserve_back(cb_cm, C);
        cb_reserve_back(cb_cl, C);
        cb_reserve_back(cb_co, C * NJ);
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_p), C);
        cb_push_back(cb_cm, C);
        cb_push_back(cb_cl, C);
        cb_push_back(cb_co, C * NJ);
        const auto acc_o = TensorAccessor(ta_o, o_addr, tb);
        for (uint32_t j = 0; j < NJ; ++j) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(out_tile0 + j, acc_o, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_atomic_barrier();
    noc_async_write_barrier();
}
