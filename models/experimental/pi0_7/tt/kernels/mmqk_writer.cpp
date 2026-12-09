// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Expert qkv matmul + q/k norm + RoPE: writer. The weights are already in the landing CB (prefetched by the program
// before, see fused_mm64.py), so it only marks them available; on the sender it reads h chunk by chunk (k-major) and
// flags each chunk in semaphore 1 for the reader's multicast. q / k cores send their 2 partial row-sum tiles to slot
// j of the 4 head cores' cb_all (same L1 address everywhere), count arrivals in semaphore 2, then hand cb_all to
// compute. Output tile (r, c) goes to page dst0 + r * Ht + c * Ht/2 of q (mode 0) or the K/V buffer (mode 1 / 2).
// Compile-time args: Mt, Kt, KC, Ht, TensorAccessorArgs(h), (q), (kv).
// Runtime args: h_addr, is_sender, mode, j, dst_addr, dst0, 4 x (noc x, noc y) of the head's cores, then on the
// sender: n_rects, per rect: noc x0, y0, x1, y1, n_cores, includes_sender (its multicast share, never the sender's own)
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t KC = get_compile_time_arg_val(2);
    constexpr uint32_t Ht = get_compile_time_arg_val(3);
    constexpr auto ta_h = TensorAccessorArgs<4>();
    constexpr auto ta_q = TensorAccessorArgs<ta_h.next_compile_time_args_offset()>();
    constexpr auto ta_kv = TensorAccessorArgs<ta_q.next_compile_time_args_offset()>();
    constexpr uint32_t NC = 2, HALF = Ht / 2, NPEER = 4;
    const uint32_t sender = get_arg_val<uint32_t>(1);
    const uint32_t mode = get_arg_val<uint32_t>(2);
    const uint32_t j = get_arg_val<uint32_t>(3);
    const uint32_t dst_addr = get_arg_val<uint32_t>(4);
    const uint32_t dst0 = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb_h = 0, cb_w = 1, cb_part = 9, cb_all = 10, cb_q = 16, cb_kv = 17;
    cb_reserve_back(cb_w, Kt * NC);
    cb_push_back(cb_w, Kt * NC);
    if (sender) {
        const uint32_t th = get_tile_size(cb_h);
        const auto acc_h = TensorAccessor(ta_h, get_arg_val<uint32_t>(0), th);
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        const uint32_t base = get_write_ptr(cb_h);
        const uint32_t n_rects = get_arg_val<uint32_t>(14);
        const uint32_t ready_addr = get_semaphore(1), sem0 = get_semaphore(0);
        for (uint32_t c = 0; c < Kt / KC; ++c) {
            for (uint32_t k = c * KC; k < (c + 1) * KC; ++k) {
                for (uint32_t r = 0; r < Mt; ++r) {
                    noc_async_read_page(r * Kt + k, acc_h, base + (k * Mt + r) * th);
                }
            }
            noc_async_read_barrier();
            noc_async_writes_flushed();  // the last semaphore multicast has read `ready` before it changes
            *ready = c + 1;
            // this kernel's share of the multicasts (NOC1; the reader does the others on NOC0): chunk c, then
            // the receivers' semaphore 0 <- c + 1 from `ready`
            const uint32_t off = c * KC * Mt * th, len = KC * Mt * th;
            for (uint32_t q = 0; q < n_rects; ++q) {
                const uint32_t a = 15 + 6 * q;
                const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1);
                const uint32_t x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3);
                const uint32_t n = get_arg_val<uint32_t>(a + 4);
                const uint64_t md = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, base + off)
                                                   : get_noc_multicast_addr(x1, y1, x0, y0, base + off);
                const uint64_t ms = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, sem0)
                                                   : get_noc_multicast_addr(x1, y1, x0, y0, sem0);
                noc_async_write_multicast(base + off, md, len, n, true);
                noc_semaphore_set_multicast(ready_addr, ms, n);
            }
        }
        noc_async_write_barrier();
    }
    if (mode < 2) {
        const uint32_t tp = get_tile_size(cb_part);
        cb_reserve_back(cb_all, NPEER * Mt);
        const uint32_t slot = get_write_ptr(cb_all) + j * Mt * tp;
        const uint32_t sem = get_semaphore(2);
        cb_wait_front(cb_part, Mt);
        const uint32_t src = get_read_ptr(cb_part);
        for (uint32_t q = 0; q < NPEER; ++q) {
            const uint32_t x = get_arg_val<uint32_t>(6 + 2 * q), y = get_arg_val<uint32_t>(7 + 2 * q);
            noc_async_write(src, get_noc_addr(x, y, slot), Mt * tp);
        }
        noc_async_write_barrier();
        for (uint32_t q = 0; q < NPEER; ++q) {
            const uint32_t x = get_arg_val<uint32_t>(6 + 2 * q), y = get_arg_val<uint32_t>(7 + 2 * q);
            noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
        }
        noc_async_atomic_barrier();
        cb_pop_front(cb_part, Mt);
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), NPEER);
        cb_push_back(cb_all, NPEER * Mt);
    }
    const uint32_t cb_out = mode == 0 ? cb_q : cb_kv;
    const uint32_t tb = get_tile_size(cb_out);
    const auto acc_q = TensorAccessor(ta_q, dst_addr, tb);
    const auto acc_kv = TensorAccessor(ta_kv, dst_addr, tb);
    for (uint32_t r = 0; r < Mt; ++r) {
        cb_wait_front(cb_out, NC);
        uint32_t p = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < NC; ++c) {
            const uint32_t page = dst0 + r * Ht + c * HALF;
            if (mode == 0) {
                noc_async_write_page(page, acc_q, p);
            } else {
                noc_async_write_page(page, acc_kv, p);
            }
            p += tb;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, NC);
    }
    noc_async_write_barrier();
}
