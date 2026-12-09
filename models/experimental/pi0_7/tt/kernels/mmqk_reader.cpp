// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Expert qkv matmul + q/k norm + RoPE: reader. h is multicast in K chunks exactly as in ugg_reader.cpp (the writer
// reads it on the sender). q / k cores also read their 2 norm-weight tiles (j, j + Ht/2), the 4 cos / sin' tiles
// (r, j + c * Ht/2) and fill a ones tile for the row-sum reduce: before the h chunks on the receivers, after on the
// sender. Compile-time args: Mt, Kt, KC, Ht, TensorAccessorArgs(norm w), (cos), (sin').
// Runtime args: nw_addr, cos_addr, sin_addr, j, mode, is_sender, then on the sender: n_rects, per rect: noc x0, y0,
// x1, y1, n_cores, includes_sender
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t KC = get_compile_time_arg_val(2);
    constexpr uint32_t Ht = get_compile_time_arg_val(3);
    constexpr auto ta_w = TensorAccessorArgs<4>();
    constexpr auto ta_cos = TensorAccessorArgs<ta_w.next_compile_time_args_offset()>();
    constexpr auto ta_sin = TensorAccessorArgs<ta_cos.next_compile_time_args_offset()>();
    constexpr uint32_t HALF = Ht / 2, NC = 2;
    const uint32_t j = get_arg_val<uint32_t>(3);
    const uint32_t mode = get_arg_val<uint32_t>(4);
    const uint32_t sender = get_arg_val<uint32_t>(5);
    const uint32_t n_rects = sender ? get_arg_val<uint32_t>(6) : 0;
    constexpr uint32_t cb_h = 0, cb_cos = 3, cb_scaler = 4, cb_sin = 5, cb_nw = 6;

    auto aux = [&]() {
        const uint32_t tb = get_tile_size(cb_cos);
        const auto acc_w = TensorAccessor(ta_w, get_arg_val<uint32_t>(0), tb);
        const auto acc_cos = TensorAccessor(ta_cos, get_arg_val<uint32_t>(1), tb);
        const auto acc_sin = TensorAccessor(ta_sin, get_arg_val<uint32_t>(2), tb);
        cb_reserve_back(cb_nw, NC);
        cb_reserve_back(cb_cos, Mt * NC);
        cb_reserve_back(cb_sin, Mt * NC);
        const uint32_t pw = get_write_ptr(cb_nw), pc = get_write_ptr(cb_cos), ps = get_write_ptr(cb_sin);
        for (uint32_t c = 0; c < NC; ++c) {
            noc_async_read_page(j + c * HALF, acc_w, pw + c * tb);
            for (uint32_t r = 0; r < Mt; ++r) {
                noc_async_read_page(r * Ht + j + c * HALF, acc_cos, pc + (r * NC + c) * tb);
                noc_async_read_page(r * Ht + j + c * HALF, acc_sin, ps + (r * NC + c) * tb);
            }
        }
        cb_reserve_back(cb_scaler, 1);
        volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < 512; ++i) {
            s32[i] = 0x3f803f80u;  // bf16 1.0 pairs
        }
        cb_push_back(cb_scaler, 1);
        noc_async_read_barrier();
        cb_push_back(cb_nw, NC);
        cb_push_back(cb_cos, Mt * NC);
        cb_push_back(cb_sin, Mt * NC);
    };
    if (mode < 2 && !sender) {
        aux();
    }

    const uint32_t th = get_tile_size(cb_h);
    const uint32_t sem = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    cb_reserve_back(cb_h, Mt * Kt);
    const uint32_t base = get_write_ptr(cb_h);
    for (uint32_t c = 0; c < Kt / KC; ++c) {
        const uint32_t off = c * KC * Mt * th, len = KC * Mt * th;
        if (sender) {
            noc_semaphore_wait_min(ready, c + 1);
            noc_async_writes_flushed();
            *sem_ptr = c + 1;
            for (uint32_t q = 0; q < n_rects; ++q) {
                const uint32_t a = 7 + 6 * q;
                const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1);
                const uint32_t x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3);
                const uint32_t n = get_arg_val<uint32_t>(a + 4), self = get_arg_val<uint32_t>(a + 5);
                const uint64_t md = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, base + off)
                                                   : get_noc_multicast_addr(x1, y1, x0, y0, base + off);
                const uint64_t ms = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, sem)
                                                   : get_noc_multicast_addr(x1, y1, x0, y0, sem);
                if (self) {
                    noc_async_write_multicast_loopback_src(base + off, md, len, n, true);
                    noc_semaphore_set_multicast_loopback_src(sem, ms, n);
                } else {
                    noc_async_write_multicast(base + off, md, len, n, true);
                    noc_semaphore_set_multicast(sem, ms, n);
                }
            }
        } else {
            noc_semaphore_wait_min(sem_ptr, c + 1);
        }
        cb_push_back(cb_h, KC * Mt);
    }
    if (sender) {
        noc_async_write_barrier();
        if (mode < 2) {
            aux();
        }
    }
}
