// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of rope_attention: this core's rows of the packed qkv (tiles [q0 q1 k0 k1 v0 v1] of its head), then
// the ring: chunk t (from 1) is the one the previous core of the head worked on at step t - 1. Keys and
// values travel together; every core sends to the same addresses it receives at.
// Compile-time args: St, M (cores per head), Kc, H, rows per read barrier, TensorAccessorArgs(qkv)
// Runtime args: qkv_addr, head, first row, rows, previous core x, y, next core x, y

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef ZONES
#define ZONE(name) DeviceZoneScopedN(name)
#else
#define ZONE(name)
#endif

void kernel_main() {
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t M = get_compile_time_arg_val(1);
    constexpr uint32_t Kc = get_compile_time_arg_val(2);
    constexpr uint32_t H = get_compile_time_arg_val(3);
    // Few reads in flight: with all cores reading at once, more of them lower the throughput of the NoC.
    constexpr uint32_t batch = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t head = get_arg_val<uint32_t>(1);
    const uint32_t row = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3);

    Noc noc;
    CircularBuffer cb_k(tt::CBIndex::c_1), cb_v(tt::CBIndex::c_2);
    CircularBuffer cb_own_k(tt::CBIndex::c_6), cb_own_v(tt::CBIndex::c_7);
    CircularBuffer cb_x(tt::CBIndex::c_8);
    const uint32_t x_bytes = get_tile_size(tt::CBIndex::c_8);
    const auto x = TensorAccessor(x_args, x_addr);
    const uint32_t image = head / H;
    const uint32_t h = head % H;

    for (uint32_t b = 0; b < rows; b += batch) {
        ZONE("X READ");
        const uint32_t n = rows - b < batch ? rows - b : batch;
        cb_x.reserve_back(6 * n);
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t t = row + b + j;
            for (uint32_t i = 0; i < 6; ++i) {
                const uint32_t page = (image * St + t) * 6 * H + (i / 2) * 2 * H + 2 * h + (i & 1);
                noc.async_read(x, cb_x, x_bytes, {.page_id = page}, {.offset_bytes = (6 * j + i) * x_bytes});
            }
        }
        noc.async_read_barrier();
        cb_x.push_back(6 * n);
    }

    const uint32_t ready_addr = get_semaphore(0);
    const uint32_t valid_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    volatile tt_l1_ptr uint32_t* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    const uint64_t prev_ready = get_noc_addr(get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5), ready_addr);
    const uint64_t next = get_noc_addr(get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7), 0);
    const uint32_t k_bytes = 2 * Kc * get_tile_size(tt::CBIndex::c_1);
    const uint32_t v_bytes = 3 * Kc * get_tile_size(tt::CBIndex::c_2);

    cb_own_k.wait_front(2 * Kc);
    cb_own_v.wait_front(3 * Kc);
    uint32_t k_src = cb_own_k.get_read_ptr();
    uint32_t v_src = cb_own_v.get_read_ptr();
    for (uint32_t t = 1; t < M; ++t) {
        cb_k.reserve_back(2 * Kc);
        cb_v.reserve_back(3 * Kc);
        ZONE("RING");
        const uint32_t k_dst = cb_k.get_write_ptr();
        const uint32_t v_dst = cb_v.get_write_ptr();
        noc_semaphore_inc(prev_ready, 1);
        noc_semaphore_wait_min(ready, t);  // the next core has a free slot
        noc_async_write(k_src, next | k_dst, k_bytes);
        noc_async_write(v_src, next | v_dst, v_bytes);
        *count = t;
        noc_semaphore_set_remote(get_semaphore(2), next | valid_addr);
        noc_async_write_barrier();  // before `count` and the source slot change
        noc_semaphore_wait_min(valid, t);
        cb_k.push_back(2 * Kc);
        cb_v.push_back(3 * Kc);
        k_src = k_dst;
        v_src = v_dst;
    }
    noc_async_atomic_barrier();
}
