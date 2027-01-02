// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "common.hpp"

constexpr uint32_t NCHIPS = get_compile_time_arg_val(0);

inline void consume_wave(uint32_t sem) {
    wait_min(sem, NCHIPS);
    noc_semaphore_inc(get_noc_addr(sem), 0u - NCHIPS);
    noc_async_atomic_barrier();
}

void kernel_main() {
    size_t a = 0;
    const uint32_t rows_sem = get_arg_val<uint32_t>(a++);  // global: rows of my tokens arrived
    const uint32_t go_sem = get_arg_val<uint32_t>(a++);    // local semaphore id on hash / convert cores
    const uint32_t n_hash = get_arg_val<uint32_t>(a++);
    const size_t hash_xy = a;
    a += n_hash;
    const uint32_t n_conv = get_arg_val<uint32_t>(a++);
    const size_t conv_xy = a;
    a += n_conv;
    const uint32_t go = get_semaphore(go_sem);
    for (uint32_t i = 0; i < n_hash; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(hash_xy + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, go), 1);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
    a = conv_xy + n_conv;
    const uint32_t req_sem = get_arg_val<uint32_t>(a++);
    const uint32_t senders = get_arg_val<uint32_t>(a++);
    consume_wave(req_sem);
    for (uint32_t i = 0; i < senders; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(a++);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, go), 1);
    }
    noc_async_atomic_barrier();
    // First wave uses its own counter. Fast second-wave sources cannot satisfy it.
    const uint32_t early_sem = get_arg_val<uint32_t>(a++);
    consume_wave(early_sem);
    for (uint32_t w = 0; w < n_conv; ++w) {
        const uint32_t xy = get_arg_val<uint32_t>(conv_xy + w);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, go), 1);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
    consume_wave(rows_sem);
    for (uint32_t i = 0; i < n_conv; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(conv_xy + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, go), 1);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
}
