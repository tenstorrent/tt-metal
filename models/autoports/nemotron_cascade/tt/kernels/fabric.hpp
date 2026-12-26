// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

// Writer NOC0. A sender owns a disjoint interval of the same CB on all 100 cores.
inline uint64_t grid_addr(uint32_t addr) {
    uint32_t lo = get_arg_val<uint32_t>(6);
    uint32_t hi = get_arg_val<uint32_t>(7);
    return get_noc_multicast_addr(lo & 255, lo >> 8, hi & 255, hi >> 8, addr);
}

inline void exchange(uint32_t core, uint32_t src, uint32_t dest, uint32_t bytes) {
    noc_async_write_multicast_loopback_src(src, grid_addr(dest), bytes, 100);
}

inline void barrier(uint32_t core) {
    noc_async_write_barrier();
    auto* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    if (core == 0) {
        noc_semaphore_wait(count, 99);
        noc_semaphore_set(count, 0);
        noc_semaphore_set(ready, 1);
        noc_semaphore_set_multicast(get_semaphore(1), grid_addr(get_semaphore(1)), 99);
        noc_async_write_barrier();
    } else {
        const uint32_t lo = get_arg_val<uint32_t>(6);
        noc_semaphore_inc(get_noc_addr(lo & 255, lo >> 8, get_semaphore(0)), 1);
        noc_semaphore_wait(ready, 1);
        noc_semaphore_set(ready, 0);
    }
}

inline uint64_t peer_addr(uint32_t core, uint32_t offset) {
    uint32_t lo = get_arg_val<uint32_t>(6);
    // Blackhole NoC0 translated worker columns are 1..7 and 10..16.
    // A unicast to x=8/9 never returns, even though rectangular multicast
    // skips those columns. Harvested columns are remapped by UMD.
    const uint32_t x = (lo & 255) + core % 10;
    return get_noc_addr(x < 8 ? x : x + 2, (lo >> 8) + core / 10, offset);
}
