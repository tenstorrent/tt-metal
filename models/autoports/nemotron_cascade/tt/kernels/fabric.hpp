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

// In decode only the two half-rows of each live user enter the next
// projection. The matmul does not reduce across independent rows.
inline void exchange_rows(uint32_t core, uint32_t src, uint32_t dest, uint32_t tiles = 1) {
#if defined(PROJECTION_ONLY) || defined(LM_HEAD) || BATCH_SIZE > 16
    exchange(core, src, dest, 2048 * tiles);
#else
    for (uint32_t i = 0; i < tiles; i++) {
        if constexpr (BATCH_SIZE == 16) {
            exchange(core, src + i * 2048, dest + i * 2048, 1024);
        } else {
            exchange(core, src + i * 2048, dest + i * 2048, 32 * BATCH_SIZE);
            exchange(core, src + i * 2048 + 512, dest + i * 2048 + 512, 32 * BATCH_SIZE);
        }
    }
#endif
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

#if defined(ATTENTION) || defined(MOE) || defined(MAMBA)
inline uint64_t peer_addr(uint32_t core, uint32_t offset) {
    // NoC0 translated worker columns need not be contiguous. The host
    // supplies the ten diagonal coordinates of the Cartesian worker grid.
    constexpr uint32_t xy[] = {
        get_compile_time_arg_val(0),
        get_compile_time_arg_val(1),
        get_compile_time_arg_val(2),
        get_compile_time_arg_val(3),
        get_compile_time_arg_val(4),
        get_compile_time_arg_val(5),
        get_compile_time_arg_val(6),
        get_compile_time_arg_val(7),
        get_compile_time_arg_val(8),
        get_compile_time_arg_val(9)};
    return get_noc_addr(xy[core % 10] & 255, xy[core / 10] >> 8, offset);
}
#endif
