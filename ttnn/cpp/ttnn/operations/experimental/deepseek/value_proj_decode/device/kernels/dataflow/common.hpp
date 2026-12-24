// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace value_proj_decode {

// The step this RISC is at, from its own persistent counter: which half of the scratch the step's groups land in and
// how many arrivals that half's semaphore has counted once they all have.
struct Step {
    uint32_t half;
    uint32_t arrivals(uint32_t ring_size) const { return (iter / 2 + 1) * ring_size; }
    uint32_t iter;
};

inline Step next_step(uint32_t iter_addr) {
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(iter_addr);
    const uint32_t iter = *p;
    *p = iter + 1;
    return {iter & 1, iter};
}

inline volatile tt_l1_ptr uint32_t* sem_ptr(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// Multicasts `bytes` from src to dst on every core of the rectangle (this one among them), then sets flag_sem there to
// 1. The flag follows the data on the same path, so a core that sees it has the data. word: any L1 word of this core's
// to send the flag from; it is overwritten.
inline void multicast_flagged(
    uint32_t src,
    uint32_t dst,
    uint32_t bytes,
    uint32_t start_x,
    uint32_t start_y,
    uint32_t end_x,
    uint32_t end_y,
    uint32_t num_cores,
    uint32_t word,
    uint32_t flag_sem) {
    const auto to = [&](uint32_t addr) {
        return noc_index == 0 ? get_noc_multicast_addr(start_x, start_y, end_x, end_y, addr)
                              : get_noc_multicast_addr(end_x, end_y, start_x, start_y, addr);
    };
    noc_async_write_multicast_loopback_src(src, to(dst), bytes, num_cores);
    noc_async_writes_flushed();
    *sem_ptr(word) = 1;
    noc_semaphore_set_multicast_loopback_src(word, to(flag_sem), num_cores);
    noc_async_writes_flushed();
}

}  // namespace value_proj_decode
