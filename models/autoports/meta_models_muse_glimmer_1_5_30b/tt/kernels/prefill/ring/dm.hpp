// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Prefill data-movement helpers (tt/prefill.py passes every size / offset / id as a define).
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t R = PF_R, L0 = PF_L0;
using vu32 = volatile tt_l1_ptr uint32_t;
inline vu32* sem_ptr(uint32_t id) { return reinterpret_cast<vu32*>(get_semaphore(id)); }
inline uint32_t rd_word(uint32_t a) { return *reinterpret_cast<vu32*>(a); }
inline void wait_ge(vu32* p, uint32_t v) {
    do { invalidate_l1_cache(); } while (static_cast<int32_t>(*p - v) < 0);
}
inline void inc_xy(uint32_t xy, uint32_t addr, uint32_t n = 1) {
    noc_semaphore_inc(get_noc_addr(xy & 0xFF, xy >> 8, addr), n);
}
inline uint64_t at_xy(uint32_t xy, uint32_t addr) { return get_noc_addr(xy & 0xFF, xy >> 8, addr); }

// one-word tokens between the data-movement RISC and the compute kernel
inline void tok_push(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void tok_wait(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }

// pages the consumer has popped from `cb`, as a monotonic 32-bit count
struct Popped {
    uint32_t cb, n = 0;
    uint16_t last = 0;
    explicit Popped(uint32_t c) : cb(c) { last = static_cast<uint16_t>(reg_read(reinterpret_cast<uintptr_t>(get_cb_tiles_acked_ptr(cb)))); }
    uint32_t get() {
        invalidate_l1_cache();
        const uint16_t a = static_cast<uint16_t>(reg_read(reinterpret_cast<uintptr_t>(get_cb_tiles_acked_ptr(cb))));
        n += static_cast<uint16_t>(a - last);
        last = a;
        return n;
    }
};
