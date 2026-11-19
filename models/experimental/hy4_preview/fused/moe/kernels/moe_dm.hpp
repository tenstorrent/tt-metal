// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Data-movement helpers of the Hy4 decode MoE program: bounded waits on values another core writes into this core's
// L1, and the timeout report to the hub's status words.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"

namespace hy4moe {

// Spin until *p >= need. False when HY4_SPIN_LIMIT spins passed first.
FORCE_INLINE bool wait_ge(volatile tt_l1_ptr uint32_t* p, uint32_t need) {
    for (uint32_t spin = 0; spin < HY4_SPIN_LIMIT; ++spin) {
        invalidate_l1_cache();
        if (*p >= need) {
            return true;
        }
    }
    return false;
}

// Write (my noc x, y, code) into status word `word` of the hub (scratch: 4 writable bytes of this core's L1).
inline void report(uint32_t hub_x, uint32_t hub_y, uint32_t status_addr, uint32_t word, uint32_t code, uint32_t scratch) {
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    s[0] = (static_cast<uint32_t>(my_x[noc_index]) << 24) | (static_cast<uint32_t>(my_y[noc_index]) << 16) | code;
    noc_async_write(scratch, get_noc_addr(hub_x, hub_y, status_addr + 4 * word), 4);
    noc_async_write_barrier();
}

// FP32 bits of a value in [0, 1] -> Q30 (exact for values of 2^-6 and above)
FORCE_INLINE int32_t q30(uint32_t b) {
    const uint32_t e = (b >> 23) & 0xFF;
    if (e == 0 || (b >> 31)) {
        return 0;
    }
    const uint32_t m = (b & 0x7FFFFF) | 0x800000;
    if (e >= 120) {
        return e > 127 ? (1 << 30) : static_cast<int32_t>(m << (e - 120));
    }
    return 120 - e > 31 ? 0 : static_cast<int32_t>(m >> (120 - e));
}

// A router candidate: selection key (score + bias, Q30), score (Q30), expert id.
struct Candidate {
    int32_t key;
    int32_t score;
    uint32_t id;
};

// Insert c into list (K entries, best first) if it beats the last one. A strictly greater key wins, so of equal keys
// the one inserted first stays ahead: insert in ascending expert id for "ties to the lower id".
template <uint32_t K>
FORCE_INLINE void insert_candidate(Candidate* list, int32_t key, int32_t score, uint32_t id) {
    if (key > list[K - 1].key) {
        uint32_t p = K - 1;
        while (p > 0 && key > list[p - 1].key) {
            list[p] = list[p - 1];
            --p;
        }
        list[p].key = key;
        list[p].score = score;
        list[p].id = id;
    }
}

#ifdef HY4_TIMING
// Measurement only: wall-clock cycles of this core (low 32 bits), and (cycles from the release to the first
// hand-over, to the end) into the hub's status tensor at words ST_TIMING + 2 * ((noc y - 2) * 16 + noc x).
FORCE_INLINE uint32_t now() { return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
inline void report_timing(
    uint32_t hub_x, uint32_t hub_y, uint32_t status_addr, uint32_t first, uint32_t done, uint32_t scratch) {
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    s[0] = first;
    s[1] = done;
    const uint32_t id = (static_cast<uint32_t>(my_y[noc_index]) - 2) * 16 + static_cast<uint32_t>(my_x[noc_index]);
    noc_async_write(scratch, get_noc_addr(hub_x, hub_y, status_addr + 4 * (ST_TIMING + 2 * id)), 8);
    noc_async_write_barrier();
}
#endif

}  // namespace hy4moe
