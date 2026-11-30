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

// The multicast rectangle (x0, y0) .. (x1, y1), corners in ascending order, for this kernel's NOC. NOC1 runs from
// high to low coordinates on Blackhole, so its rectangle is given end corner first; with the corners in ascending
// order a NOC1 multicast stalls its sender. Same rule as
// ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp
// (the swap for NOC_1) and models/demos/deepseek_v3_b1/unified_kernels/mcast.hpp (get_noc_multicast_addr<noc>).
FORCE_INLINE uint64_t grid_mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr) : get_noc_multicast_addr(x1, y1, x0, y0, addr);
}

// Bounded forms of the NOC waits a data-movement kernel would otherwise sit in for ever: the write / atomic command
// buffer free, all non-posted writes acknowledged, all atomics acknowledged. False when HY4_SPIN_LIMIT spins passed:
// the caller reports and stops sending instead of hanging the chip.
FORCE_INLINE bool write_buf_free() {
    for (uint32_t spin = 0; spin < HY4_SPIN_LIMIT; ++spin) {
        if (noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
            return true;
        }
    }
    return false;
}
FORCE_INLINE bool atomic_buf_free() {
    for (uint32_t spin = 0; spin < HY4_SPIN_LIMIT; ++spin) {
        if (noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
            return true;
        }
    }
    return false;
}
FORCE_INLINE bool writes_flushed() {
    for (uint32_t spin = 0; spin < HY4_SPIN_LIMIT; ++spin) {
        if (ncrisc_noc_nonposted_writes_flushed(noc_index)) {
            invalidate_l1_cache();
            return true;
        }
    }
    return false;
}
FORCE_INLINE bool atomics_flushed() {
    for (uint32_t spin = 0; spin < HY4_SPIN_LIMIT; ++spin) {
        if (ncrisc_noc_nonposted_atomics_flushed(noc_index)) {
            invalidate_l1_cache();
            return true;
        }
    }
    return false;
}

// `bytes` from local L1 to `addr` on every core of the grid rectangle, one packet (at most 16 KB) at a time, each
// issued only once the command buffer is free. False when a packet could not be issued in time.
inline bool grid_mcast_write(
    uint32_t src, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr, uint32_t bytes, uint32_t dests) {
    for (uint32_t done = 0; done < bytes;) {
        const uint32_t n = bytes - done < NOC_MAX_BURST_SIZE ? bytes - done : NOC_MAX_BURST_SIZE;
        if (!write_buf_free()) {
            return false;
        }
        noc_async_write_multicast_one_packet(src + done, grid_mcast_addr(x0, y0, x1, y1, addr + done), n, dests);
        done += n;
    }
    return true;
}

// One multicast atomic increment (by incr) of the word at `addr` on every core of the grid rectangle. False when the
// atomic command buffer did not come free in time.
inline bool grid_mcast_inc(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr, uint32_t incr, uint32_t dests) {
    if (!atomic_buf_free()) {
        return false;
    }
    noc_semaphore_inc_multicast(grid_mcast_addr(x0, y0, x1, y1, addr), incr, dests);
    return true;
}

// The word at `addr` of every core of the grid rectangle set to `value` by one 4-byte multicast write issued behind
// whatever this core multicast before it (the same command buffer and route: it lands after it), in place of a
// multicast atomic issued once the data's acknowledgements are in. `stage`: 4 writable bytes of this core's L1 at
// the destination's offset in the 16-byte word, not rewritten before the command buffer is free again. For words
// whose readers only compare (>= 1) and clear, and whose only writer is this core.
inline bool grid_mcast_word(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr, uint32_t value, uint32_t stage, uint32_t dests) {
    if (!write_buf_free()) {
        return false;
    }
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage)[0] = value;
    noc_async_write_multicast_one_packet(stage, grid_mcast_addr(x0, y0, x1, y1, addr), 4, dests);
    return true;
}

// Wait (bounded) for the hub's release and clear this core's release words for the next launch.
inline bool wait_release() {
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem(SEM_GO));
    const bool released = wait_ge(go, 1);
    if (released) {
        go[0] = 0;
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem(SEM_X))[0] = 0;  // (the router's start, sent before)
    }
    return released;
}

// Write (my noc x, y, code) into status word `word` of the hub (scratch: 4 writable bytes of this core's L1).
inline void report(
    uint32_t hub_x, uint32_t hub_y, uint32_t status_addr, uint32_t word, uint32_t code, uint32_t scratch) {
    // (a NOC write takes its data at the destination's offset within the 16-byte word: source and destination are
    // kept congruent mod 16)
    const uint32_t dst = status_addr + 4 * word;
    const uint32_t src = (scratch & ~15u) + (dst & 15u);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src)[0] =
        (static_cast<uint32_t>(my_x[noc_index]) << 24) | (static_cast<uint32_t>(my_y[noc_index]) << 16) | code;
    if (write_buf_free()) {
        noc_async_write(src, get_noc_addr(hub_x, hub_y, dst), 4);
        writes_flushed();
    }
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
    // (NOC0 coordinates, the ones the host knows the core by; NOC1 numbers the cores the other way round)
    const uint32_t id = (static_cast<uint32_t>(my_y[0]) - 2) * 16 + static_cast<uint32_t>(my_x[0]);
    const uint32_t dst = status_addr + 4 * (ST_TIMING + 2 * id);
    const uint32_t src = (scratch & ~15u) + (dst & 15u);  // congruent mod 16 with the destination (see report)
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    s[0] = first;
    s[1] = done;
    if (id < 160 && write_buf_free()) {
        noc_async_write(src, get_noc_addr(hub_x, hub_y, dst), 8);
        writes_flushed();
    }
}
#endif

}  // namespace hy4moe
