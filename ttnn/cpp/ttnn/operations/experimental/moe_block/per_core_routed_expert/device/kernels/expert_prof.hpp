// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Per-core cycle counters for the routed expert kernels (timing study only; compiled in when the named compile-time
// arg "prof" is set). A thread adds the wall-clock cycles between marks to a slot; the totals are emitted at the end
// as device profiler data. No pipe syncs: a compute thread's slot counts the RISC's time (waits are exact, issue-ahead
// work is not).

#pragma once

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"

namespace expert_prof {

FORCE_INLINE uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

template <bool ON>
struct Counters {
    static constexpr uint32_t N = 16;
    uint32_t c[N];
    uint32_t t = 0;
    FORCE_INLINE Counters() {
        if constexpr (ON) {
            for (uint32_t i = 0; i < N; ++i) {
                c[i] = 0;
            }
            t = now();
            c[0] = t;
        }
    }
    FORCE_INLINE void mark() {
        if constexpr (ON) {
            t = now();
        }
    }
    // slot k += cycles since the last mark; the mark moves here
    FORCE_INLINE void add(uint32_t k) {
        if constexpr (ON) {
            const uint32_t n = now();
            c[k] += n - t;
            t = n;
        }
    }
    // a time stamp for since() (0 when off)
    FORCE_INLINE uint32_t stamp() const {
        if constexpr (ON) {
            return now();
        }
        return 0;
    }
    // slot k += cycles since stamp t0 (the mark stays)
    FORCE_INLINE void since(uint32_t k, uint32_t t0) {
        if constexpr (ON) {
            c[k] += now() - t0;
        }
    }
    FORCE_INLINE void count(uint32_t k, uint32_t v = 1) {
        if constexpr (ON) {
            c[k] += v;
        }
    }
    FORCE_INLINE void end() {
        if constexpr (ON) {
            c[1] = now();
        }
    }
};

}  // namespace expert_prof

// Emits slots 0..15 of a Counters as XP_<0..15> (slot 0: start wall clock, 1: end wall clock).
#define EXPERT_PROF_EMIT(cn)                  \
    do {                                      \
        DeviceTimestampedData("XP_00", (cn).c[0]);  \
        DeviceTimestampedData("XP_01", (cn).c[1]);  \
        DeviceTimestampedData("XP_02", (cn).c[2]);  \
        DeviceTimestampedData("XP_03", (cn).c[3]);  \
        DeviceTimestampedData("XP_04", (cn).c[4]);  \
        DeviceTimestampedData("XP_05", (cn).c[5]);  \
        DeviceTimestampedData("XP_06", (cn).c[6]);  \
        DeviceTimestampedData("XP_07", (cn).c[7]);  \
        DeviceTimestampedData("XP_08", (cn).c[8]);  \
        DeviceTimestampedData("XP_09", (cn).c[9]);  \
        DeviceTimestampedData("XP_10", (cn).c[10]); \
        DeviceTimestampedData("XP_11", (cn).c[11]); \
        DeviceTimestampedData("XP_12", (cn).c[12]); \
        DeviceTimestampedData("XP_13", (cn).c[13]); \
        DeviceTimestampedData("XP_14", (cn).c[14]); \
        DeviceTimestampedData("XP_15", (cn).c[15]); \
    } while (0)
