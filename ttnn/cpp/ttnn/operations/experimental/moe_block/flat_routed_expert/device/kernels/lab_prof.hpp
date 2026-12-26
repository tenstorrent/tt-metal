// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// LAB: wait-time accounting (flat_options::lab_prof, FLAT_LAB_PROF=1 on the host). LAB_WAIT(acc, stmt) runs a blocking
// call and adds its wall-clock cycles to acc; LAB_REPORT emits acc once into the device profiler log (TS_DATA rows).
#pragma once
#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "flat_options.hpp"

namespace lab_prof {
inline uint32_t clk() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
}  // namespace lab_prof

#define LAB_WAIT(acc, stmt)                           \
    do {                                              \
        if constexpr (flat_options::lab_prof) {       \
            const uint32_t lab_t0_ = lab_prof::clk(); \
            stmt;                                     \
            acc += lab_prof::clk() - lab_t0_;         \
        } else {                                      \
            stmt;                                     \
        }                                             \
    } while (0)
#define LAB_REPORT(name, acc)                                        \
    do {                                                             \
        if constexpr (flat_options::lab_prof) {                      \
            DeviceTimestampedData(name, static_cast<uint64_t>(acc)); \
        }                                                            \
    } while (0)
