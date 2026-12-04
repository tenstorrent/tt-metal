// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// RISC-side cycle accumulators for conv2 (define CONV2_PROF, conv2.py PPLX_CONV2_PROF=1, profiler builds
// only). C2T(i, stmt) adds the wall-clock cycles of stmt to slot i; C2DUMP() emits every slot once at kernel end as
// DeviceTimestampedData ("c2_<i>"), parsed by a probe script Off: plain statements, no cost.
#pragma once
#include <cstdint>
#ifdef CONV2_PROF
#include "api/debug/kernel_profiler.hpp"
inline uint32_t c2clk() { return reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)[0]; }
static uint32_t c2acc[8];
#define C2T(i, stmt)                    \
    do {                                \
        const uint32_t _c2t0 = c2clk(); \
        stmt;                           \
        c2acc[i] += c2clk() - _c2t0;    \
    } while (0)
#define C2INIT()                \
    for (auto& _c2a : c2acc) { \
        _c2a = 0;           \
    }
#define C2DUMP()                                 \
    do {                                         \
        DeviceTimestampedData("c2_0", c2acc[0]); \
        DeviceTimestampedData("c2_1", c2acc[1]); \
        DeviceTimestampedData("c2_2", c2acc[2]); \
        DeviceTimestampedData("c2_3", c2acc[3]); \
        DeviceTimestampedData("c2_4", c2acc[4]); \
        DeviceTimestampedData("c2_5", c2acc[5]); \
        DeviceTimestampedData("c2_6", c2acc[6]); \
        DeviceTimestampedData("c2_7", c2acc[7]); \
    } while (0)
#else
#define C2T(i, stmt) \
    do {             \
        stmt;        \
    } while (0)
#define C2DUMP()
#define C2INIT()
#endif
