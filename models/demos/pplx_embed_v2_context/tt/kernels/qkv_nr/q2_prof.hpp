// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// RISC-side cycle accumulators for the 2D qkv_nr kernels (define Q2_PROF: qkv_nr.py PPLX_QKVNR_PROF=1,
// profiler builds only; the gdnconv conv2_prof.hpp pattern). Q2S(v) starts a stopwatch, Q2A(i, v) adds its cycles to
// slot i; Q2DUMP() emits every slot once at kernel end as DeviceTimestampedData ("q2_<i>"), parsed by
// a probe script Off: nothing.
#pragma once
#include <cstdint>
#ifdef Q2_PROF
#include "api/debug/kernel_profiler.hpp"
inline uint32_t q2clk() { return reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)[0]; }
static uint32_t q2acc[8];
#define Q2S(v) const uint32_t v = q2clk()
#define Q2A(i, v) q2acc[i] += q2clk() - (v)
#define Q2INIT()               \
    for (auto& _q2a : q2acc) { \
        _q2a = 0;              \
    }
#define Q2DUMP()                                 \
    do {                                         \
        DeviceTimestampedData("q2_0", q2acc[0]); \
        DeviceTimestampedData("q2_1", q2acc[1]); \
        DeviceTimestampedData("q2_2", q2acc[2]); \
        DeviceTimestampedData("q2_3", q2acc[3]); \
        DeviceTimestampedData("q2_4", q2acc[4]); \
        DeviceTimestampedData("q2_5", q2acc[5]); \
        DeviceTimestampedData("q2_6", q2acc[6]); \
        DeviceTimestampedData("q2_7", q2acc[7]); \
    } while (0)
#else
#define Q2S(v) [[maybe_unused]] constexpr uint32_t v = 0
#define Q2A(i, v) \
    do {          \
    } while (0)
#define Q2INIT()
#define Q2DUMP()
#endif
