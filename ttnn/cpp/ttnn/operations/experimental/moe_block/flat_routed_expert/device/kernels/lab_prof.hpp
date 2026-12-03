// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// LAB (Ergo): wait-time accounting for the flat expert's kernels (SE_LAB_PROF, off by default). LAB_WAIT(acc, stmt)
// runs a blocking call and adds its wall-clock cycles to acc; LAB_REPORT emits acc once into the device profiler log
// (TS_DATA rows, read by models/demos/moe_block/lab_ergo/e4_timeline.py).
#pragma once
#include <cstdint>
#ifdef SE_LAB_PROF
#include "api/debug/kernel_profiler.hpp"
inline uint32_t lab_clk() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
#define LAB_ACC(acc) uint32_t acc = 0
#define LAB_WAIT(acc, stmt)               \
    do {                                  \
        const uint32_t lab_t0_ = lab_clk(); \
        stmt;                             \
        acc += lab_clk() - lab_t0_;       \
    } while (0)
#define LAB_REPORT(name, acc) DeviceTimestampedData(name, static_cast<uint64_t>(acc))
#else
#define LAB_ACC(acc)
#define LAB_WAIT(acc, stmt) stmt
#define LAB_REPORT(name, acc)
#endif
