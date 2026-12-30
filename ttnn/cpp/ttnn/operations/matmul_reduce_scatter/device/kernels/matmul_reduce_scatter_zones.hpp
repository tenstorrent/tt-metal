// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — per-stage device zones (PERMANENT instrumentation, Perf 1).
//
// MaybeDeviceZoneScope(name) times its enclosing block with the device profiler (DeviceZoneScopedN). This op-local
// copy of the kernel_lib perf_instrumentation contract (not present in this tree) adds one gate: the zones exist only
// when the program is built with MRS_ZONES (host env MRS_ZONES=1, matmul_reduce_scatter_program_descriptor.py). The
// eval's CCL perf harness (eval/ccl_perf.py) keeps the device profiler ON to time the op, so an always-on zone would
// add its markers to every timed call; gated, the harness times exactly the uninstrumented kernels.
//
// Zones are per piece / per unit / per phase, never per tile or per window (250 markers per RISC per dispatch; past
// the budget zones vanish silently). Waits are zoned apart from work (`*_wait*` zones), see
// .claude/references/device-zone-scope-attribution.md. Every zone must open its own block: the macro declares names.

#pragma once

#include <cstdint>

#if defined(MRS_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name) ((void)0)
#endif

// Data-movement kernels only: a cycle accumulator for a wait or transfer that repeats per tile / window / packet inside
// one zoned piece or unit (too many executions for a zone of its own). MRS_ACC_EMIT records the sum (cycles) as one
// timestamped datum and clears it. Without MRS_ZONES (and on the compute threads) every macro compiles to nothing.
#if defined(MRS_ZONES) && !defined(COMPILE_FOR_TRISC)
namespace mrs {
struct CycleAcc {
    uint32_t sum = 0, t0 = 0;
    void start() { t0 = get_timestamp_32b(); }
    void stop() { sum += get_timestamp_32b() - t0; }
};
}  // namespace mrs
#define MRS_ACC(var) mrs::CycleAcc var
#define MRS_ACC_START(var) var.start()
#define MRS_ACC_STOP(var) var.stop()
#define MRS_ACC_EMIT(name, var)               \
    do {                                      \
        DeviceTimestampedData(name, var.sum); \
        var.sum = 0;                          \
    } while (0)
#else
#define MRS_ACC(var) static_cast<void>(0)
#define MRS_ACC_START(var) static_cast<void>(0)
#define MRS_ACC_STOP(var) static_cast<void>(0)
#define MRS_ACC_EMIT(name, var) static_cast<void>(0)
#endif
