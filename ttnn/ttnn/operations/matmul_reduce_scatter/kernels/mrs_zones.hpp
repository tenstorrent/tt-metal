// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage zones for the device profiler (permanent; free when the profiler is off). This checkout has no
// kernel_lib/perf_instrumentation.hpp, so the op carries the same one-line definition.
#pragma once

#include "api/debug/kernel_profiler.hpp"

#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif

// Budget: the device profiler keeps ~6 markers per program per RISC in DRAM (1000-program support x (2 ids + 4
// guaranteed)); every zone costs 2. More than two zones per RISC per call makes eval/ccl_perf.py lose programs over
// an experiment (measured: 8 zones on BRISC -> 552 of 600 programs). So each kernel carries at most two stage zones.
