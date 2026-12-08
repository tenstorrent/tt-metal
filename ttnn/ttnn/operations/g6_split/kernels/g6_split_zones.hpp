// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split — per-stage device zones (PERMANENT instrumentation, Perf 1).
//
// G6_ZONE("<stage>") opens a DeviceZoneScopedN for the rest of the enclosing scope, but only
// when the host compiled the kernel with G6_SPLIT_ZONES (env var G6_SPLIT_ZONES=1, see
// g6_split_program_descriptor.py). A zone costs ~51 cycles; this op's small forms run in
// ~600 ns, so the zones are off by default and the bench (which always runs under the
// profiler) measures the zone-free kernel. Without the profiler the macro is empty anyway.
// (ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp / MaybeDeviceZoneScope does not exist
// on this checkout.)

#pragma once

#if defined(G6_SPLIT_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define G6_ZONE(name) DeviceZoneScopedN(name)
#else
#define G6_ZONE(name)
#endif
