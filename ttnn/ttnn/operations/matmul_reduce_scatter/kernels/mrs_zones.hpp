// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Permanent stage zones (device profiler). This checkout has no kernel_lib/perf_instrumentation.hpp, so the alias is
// defined here. They are compiled in only when the host sets MRS_STAGE_ZONES (env MRS_STAGE_ZONES=1 at call time):
// with them on, the op emits ~45 zones per matmul core per call, which overflows the device profiler's per-program
// marker budget in eval/ccl_perf.py's 600-program experiments (only ~380 programs fit). perf_measure.py therefore runs
// without them; a per-stage breakdown run sets MRS_STAGE_ZONES=1.
#pragma once

#include "api/debug/kernel_profiler.hpp"

#ifndef MaybeDeviceZoneScope
#ifdef MRS_STAGE_ZONES
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif
