// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared by the matmul_reduce_scatter kernels: the permanent per-stage profiler zones. This checkout has no
// ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp, so the macro is defined here.
//
// The zones compile in only with the MRS_ZONES define (the host adds it when MRS_PROFILE_ZONES=1): the ccl_perf
// protocol (eval/ccl_perf.py) records 600 programs per profiler read, which leaves room for about 2 zones per RISC
// per program in the profiler's DRAM buffer (DEFAULT_PROFILER_PROGRAM_SUPPORT_COUNT x 6 markers), and this op opens
// up to 20 per RISC. Breakdown runs set MRS_PROFILE_ZONES=1; the protocol measures the same kernels without them.
#pragma once

#include "api/debug/kernel_profiler.hpp"

#ifndef MaybeDeviceZoneScope
#ifdef MRS_ZONES
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif
