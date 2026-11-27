// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// perf_experiments/final_drain tooling: zone switches for the bench only.
//   FD_QUIET (define): compile out the reader's / line stream's per-K-delivery zones, so the NCRISC stays under the
//   profiler's marker cap and the last block's tail zones (rd_tail_batch / rd_tail_write) survive.
//   FD_ZONES (define): the extra tail zones (rd_tail_batch); absent = compiled out (the timing baseline).
#pragma once
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#ifdef FD_QUIET
#define FdQuietZone(name)
#else
#define FdQuietZone(name) MaybeDeviceZoneScope(name)
#endif
#ifdef FD_ZONES
#define FdZone(name) MaybeDeviceZoneScope(name)
#else
#define FdZone(name)
#endif
