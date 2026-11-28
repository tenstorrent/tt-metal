// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/debug/kernel_profiler.hpp"

// Stage zones of every g6_to_layout kernel. They are compiled in only when the host defines
// G6_STAGE_ZONES (environment G6_TO_LAYOUT_STAGE_ZONES=1 at import of the program descriptor).
// Device kernel time of record is read from a profiler build, where each zone execution costs ~51
// cycles on a data-movement RISC (~40 on a TRISC) inside the timed span; a one-block launch runs ~5
// of them on its writer, more than the whole margin of the small cells. Breakdown runs set the
// define; timed runs leave it unset, so a stage zone costs nothing in either a profiler build or a
// production build.
//   MaybeDeviceZoneScope(name)      DeviceZoneScopedN
//   MaybeDeviceZoneScopeSum1(name)  DeviceZoneScopedSumN1 (needs TT_METAL_PROFILER_SUM=1 to record)
//   MaybeDeviceZoneScopeSum2(name)  DeviceZoneScopedSumN2
#if defined(G6_STAGE_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#define MaybeDeviceZoneScopeSum1(name) DeviceZoneScopedSumN1(name)
#define MaybeDeviceZoneScopeSum2(name) DeviceZoneScopedSumN2(name)
#else
#define MaybeDeviceZoneScope(name) (void(sizeof(name)))
#define MaybeDeviceZoneScopeSum1(name) (void(sizeof(name)))
#define MaybeDeviceZoneScopeSum2(name) (void(sizeof(name)))
#endif
