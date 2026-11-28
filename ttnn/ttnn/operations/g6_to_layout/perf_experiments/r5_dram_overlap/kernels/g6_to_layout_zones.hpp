// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/debug/kernel_profiler.hpp"

// Stage zones of every g6_to_layout kernel, compiled in only when the host defines G6_STAGE_ZONES
// (G6_TO_LAYOUT_STAGE_ZONES=1 in the host's environment, see the program descriptor).
// The op's device time of record is taken from a profiler build, where each compiled-in zone costs
// ~51 cycles on its RISC (~40 on a TRISC); on a one-block core those zones are on the critical path,
// and stock to_layout carries none. Keep every stage boundary marked with these macros: a breakdown
// run turns them on without editing a kernel.

#if defined(G6_STAGE_ZONES)
#define G6_ZONE(name) DeviceZoneScopedN(name)
#define G6_ZONE_SUM1(name) DeviceZoneScopedSumN1(name)
#define G6_ZONE_SUM2(name) DeviceZoneScopedSumN2(name)
#else
#define G6_ZONE(name)
#define G6_ZONE_SUM1(name)
#define G6_ZONE_SUM2(name)
#endif
