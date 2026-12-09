// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_move — opt-in profiler zones. The BB-21 zones (plan / copy / every wait) are compiled in
// only when the host sets PROFILE_ZONES (kernel define G6_MOVE_ZONES): each zone costs device
// time of its own, which on a ~300 ns per-core kernel is a visible share of the measurement.

#pragma once

#include "api/debug/kernel_profiler.hpp"

#ifdef G6_MOVE_ZONES
#define G6_ZONE(name) DeviceZoneScopedN(name)
#else
#define G6_ZONE(name)
#endif
