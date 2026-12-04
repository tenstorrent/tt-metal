// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Stage zones of the g6_concat kernels. They are permanent but compiled only when the host defines
// G6C_DEVICE_ZONES (knob DEVICE_ZONES, env G6_CONCAT_DEVICE_ZONES=1): a zone costs ~50 cycles per
// execution, which on a one-page core is a measurable share of the profiled kernel duration, so the
// default profiled build carries none. Zones are per block, never per page (125 markers per RISC).
#if defined(G6C_DEVICE_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define G6C_ZONE(name) DeviceZoneScopedN(name)
#else
#define G6C_ZONE(name)
#endif
