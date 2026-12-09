// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// K3 (D-599): build-flagged device-profiler zones.  Without -DTK2_PROF every TK2_ZONE(...) expands to NOTHING (the
// kernels preprocess to the same text as without this header); with it (and TT_METAL_DEVICE_PROFILER=1 at run time)
// each zone is a DeviceZoneScopedN.  Zones: reader RD_TOTAL / RD_WAIT / RD_READ, compute CP_TOTAL / CP_WAIT.
#pragma once
#ifdef TK2_PROF
#include "api/debug/kernel_profiler.hpp"
#define TK2_ZONE(name) DeviceZoneScopedN(name)
#else
#define TK2_ZONE(name)
#endif
