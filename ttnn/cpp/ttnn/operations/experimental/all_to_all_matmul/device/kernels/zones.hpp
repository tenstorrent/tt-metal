// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Per-stage device zones of the all_to_all_matmul kernels: free without the device profiler (DeviceZoneScopedN expands
// to nothing without PROFILE_KERNEL). Never put one in a per-tile loop: the per-RISC marker budget runs out silently.
#include "api/debug/kernel_profiler.hpp"

#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif
