// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Named device-profiler zones at kernel stage boundaries. With the device profiler off the zone macro compiles to
// nothing, so the zones stay in production kernels.
#include <api/debug/kernel_profiler.hpp>

#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif
