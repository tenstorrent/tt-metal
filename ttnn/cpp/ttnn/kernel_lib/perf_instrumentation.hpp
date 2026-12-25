// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Named device-profiler zones at kernel stage boundaries. They compile to nothing unless the device profiler is
// built in (PROFILE_KERNEL); a kernel can also opt out with KERNEL_LIB_NO_PERF_ZONES (e.g. a whole-op timing run that
// must not spend the per-RISC marker budget on stage zones).
#include <api/debug/kernel_profiler.hpp>

#ifndef MaybeDeviceZoneScope
#if defined(KERNEL_LIB_NO_PERF_ZONES)
#define MaybeDeviceZoneScope(name)
#else
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif
#endif
