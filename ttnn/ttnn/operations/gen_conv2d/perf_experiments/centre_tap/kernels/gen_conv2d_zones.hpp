// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Per-stage device profiler zones: MaybeDeviceZoneScope("<stage>") times the enclosing block.
// Compiles to nothing without the device profiler (no PROFILE_KERNEL).
#pragma once

#include "api/debug/kernel_profiler.hpp"

#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif
