// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/debug/kernel_profiler.hpp"

#ifdef ZONES
#define ZONE(name) DeviceZoneScopedN(name)
#else
#define ZONE(name)
#endif
