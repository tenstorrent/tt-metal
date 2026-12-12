// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Profiler zones of the OpenVDN statistics, alpha and solve kernels: compiled in only with VDN_ZONES defined
// (kernels_openvdn._zone_defines, OPENVDN_KERNEL_ZONES=1). Zones inside loops fill the streaming profiler's buffers
// faster than the host drains them and stall the kernel, so without the define the per-op times are the kernels' own.

#pragma once

#ifdef VDN_ZONES
#include "api/debug/kernel_profiler.hpp"
#define VDN_ZONE(name) DeviceZoneScopedN(name)
#else
#define VDN_ZONE(name)
#endif
