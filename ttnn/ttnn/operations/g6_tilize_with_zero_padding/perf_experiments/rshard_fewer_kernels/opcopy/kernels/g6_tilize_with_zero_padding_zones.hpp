// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Permanent per-stage device-zone instrumentation of g6_tilize_with_zero_padding (Perf 1).
// MaybeDeviceZoneScope("<stage>") is DeviceZoneScopedN when the kernel is built with the define
// G6_DEVICE_ZONES (the descriptor adds it when the env var G6_DEVICE_ZONES=1 is set at build time) and
// nothing otherwise. This checkout has no ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp; this is the
// op-local stand-in with the same name. It is gated by its own define, not only by the profiler, because
// a zone costs ~51 cycles per run per RISC, which is a measurable share of a 0.5-2 us R-shard kernel:
// a plain profiled run (the op-vs-stock timing) must not pay for it. NEVER remove the zone sites.
#pragma once

#if defined(G6_DEVICE_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
