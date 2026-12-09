// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Permanent per-stage device zones (Perf 1). MaybeDeviceZoneScope(name) is DeviceZoneScopedN(name): a RAII stopwatch
// from the macro to the enclosing block's closing brace, recorded only under the device profiler (PROFILE_KERNEL);
// otherwise it expands to an unevaluated no-op, so the zones cost nothing in a production build.
// DURABILITY: these zones are the op's per-stage observability. Never remove them; extend them to every new path.
// Budget: 250 markers per RISC per program (a zone = 2 markers, counted per execution, silently dropped past the cap),
// so zones sit outside per-tile / per-slab loops except where a loop runs a handful of times per core.
#pragma once

#if __has_include("ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp")
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#endif
#ifndef MaybeDeviceZoneScope
#include "api/debug/kernel_profiler.hpp"
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif
