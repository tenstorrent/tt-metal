// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Permanent per-stage device-zone instrumentation for kernels.
//
//     {
//         MaybeDeviceZoneScope("reader_issue");
//         ... the stage ...
//     }   // the zone ends at the closing brace (RAII)
//
// MaybeDeviceZoneScope(name) is a direct alias of DeviceZoneScopedN(name). It records a start/end marker pair
// into the device profiler buffer when the kernel is built with the device profiler (PROFILE_KERNEL), and compiles
// to nothing otherwise — so a kernel keeps its zones forever at zero cost to the production binary.
//
// Durability contract: zones placed with this macro are PERMANENT observability. Perf work extends them to every
// new path; nobody removes them to "clean up" a kernel.
//
// What a zone measures (read .claude/references/device-zone-scope-attribution.md before placing one):
//   * whatever runs inside the braces, waits included — a zone around a helper call also times the helper's
//     internal cb_wait_front / cb_reserve_back. Zone waits separately from work.
//   * on a compute kernel the same zone is recorded once per TRISC (unpack / math / pack), three different numbers;
//     only unpack can block on cb_wait_front and only pack on cb_reserve_back.
//   * the budget is ~125 zone EXECUTIONS per RISC per dispatch (250 markers); past it zones silently vanish.
//     Keep zones out of per-tile loops on paths that can run many tiles per core.
//
// Dataflow kernels already get the profiler through dataflow_api.h; compute kernels need this include.

#include "api/debug/kernel_profiler.hpp"

// -DPERF_ZONES_OFF compiles every zone out even in a profiler build: whole-op device time without the markers' own
// cost (each marker is a timestamp store; on paths with per-tile zones that adds up), for before/after comparisons.
#ifndef MaybeDeviceZoneScope
#if defined(PERF_ZONES_OFF)
#define MaybeDeviceZoneScope(name)
#else
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif
#endif
