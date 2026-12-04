// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_embedding stage zones (PERMANENT instrumentation, opt-in per build).
//
// G6_ZONE("name") opens a DeviceZoneScopedN for the enclosing scope when the program is built
// with the define G6_EMBEDDING_ZONES (host: environment G6_EMBEDDING_ZONES=1, see
// g6_embedding_program_descriptor.py); otherwise it is empty. Why opt-in and not always on:
// a scoped zone costs 40..60 cycles per execution even in a profiled run that does not read
// it, and the one-unit cells of this op (2..4 us kernels, one zone chain of 5..8 zones on the
// critical path) measured ~100..150 ns slower than an un-instrumented build under the profiler
// (Perf 1, changelog.md). The zone placement below is the op's stage map; keep it.
#pragma once

#if defined(G6_EMBEDDING_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define G6_ZONE(name) DeviceZoneScopedN(name)
#else
#define G6_ZONE(name)
#endif
