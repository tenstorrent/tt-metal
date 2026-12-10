// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_repeat stage zones, compiled only on request (Perf 2, operator candidate 1).
//
// GEN_REPEAT_ZONE("<stage>") is a DeviceZoneScopedN zone when the host descriptor sets the define
// GEN_REPEAT_STAGE_ZONES (env GEN_REPEAT_STAGE_ZONES=1 at import, or the STAGE_ZONES knob of
// gen_repeat_program_descriptor.py; it is part of the plan / program cache key) and nothing otherwise.
// Why: every number of record is a profiled run, and with the profiler on each zone costs ~51 cycles
// a run; the per-block zones of the page reader and writer cost ~0.15 us a call on the tiny cases
// (measured r10 1.034 -> 0.89, r11 0.985 -> 0.84, r0 1.996 -> 1.82 us). Turn them on for a breakdown.
// The zones are PERMANENT instrumentation: keep every GEN_REPEAT_ZONE in the source.
#pragma once

#if defined(GEN_REPEAT_STAGE_ZONES)
#define GEN_REPEAT_ZONE(name) DeviceZoneScopedN(name)
#else
#define GEN_REPEAT_ZONE(name)
#endif
