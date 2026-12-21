// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter: the step schedule every kernel recomputes (host twin: _step_cols / _tiles_before in
// matmul_reduce_scatter_program_descriptor.py).
//
// A step's frame holds B output columns: frame col f < H is col f of the East piece's owner block, f >= H col f of
// the West piece's owner block. Frame col f of step t is computed by column-worker (t * B + f) mod WN, so worker w
// owns cols r, r + WN, r + 2 WN, ... < B with r = (w - t * B) mod WN; at step t + 1 the same cols belong to worker
// w + (B mod WN). Each worker stores its block column-major (MC tiles per column): the East run is the first
// MC * e tiles, the West run the rest.
//
// Balanced extra columns (MRS_SPLIT_K > 0, host: _split_plan): B = q WN + x, so the x workers r < x hold one more
// column (frame col q WN + r, always West) than the rest. Its rows are split: rows [0, LO) stay on worker r, rows
// [LO, MC) go to worker r + K (K >= x: not itself an extra-column worker; the host picks K so that no worker collects
// more than its share over the call). A split column is a "half column" (hn rows from row h0, frame col hf), stored
// after the worker's whole columns, at the end of its West run. The tile set of a step block depends on r alone, so a
// relay still lands on the next column-worker with the same tiles in the same order.

#pragma once

#include <cstdint>

// Stage zones (kernel_lib/perf_instrumentation.hpp is not in this checkout). They are compiled in only when the host
// passes MRS_ZONES (env TT_MRS_ZONES=1): the CCL perf protocol reads 600 programs per profiler dump, and the per-step
// zones overflow its marker buffer.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif
// Accumulating zones for waits inside hot loops (one total per kernel run, no marker per iteration): two slots per
// RISC (kernel_profiler SUM_COUNT). Compiled in with MRS_ZONES and recorded only when the build has
// TT_METAL_PROFILER_SUM=1. Each needs its own block scope.
#if defined(MRS_ZONES)
#define MrsZoneSum1(name) DeviceZoneScopedSumN1(name)
#define MrsZoneSum2(name) DeviceZoneScopedSumN2(name)
#else
#define MrsZoneSum1(name)
#define MrsZoneSum2(name)
#endif
// Breakdown ablations (env TT_MRS_ABLATE=<list>, host defines MRS_ABLATE_<X>): stub one stage's payload and keep all of
// its synchronization (CB handshakes, barriers, semaphores, packet and trip counts). Output is wrong by design.
#if defined(MRS_ABLATE_WREAD)
constexpr bool MRS_DO_WREAD = false;
#else
constexpr bool MRS_DO_WREAD = true;
#endif
#if defined(MRS_ABLATE_WMC)
constexpr bool MRS_DO_WMC = false;
#else
constexpr bool MRS_DO_WMC = true;
#endif
#if defined(MRS_ABLATE_AREAD)
constexpr bool MRS_DO_AREAD = false;
#else
constexpr bool MRS_DO_AREAD = true;
#endif
#if defined(MRS_ABLATE_AMC)
constexpr bool MRS_DO_AMC = false;
#else
constexpr bool MRS_DO_AMC = true;
#endif
#if defined(MRS_ABLATE_GATHER)
constexpr bool MRS_DO_GATHER = false;
#else
constexpr bool MRS_DO_GATHER = true;
#endif
#if defined(MRS_ABLATE_SEND)
constexpr bool MRS_DO_SEND = false;
#else
constexpr bool MRS_DO_SEND = true;
#endif
#if defined(MRS_ABLATE_OUT)
constexpr bool MRS_DO_OUT = false;
#else
constexpr bool MRS_DO_OUT = true;
#endif
constexpr uint32_t MRS_STUB_MCAST_BYTES = 64;  // a stubbed multicast still sends this much (keeps its handshake)

// cb_stage on the port cores is a ring the gather and the sender index themselves (runs packed back to back, a batch
// of runs may cross the end): a push / pop of n pages from ring position pos may cross the CB end. That only moves the
// CB's own wr / rd pointer past its limit, which neither kernel reads; but the dev build's ASSERT in cb_push_back /
// cb_pop_front halts the core on it. Dev builds (asserts on) split such a push / pop at the end; release builds keep
// the single call (identical to the op).

namespace mrs {

#ifndef MRS_SPLIT_K
#define MRS_SPLIT_K 0  // 0: whole columns only
#endif
#ifndef MRS_SPLIT_LO
#define MRS_SPLIT_LO 0  // rows of a split column its owner keeps
#endif
#ifndef MRS_SPLIT_HI
#define MRS_SPLIT_HI 0  // rows that move to worker r + K
#endif

// The split is compile-time: without it (MRS_SPLIT_K = 0) every helper below reduces to the whole-column schedule.
constexpr bool SPLIT = MRS_SPLIT_K > 0;

struct StepCols {
    uint32_t r;   // first frame col
    uint32_t n;   // whole cols this step (MC tiles each): frame cols r + j WN, j < n
    uint32_t e;   // of them East (f < H)
    uint32_t hn;  // rows of the half column (0: none); West, stored after the whole cols
    uint32_t h0;  // its first row
    uint32_t hf;  // its frame col
};

inline StepCols step_cols(uint32_t w, uint32_t t, uint32_t B, uint32_t H, uint32_t WN) {
    const uint32_t shift = (t * B) % WN;
    const uint32_t r = (w + WN - shift) % WN;
    const uint32_t n = r < B ? (B - r + WN - 1) / WN : 0;
    const uint32_t e = r < H ? (H - r + WN - 1) / WN : 0;
    StepCols sc{r, n, e, 0, 0, 0};
    if constexpr (MRS_SPLIT_K > 0) {
        const uint32_t q = B / WN;
        const uint32_t x = B % WN;
        if (r < x) {  // the owner of extra col q WN + r keeps its rows [0, LO)
            sc.n = n - 1;
            sc.hn = MRS_SPLIT_LO;
            sc.h0 = 0;
            sc.hf = q * WN + r;
        } else if (r >= MRS_SPLIT_K && r - MRS_SPLIT_K < x) {  // the helper of extra col q WN + r - K: rows [LO, MC)
            sc.hn = MRS_SPLIT_HI;
            sc.h0 = MRS_SPLIT_LO;
            sc.hf = q * WN + r - MRS_SPLIT_K;
        }
    }
    return sc;
}

// Tiles of a step block (whole columns, then the half column).
inline uint32_t tiles_of(const StepCols& sc, uint32_t MC) {
    if constexpr (SPLIT) {
        return MC * sc.n + sc.hn;
    } else {
        return MC * sc.n;
    }
}

// W columns of a step (the half column needs its W column too): window position j < n is whole col j, j == n the half.
inline uint32_t wcols_of(const StepCols& sc) {
    if constexpr (SPLIT) {
        return sc.n + (sc.hn ? 1 : 0);
    } else {
        return sc.n;
    }
}

inline uint32_t frame_col(const StepCols& sc, uint32_t j, uint32_t WN) {
    if constexpr (SPLIT) {
        return j < sc.n ? sc.r + j * WN : sc.hf;
    } else {
        return sc.r + j * WN;
    }
}

// Tiles worker w produced before step t: its send slot t (and, on the next worker of the next chip, landing slot
// t + 1) starts there.
inline uint32_t tiles_before(uint32_t w, uint32_t t, uint32_t B, uint32_t H, uint32_t WN, uint32_t MC) {
    uint32_t sum = 0;
    for (uint32_t u = 0; u < t; ++u) {
        sum += tiles_of(step_cols(w, u, B, H, WN), MC);
    }
    return sum;
}

// The run of worker w's step-t block that travels in direction d (0 East, 1 West): [first, first + count) tiles.
struct Run {
    uint32_t first;
    uint32_t count;
};

inline Run run_of(const StepCols& sc, uint32_t d, uint32_t MC) {
    return d == 0 ? Run{0, MC * sc.e} : Run{MC * sc.e, tiles_of(sc, MC) - MC * sc.e};  // the half column is West
}

#if defined(LIGHTWEIGHT_KERNEL_ASSERTS) || (defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT))
constexpr bool RING_SPLIT = true;
#else
constexpr bool RING_SPLIT = false;
#endif

}  // namespace mrs
