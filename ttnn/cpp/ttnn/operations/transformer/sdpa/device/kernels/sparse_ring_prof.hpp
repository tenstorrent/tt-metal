// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DEV ONLY (stage 9 kern-wsdpa): per-RISC cycle accumulators of sparse_ring_sdpa, emitted once per kernel as device
// profiler timestamped data ("SRP<i>", data = cycles or a count). On with the SPARSE_RING_PROF define (the factory sets
// it from TT_SPARSE_RING_PROF=1); off, every macro is empty.
#pragma once

#include <cstdint>

// DEV ONLY timing ablations (outputs wrong): 1 no Q@K^T matmuls, 2 no exp, 4 no P@V matmuls, 8 no row-sum matmuls,
// 16 no S1 score packs, 32 no S5 packs. From TT_SPARSE_RING_ABLATE.
#ifndef SRP_SCAN_OLD
#define SRP_SCAN_OLD 0
#endif
inline uint32_t sr_prof_pass = 0;  // DEV: the compute kernel's current pass

#ifndef SRP_ABLATE
#define SRP_ABLATE 0
#endif

#if defined(SPARSE_RING_PROF)
#include "api/debug/kernel_profiler.hpp"

namespace sr_prof {
constexpr uint32_t kSlots = 16;
inline uint32_t acc[kSlots];
inline uint32_t t0[kSlots];
inline __attribute__((always_inline)) uint32_t now() {
    return reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)[0];
}
}  // namespace sr_prof

#define SRP_INIT()                                   \
    do {                                             \
        for (uint32_t i_ = 0; i_ < sr_prof::kSlots; ++i_) { \
            sr_prof::acc[i_] = 0;                    \
        }                                            \
    } while (0)
#define SRP_BEGIN(i) (sr_prof::t0[i] = sr_prof::now())
#define SRP_END(i) (sr_prof::acc[i] += sr_prof::now() - sr_prof::t0[i])
#define SRP_ADD(i, v) (sr_prof::acc[i] += static_cast<uint32_t>(v))
#define SRP_EMIT()                                      \
    do {                                                \
        DeviceTimestampedData("SRP0", sr_prof::acc[0]);   \
        DeviceTimestampedData("SRP1", sr_prof::acc[1]);   \
        DeviceTimestampedData("SRP2", sr_prof::acc[2]);   \
        DeviceTimestampedData("SRP3", sr_prof::acc[3]);   \
        DeviceTimestampedData("SRP4", sr_prof::acc[4]);   \
        DeviceTimestampedData("SRP5", sr_prof::acc[5]);   \
        DeviceTimestampedData("SRP6", sr_prof::acc[6]);   \
        DeviceTimestampedData("SRP7", sr_prof::acc[7]);   \
        DeviceTimestampedData("SRP8", sr_prof::acc[8]);   \
        DeviceTimestampedData("SRP9", sr_prof::acc[9]);   \
        DeviceTimestampedData("SRP10", sr_prof::acc[10]); \
        DeviceTimestampedData("SRP11", sr_prof::acc[11]); \
        DeviceTimestampedData("SRP12", sr_prof::acc[12]); \
        DeviceTimestampedData("SRP13", sr_prof::acc[13]); \
        DeviceTimestampedData("SRP14", sr_prof::acc[14]); \
        DeviceTimestampedData("SRP15", sr_prof::acc[15]); \
    } while (0)
#else
#define SRP_INIT() ((void)0)
#define SRP_BEGIN(i) ((void)0)
#define SRP_END(i) ((void)0)
#define SRP_ADD(i, v) ((void)0)
#define SRP_EMIT() ((void)0)
#endif
