// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Diagnostic phase timers (deepseek_v41_flash_d_p IZ.1): per-phase wall-clock cycle sums a RISC, emitted once at the
// kernel's end as device-profiler timestamped data ("IZ-<phase>", the summed cycles), so a call of ~1000 score tiles a
// core costs ~20 profiler markers instead of overflowing the 125-zone L1 buffer. Compiled only when the factory adds
// INDEXER_SCORE_ZONES (env DS41_INDEXER_SCORE_ZONES=1, diagnostic) AND the device profiler is on (PROFILE_KERNEL):
// the default program has no timer code. Each TRISC times the same scopes from its own side (unpack / math / pack), so
// a phase's time on a thread includes that thread's waits on the others.

#include <cstdint>

#if defined(INDEXER_SCORE_ZONES) && defined(PROFILE_KERNEL)
#define IZ_ON 1
#include "api/debug/kernel_profiler.hpp"  // DeviceTimestampedData (compute kernels see it only after their body)
namespace iz {
enum Phase : uint32_t {
    // compute
    MmCfg = 0,  // set_matmul_mode (reconfig srcA/srcB/pack, matmul init, pack relu on)
    Mm,         // the qk matmul DEST passes (acquire, 4 dim-tile matmul_blocks, commit)
    Relu,       // the relu pack of each pass (wait, HP out-of-order packs into cb_qk, release)
    MulCfg,     // cb_w wait + set_mul_mode_custom (pack relu off, reconfig, bcast-mul init)
    Mul,        // the gate MAC phase (cb_qk wait, 32 head MACs into DEST, acc pack, pop)
    Mask,       // srcA reconfig + causal mask stamps
    Bmax,       // block maxima (main's block_max_output) / IL.1 transpose to bf16 tiles
    Until,      // untilize of the unit's accumulator strip
    KWait,      // k.wait_front at each unit (the reader's keys)
    QWait,      // q.wait_front a row (resident: first band only)
    Loop,       // the whole group / band loop
    Units,      // count: work units with keys (not cycles)
    // reader
    RGate,    // ring all-gather arrival gate (sender / no-mcast roles)
    RKRes,    // cb_k reserve_back (compute has not freed the slot)
    RKRead,   // own DRAM read of a k chunk + read barrier
    RMSendW,  // mcast sender: wait for every receiver ready
    RMSend,   // mcast sender: the multicast write + valid relay + flush
    RMRecv,   // mcast receiver: ready signal + wait for the data
    RStart,   // fused ring receiver set-up (waits for the all-gather's start signal)
    RLoop,    // the reader's whole schedule loop (run())
    // writer
    WStrip,  // a whole strip (wait for compute + epilogue + 32 row writes + flush)
    WWrite,  // the 32 row writes + flush of a strip
    Count
};
inline uint32_t sums[Count];
inline __attribute__((always_inline)) uint32_t clk() {
    return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}
inline void init() {
    for (uint32_t i = 0; i < Count; ++i) {
        sums[i] = 0;
    }
}
struct Scope {
    uint32_t id, t0;
    inline __attribute__((always_inline)) explicit Scope(uint32_t i) : id(i), t0(clk()) {}
    inline __attribute__((always_inline)) ~Scope() { sums[id] += clk() - t0; }
};
}  // namespace iz
#define IZ_CAT2(a, b) a##b
#define IZ_CAT(a, b) IZ_CAT2(a, b)
#define IZ_SCOPE(phase) iz::Scope IZ_CAT(iz_scope_, __LINE__)(iz::phase)
#define IZ_COUNT(phase) (iz::sums[iz::phase] += 1)
#define IZ_INIT() iz::init()
#define IZ_EMIT_ONE(phase) DeviceTimestampedData("IZ-" #phase, iz::sums[iz::phase])
#else
#define IZ_SCOPE(phase)
#define IZ_COUNT(phase)
#define IZ_INIT()
#define IZ_EMIT_ONE(phase)
#endif
