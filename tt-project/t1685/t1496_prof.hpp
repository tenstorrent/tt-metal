// Task 1685 copy of task 1496's header: per-phase cycle sums for the dense ring joint SDPA kernels.
// Active only in a streaming-profiler build (PROFILE_KERNEL and PROFILE_STREAMING) of a kernel whose source
// starts with "#define T1496_KEEP 1" and whose define map has SDPA_MIN_BLOCKED_PACK_TILES >= 4096 (the marked
// arm); in every other build the four macros are empty.
//
// "Lap" style: one wall clock read per mark.
//   T1496_START()    zero the sums, store the clock.
//   T1496_LAP(slot)  sum[slot] += now - last; last = now.
//   T1496_LAPS(slot) compute kernels: wait for this thread's own issued Tensix instructions, then LAP.
//                    (data movement kernels: same as LAP.)
//   T1496_EMIT()     final lap into slot 0, then four DeviceTimestampedData rows T1496A..T1496D. Row g packs
//                    slots 3g, 3g+1, 3g+2 in units of 64 cycles, 21 bits each, at bits 0, 21, 42.
//                    A field that would not fit reads 0x1FFFFF (2^27 cycles), never a wrapped value.
#pragma once

#include <stdint.h>

// Task 1685: the marks are on only when SDPA_MIN_BLOCKED_PACK_TILES is 4096 or more (marked arm: 4098). The kernel
// uses the value % 4096 as its pack threshold (compute_streaming.hpp line 42 of the private root), so 4098 packs
// like 2. Any value under 4096 (2, 64, 8) and any program without the define builds with no marks, from one root.
#if defined(PROFILE_KERNEL) && defined(PROFILE_STREAMING) && defined(T1496_KEEP) && !defined(DISPATCH_KERNEL) && \
    (defined(SDPA_MIN_BLOCKED_PACK_TILES) && (SDPA_MIN_BLOCKED_PACK_TILES >= 4096))

#include "api/debug/kernel_profiler.hpp"
#if defined(COMPILE_FOR_TRISC)
#include "ckernel.h"
#endif

namespace t1496 {

constexpr uint32_t SLOTS = 12;
inline uint32_t sum[SLOTS];
inline uint32_t last;

inline __attribute__((always_inline)) uint32_t now() {
    // Same register the profiler header reads; low 32 bits only.
    return reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)[0];
}

__attribute__((noinline)) inline void start() {
    for (uint32_t i = 0; i < SLOTS; i++) {
        sum[i] = 0;
    }
    last = now();
}

__attribute__((noinline)) inline void lap(uint32_t slot) {
    const uint32_t t = now();
    sum[slot] += t - last;
    last = t;
}

__attribute__((noinline)) inline void laps(uint32_t slot) {
#if defined(COMPILE_FOR_TRISC)
    ckernel::tensix_sync();
#endif
    lap(slot);
}

inline uint32_t field(uint32_t cycles) {
    const uint32_t f = cycles >> 6;
    return f > 0x1FFFFF ? 0x1FFFFF : f;
}

// One row a pass of a loop the compiler may not unroll, each through the profiler's one out-of-line
// time_stamped_data: the first version called DeviceTimestampedData four times with the packing inlined, 1,600 B
// a kernel, and the SDPA program no longer fitted the 70,688 B kernel config buffer (blx04 job 081).
__attribute__((noinline, optimize("Os"))) inline void emit() {
    laps(0);
    TT_EVENT_DESCRIPTOR_DEFINE_ID(id_a, "T1496A");
    TT_EVENT_DESCRIPTOR_DEFINE_ID(id_b, "T1496B");
    TT_EVENT_DESCRIPTOR_DEFINE_ID(id_c, "T1496C");
    TT_EVENT_DESCRIPTOR_DEFINE_ID(id_d, "T1496D");
    static const uint32_t ids[4] = {id_a, id_b, id_c, id_d};
    const uint32_t* s = sum;
    for (uint32_t g = 0; g < 4; g++, s += 3) {
        const uint32_t f0 = field(s[0]);
        const uint32_t f1 = field(s[1]);
        const uint32_t f2 = field(s[2]);
        // f0 | f1 << 21 | f2 << 42, built from 32-bit halves.
        kernel_profiler::time_stamped_data(
            ids[g], (static_cast<uint64_t>((f1 >> 11) | (f2 << 10)) << 32) | (f0 | (f1 << 21)));
    }
}

}  // namespace t1496

#define T1496_START() t1496::start()
#define T1496_LAP(slot) t1496::lap(slot)
#define T1496_LAPS(slot) t1496::laps(slot)
#define T1496_EMIT() t1496::emit()

#else

#define T1496_START()
#define T1496_LAP(slot)
#define T1496_LAPS(slot)
#define T1496_EMIT()

#endif
