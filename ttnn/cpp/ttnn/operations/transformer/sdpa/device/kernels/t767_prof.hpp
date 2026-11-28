// FastH3 t840 profiling only (never pushed; t767's header with a 16-entry timeline): time sums and a
// per-ring-iteration timeline in the DRAM device
// profiler buffer. One "T767" data entry per slot: data = slot << 56 | count << 32 | cycles. Timeline slots hold
// cycles since this RISC's kernel start. Active only on DM RISCs and TRISC UNPACK of a PROFILE_KERNEL build.
#pragma once
#include <stdint.h>

#if defined(PROFILE_KERNEL) && !defined(PROFILE_STREAMING) && !defined(DISPATCH_KERNEL) && \
    (!defined(COMPILE_FOR_TRISC) || defined(TRISC_UNPACK))
#define T767_ON 1
#include "api/debug/kernel_profiler.hpp"
namespace t767 {
constexpr uint32_t SLOTS = 56;           // 0-15 and 34-49: timeline; 16-33 and 50-55: sums
constexpr uint32_t WORDS_PER_ENTRY = 4;  // marker (2) + data high + data low
inline volatile tt_l1_ptr uint32_t* acc = nullptr;
inline uint32_t t_start = 0;
inline uint32_t seq[2] = {0, 0};
// t912: the slots of the next step's K/Q wait (T767_KQ): 50 on the first step of the call's first ring iteration,
// 52 on the first step of a later one, 54 on every other step; +0 K wait, +1 Q wait. The scratch reserve before
// them is not a part: it runs on the PACK thread only, and these marks on UNPACK.
inline uint32_t kq_base = 54;
inline __attribute__((always_inline)) uint32_t now() {
    return reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)[0];
}
__attribute__((noinline)) void emit(uint64_t data) { DeviceTimestampedData("T767", data); }
__attribute__((noinline)) void init() {
    using namespace kernel_profiler;
    acc = nullptr;
    seq[0] = 0;
    seq[1] = 0;
    kq_base = 54;
    t_start = now();
    if (wIndex + SLOTS * WORDS_PER_ENTRY + 16 * WORDS_PER_ENTRY >= PROFILER_L1_VECTOR_SIZE - stackSize) {
        return;
    }
    volatile tt_l1_ptr uint32_t* first = &profiler_data_buffer[myRiscID].data[wIndex + PROFILER_L1_MARKER_UINT32_SIZE];
    for (uint32_t s = 0; s < SLOTS; s++) {
        emit(static_cast<uint64_t>(s) << 56);
    }
    acc = first;
}
__attribute__((noinline)) void add(uint32_t slot, uint32_t t0) {
    const uint32_t dt = now() - t0;
    if (acc != nullptr) {
        volatile tt_l1_ptr uint32_t* e = acc + slot * WORDS_PER_ENTRY;
        e[0] = e[0] + 1;
        e[1] = e[1] + dt;
    }
}
// Timeline: the which-th event of its kind (0: iteration start, 1: iteration end), at most 16 each
// (events 0-7 in slots kind*8+i, events 8-15 in slots 34+kind*8+(i-8)).
__attribute__((noinline)) void mark(uint32_t kind) {
    const uint32_t i = seq[kind]++;
    if (kind == 0) {
        kq_base = i == 0 ? 50 : 52;
    }
    if (acc != nullptr && i < 16) {
        volatile tt_l1_ptr uint32_t* e = acc + (i < 8 ? kind * 8 + i : 26 + kind * 8 + i) * WORDS_PER_ENTRY;
        e[0] = e[0] + 1;
        e[1] = now() - t_start;
    }
}
// Which kernel this is (slot 33's cycles field), so a reducer can tell the kernels of a core apart.
__attribute__((noinline)) void ident(uint32_t id) {
    if (acc != nullptr) {
        acc[33 * WORDS_PER_ENTRY + 1] = id;
    }
}
}  // namespace t767
#define T767_INIT() t767::init()
#define T767_ID(id) t767::ident(id)
#define T767_T0(tag) const uint32_t t767_t0_##tag = t767::now()
#define T767_ADD(slot, tag) t767::add(slot, t767_t0_##tag)
#define T767_KQ(part, tag) t767::add(t767::kq_base + (part), t767_t0_##tag)
#define T767_KQ_END() t767::kq_base = 54
#define T767_MARK(kind) t767::mark(kind)
#define T767_SYNC() ckernel::tensix_sync()
#else
#define T767_INIT()
#define T767_ID(id)
#define T767_T0(tag)
#define T767_ADD(slot, tag)
#define T767_KQ(part, tag)
#define T767_KQ_END()
#define T767_MARK(kind)
#define T767_SYNC()
#endif
