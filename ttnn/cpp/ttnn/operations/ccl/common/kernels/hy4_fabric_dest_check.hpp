// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A check of the one NoC destination a fabric mux client takes from run-time data.
//
// A client of a mux in program-local L1 does not know the mux's memory map at build time: it polls a program
// semaphore word of the MUX core over the NoC (poll_fabric_mux_l1_base, tt_fabric_mux.hpp), takes the first non-zero
// value as the map's L1 address, adds it to its offsets and from then on writes through the sums (the channel
// buffers, the connection record, the handshake word, the credit register's address). Nothing bounds that value.
// A word that is not the mux's (another program's entry at the same place of the kernel config ring) sends those
// writes anywhere in the mux core's address space, its registers included.
//
// With the check on, every such poll is followed by three tests of the value: 16-byte aligned (an L1 buffer's
// address is), at or above the core's allocatable L1 (the mailbox's core_info.l1_unreserved_start, and never below
// the reserved map's end), below the end of L1. A value that fails is NOT used: the processor records it and stops
// in assert_and_hang() below, before any write through it. A stopped client is a core that waits on a chip whose NoC
// still answers, with the reason in its L1, instead of a stray write.
//
// What it does not cover: a wrong value that is a valid L1 address (a stale map address); the map's extent above
// the base (the client's reach is known only inside the sender classes); the Ethernet data mover's writes at
// addresses carried in packet headers; clients of a mux at a fixed address (they poll nothing).
//
// THE SWITCH (compile time, off by default: without it this header is empty and a kernel that includes it is
// the kernel it was, token for token):
//   HY4_FABRIC_DEST_CHECK          the check; HY4_FABRIC_DEST_CHECK_OBSERVE with it: record a violation and go on
//                                  with the value as the unchecked code would (for a first run of a new workload:
//                                  a false alarm must not cost a board).
// A kernel given by path (generic_op) sets them in its own defines. The collective operations' factories are host
// code, so for them the two are taken from defines the JIT build adds to EVERY kernel from the environment and that
// nothing on Blackhole reads:
//   TT_METAL_MEASURE_DFB_INIT_TIME=1  -> -DDFB_INIT_TIMING_ENABLED (Quasar's dataflow-buffer timing)  = the check
//   TT_METAL_WATCHER_DISABLE_PAUSE=1  -> -DWATCHER_DISABLE_PAUSE   (read only with the watcher on)    = observe
// Both are part of the JIT build key: a job with either compiles into a kernel cache directory of its own, so a
// kernel with the check can never be picked up by a job without it, nor the other way round.
//
// THE RECORD: per data-movement processor (0 BRISC, 1 NCRISC) twelve words in the core's mailbox, in the watcher's
// ring-buffer field (unused unless the watcher is on; the check is refused with the watcher): see Record. The host
// reads it over the NoC whatever the core is doing: models/demos/deepseek_v3_d_p/tt/hy4/dest_check.py (a program,
// for a device that still runs programs) and its `mailbox_address()` for a debugger read after a time-out.

#if defined(DFB_INIT_TIMING_ENABLED) && !defined(HY4_FABRIC_DEST_CHECK)
#define HY4_FABRIC_DEST_CHECK 1
#endif

#if defined(HY4_FABRIC_DEST_CHECK) && defined(KERNEL_BUILD) && \
    (defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC))

#if defined(WATCHER_ENABLED)
#error "HY4_FABRIC_DEST_CHECK keeps its record in the watcher's ring buffer: not with the watcher on"
#endif
#if defined(WATCHER_DISABLE_PAUSE) && !defined(HY4_FABRIC_DEST_CHECK_OBSERVE)
#define HY4_FABRIC_DEST_CHECK_OBSERVE 1
#endif

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/dev_msgs.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux.hpp"

namespace hy4_fabric_dest_check {

constexpr uint32_t kMagic = 0x44345948;  // the bytes "HY4D"
#if defined(COMPILE_FOR_BRISC)
constexpr uint32_t kProcessor = 0;
#else
constexpr uint32_t kProcessor = 1;
#endif

enum Reason : uint32_t { kBelowAllocatableL1 = 1, kPastL1End = 2, kUnaligned = 3 };

struct Record {
    volatile uint32_t magic;   // kMagic once this processor ran a checked poll since the area was cleared
    volatile uint32_t polls;   // checked polls
    volatile uint32_t last;    // the last value polled
    volatile uint32_t lowest;  // the lowest and the highest value polled
    volatile uint32_t highest;
    volatile uint32_t floor;       // the lower bound in force at the last poll
    volatile uint32_t violations;  // values that failed (1 unless observing)
    volatile uint32_t value;       // the FIRST value that failed
    volatile uint32_t where;       // of it: reason << 24 | mux x << 16 | mux y << 8 | noc
    volatile uint32_t semaphore;   // of it: the L1 address on the mux core the word was read from
    volatile uint32_t observe;     // 1: this kernel records and goes on
    volatile uint32_t reserved;
};
static_assert(sizeof(Record) == 48 && 2 * sizeof(Record) <= debug_ring_buf_size);

FORCE_INLINE Record tt_l1_ptr* record() {
    return reinterpret_cast<Record tt_l1_ptr*>(GET_MAILBOX_ADDRESS_DEV(watcher.debug_ring_buf)) + kProcessor;
}

// The stop. Not inlined, so that a call stack taken from the hung core names it (tools/triage's
// dump_lightweight_asserts.py treats a top frame of this name spinning on a jump to itself as an assert and prints
// the caller's arguments); the record is complete before it is entered.
[[gnu::noinline, gnu::noreturn]] inline void assert_and_hang() {
    for (;;) {
        __asm__ volatile("");
    }
}

// The lower bound: the first allocatable L1 byte of this device's worker cores as the host configured it (the same
// on every worker core of a chip), never below the end of the reserved map.
FORCE_INLINE uint32_t l1_floor() {
    const uint32_t configured = *GET_MAILBOX_ADDRESS_DEV(core_info.l1_unreserved_start);
    return configured > MEM_MAP_END ? configured : static_cast<uint32_t>(MEM_MAP_END);
}

FORCE_INLINE uint32_t reason_of(uint32_t value, uint32_t floor) {
    if (value < floor) {
        return kBelowAllocatableL1;
    }
    if (value >= MEM_L1_BASE + MEM_L1_SIZE) {
        return kPastL1End;
    }
    if (value & (L1_ALIGNMENT - 1)) {
        return kUnaligned;
    }
    return 0;
}

// `value` is what a client polled from the word at `semaphore` of the mux core (mux_x, mux_y). Returns only if it
// may be used as the mux map's L1 address (or, observing, in any case).
inline void check(uint32_t value, uint32_t semaphore, uint32_t mux_x, uint32_t mux_y, uint32_t noc) {
    Record tt_l1_ptr* r = record();
    const uint32_t floor = l1_floor();
    if (r->magic != kMagic) {
        r->polls = 0;
        r->lowest = 0xffffffffu;
        r->highest = 0;
        r->violations = 0;
        r->value = 0;
        r->where = 0;
        r->semaphore = 0;
        r->reserved = 0;
#if defined(HY4_FABRIC_DEST_CHECK_OBSERVE)
        r->observe = 1;
#else
        r->observe = 0;
#endif
        r->magic = kMagic;
    }
    r->polls = r->polls + 1;
    r->last = value;
    r->floor = floor;
    if (value < r->lowest) {
        r->lowest = value;
    }
    if (value > r->highest) {
        r->highest = value;
    }
    const uint32_t reason = reason_of(value, floor);
    if (reason == 0) {
        return;
    }
    if (r->violations == 0) {
        r->value = value;
        r->where = (reason << 24) | ((mux_x & 0xff) << 16) | ((mux_y & 0xff) << 8) | (noc & 0xff);
        r->semaphore = semaphore;
    }
    r->violations = r->violations + 1;
#if !defined(HY4_FABRIC_DEST_CHECK_OBSERVE)
    assert_and_hang();
#endif
}

}  // namespace hy4_fabric_dest_check

namespace tt::tt_fabric {

// poll_fabric_mux_l1_base with the check behind it: what the two callers (FabricMuxV2Sender::resolve_l1_base and
// build_connection_to_program_local_fabric_mux) get once the macro below is in force.
FORCE_INLINE uint32_t hy4_checked_poll_fabric_mux_l1_base(
    uint8_t mux_noc_x, uint8_t mux_noc_y, uint32_t l1_base_semaphore_id, uint32_t local_scratch_address, uint8_t noc) {
    const uint32_t l1_base =
        poll_fabric_mux_l1_base(mux_noc_x, mux_noc_y, l1_base_semaphore_id, local_scratch_address, noc);
    hy4_fabric_dest_check::check(
        l1_base, static_cast<uint32_t>(get_semaphore(l1_base_semaphore_id)), mux_noc_x, mux_noc_y, noc);
    return l1_base;
}

}  // namespace tt::tt_fabric

// From here on a caller's `poll_fabric_mux_l1_base(..)` is the checked one. tt_fabric_mux.hpp is included above
// (and only once: #pragma once), so the function itself keeps its name; the headers that CALL it
// (tt_fabric_mux_v2_sender.hpp, tt_fabric_mux_interface.hpp) must come after this header: include it first.
#define poll_fabric_mux_l1_base hy4_checked_poll_fabric_mux_l1_base
#define HY4_FABRIC_DEST_CHECK_ARMED 1

#endif  // HY4_FABRIC_DEST_CHECK
