// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#if defined(PROFILE_STREAMING)
#include "internal/profiler/kernel_profiler_streaming.hpp"
#else

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_ERISC) || \
    defined(COMPILE_FOR_IDLE_ERISC) || defined(COMPILE_FOR_AERISC) || defined(COMPILE_FOR_DM)
#include "risc_common.h"
#include "internal/dataflow/dataflow_api_addrgen.h"
#include "api/tensor/tensor_accessor.h"
#else
#include "ckernel.h"
#endif

#include "hostdev/profiler_common.h"
#include "internal/profiler/capture_hold_back.hpp"
#include "internal/risc_attribs.h"
#include "internal/hw_thread.h"

#if defined(ARCH_QUASAR)
// Quasar NEO_REGS_0 wall-clock register addresses
#include "tensix_neo_reg.h"
#endif

#include "hostdev/dev_msgs.h"

#include "internal/ethernet/erisc.h"

#define DO_PRAGMA(x) _Pragma(#x)

#define Stringize(L) #L
#define MakeString(M, L) M(L)
#define $Line MakeString(Stringize, __LINE__)

#define PROFILER_MSG __FILE__ "," $Line ",KERNEL_PROFILER"
#define PROFILER_MSG_NAME(name) name "," PROFILER_MSG

#define SrcLocNameToHash(name)                   \
    DO_PRAGMA(message(PROFILER_MSG_NAME(name))); \
    auto constexpr hash = kernel_profiler::Hash16_CT(PROFILER_MSG_NAME(name));

#if defined(PROFILE_KERNEL) && \
    (!defined(DISPATCH_KERNEL) || (defined(DISPATCH_KERNEL) && (PROFILE_KERNEL & PROFILER_OPT_DO_DISPATCH_CORES)))
namespace kernel_profiler {

#if defined(ARCH_QUASAR)
extern thread_local uint32_t wIndex;
extern thread_local uint32_t stackSize;
extern thread_local uint32_t sums[SUM_COUNT];
extern thread_local uint32_t sumIDs[SUM_COUNT];
#else
extern uint32_t wIndex;
extern uint32_t stackSize;
extern uint32_t sums[SUM_COUNT];
extern uint32_t sumIDs[SUM_COUNT];
#endif
// Quasar: traceCount is a per-core trace-replay counter managed by the DM0, NOT thread_local.
extern uint32_t traceCount;

constexpr uint32_t PROFILER_FULL_HOST_VECTOR_SIZE_PER_RISC = PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC / sizeof(uint32_t);
constexpr uint32_t NOC_ALIGNMENT_FACTOR = 4;
constexpr uint32_t QUICK_PUSH_MARKER_COUNT = 2;
constexpr uint32_t DISPATCH_META_DATA_COUNT = 2;
constexpr uint32_t DISPATCH_META_DATA_UINT32_SIZE = 4;
constexpr uint32_t DISPATCH_PARENT_ZONE_MARKER_COUNT = 2;

#if (PROFILE_KERNEL & PROFILER_OPT_DO_TRACE_ONLY) && !(defined(COMPILE_FOR_ERISC) || defined(COMPILE_FOR_IDLE_ERISC))
constexpr bool TRACE_ON_TENSIX = true;
#else
constexpr bool TRACE_ON_TENSIX = false;
#endif
#if (PROFILE_KERNEL & PROFILER_OPT_DO_SUM)
constexpr bool DO_SUM = true;
#else
constexpr bool DO_SUM = false;
#endif
// Accumulate mode: all worker RISCs (BRISC/NCRISC/TRISC) record main zones at the growing wIndex; erisc excluded.
#if (PROFILE_KERNEL & PROFILER_OPT_DO_ACCUMULATE) && !defined(DISPATCH_KERNEL) && !defined(COMPILE_FOR_ERISC) && \
    !defined(COMPILE_FOR_IDLE_ERISC) && !defined(COMPILE_FOR_AERISC)
constexpr bool DO_ACCUMULATE = true;
#else
constexpr bool DO_ACCUMULATE = false;
#endif
// Accumulate mode: headroom to flush before the buffer can't fit the next iteration's main+child markers.
constexpr uint32_t ACCUMULATE_FLUSH_HEADROOM =
    PROFILER_L1_GUARANTEED_MARKER_COUNT * PROFILER_L1_MARKER_UINT32_SIZE + CAPTURE_HOLD_BACK_WORDS;
constexpr uint32_t TRACE_MARK_FW_START = (1 << 31);
constexpr uint32_t TRACE_MARK_KERNEL_START = (1 << 30);
constexpr uint32_t TRACE_MARK_ALL_ENDS = (1 << 29);
// Space has to be left in the buffer in order to guarantee
// that the next dispatch command can make it fully populated
// with its meta data (op id + command type)
constexpr uint32_t DISPATCH_HEADROOM_SIZE =
    PROFILER_L1_MARKER_UINT32_SIZE * (DISPATCH_PARENT_ZONE_MARKER_COUNT + QUICK_PUSH_MARKER_COUNT) +
    DISPATCH_META_DATA_UINT32_SIZE * DISPATCH_META_DATA_COUNT;

constexpr int WALL_CLOCK_HIGH_INDEX = 1;
constexpr int WALL_CLOCK_LOW_INDEX = 0;

volatile tt_l1_ptr uint32_t* profiler_control_buffer =
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(GET_MAILBOX_ADDRESS_DEV(profiler.control_vector));

volatile tt_l1_ptr profiler_msg_buffer_t* profiler_data_buffer =
    reinterpret_cast<volatile tt_l1_ptr profiler_msg_buffer_t*>(GET_MAILBOX_ADDRESS_DEV(profiler.buffer));

#if (PROFILE_KERNEL & PROFILER_OPT_DO_TRACE_ONLY)
constexpr uint32_t myRiscID = 0;
#else
#define myRiscID (internal_::get_hw_thread_idx())
#endif

#if defined(DEVICE_DEBUG_DUMP)
#if defined(ARCH_QUASAR)
#error "DEVICE_DEBUG_DUMP is not supported on Quasar yet"
#endif
// Each risc has their own DRAM profiler address index
constexpr bool NON_DROPPING = true;
#define DRAM_PROFILER_ADDRESS (DRAM_PROFILER_ADDRESS_BR_ER_0 + myRiscID)
#else
constexpr bool NON_DROPPING = false;
constexpr uint32_t DRAM_PROFILER_ADDRESS = DRAM_PROFILER_ADDRESS_DEFAULT;
#endif

#define HOST_BUFFER_END_INDEX (HOST_BUFFER_END_INDEX_BR_ER + myRiscID)

constexpr uint32_t Hash32_CT(const char* str, size_t n, uint32_t basis = UINT32_C(2166136261)) {
    return n == 0 ? basis : Hash32_CT(str + 1, n - 1, (basis ^ str[0]) * UINT32_C(16777619));
}

template <size_t N>
constexpr uint32_t Hash16_CT(const char (&s)[N]) {
    auto res = Hash32_CT(s, N - 1);
    return ((res & 0xFFFF) ^ ((res & 0xFFFF0000) >> 16)) & 0xFFFF;
}

enum class DoingDispatch { DISPATCH, DISPATCH_META, NOT_DISPATCH };

__attribute__((noinline)) void init_profiler(
    uint16_t briscKernelID = 0, uint16_t ncriscKernelID = 0, uint16_t triscsKernelID = 0) {
    wIndex = CUSTOM_MARKERS;
    stackSize = 0;

    for (int i = 0; i < SUM_COUNT; i++) {
        sumIDs[i] = 0;
        sums[i] = 0;
    }

#if defined(COMPILE_FOR_IDLE_ERISC) || (defined(COMPILE_FOR_AERISC) && (COMPILE_FOR_AERISC == 0)) || \
    defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_DM)
#if defined(COMPILE_FOR_DM)
    // On Quasar only DM0 runs the per-core bookkeeping below
    if (myRiscID != 0) {
        return;
    }
#endif
    uint32_t runCounter = profiler_control_buffer[RUN_COUNTER];
    profiler_control_buffer[PROFILER_DONE] = 0;
    if constexpr (NON_DROPPING) {
        profiler_control_buffer[DROPPED_ZONES] = 0;
        if constexpr (!DO_ACCUMULATE) {
            // finish_profiler pushes every RISC whose DEVICE_BUFFER_END_INDEX is set, so a RISC that does not run in
            // this program would have its previous program's L1 pushed to DRAM again as a new chunk. The debug-dump
            // host never rewrites these indices while kernels may be running, so clear them here, before any
            // subordinate RISC of this program starts.
            for (uint32_t riscID = 0; riscID < PROCESSOR_COUNT; riscID++) {
                profiler_control_buffer[DEVICE_BUFFER_END_INDEX_BR_ER + riscID] = 0;
            }
        }
    }
    if (runCounter == 0) {
        for (uint32_t riscID = 0; riscID < PROCESSOR_COUNT; riscID++) {
            for (uint32_t i = ID_HH; i < GUARANTEED_MARKER_1_H; i++) {
                profiler_data_buffer[riscID].data[i] = 0;
            }
#if !defined(COMPILE_FOR_IDLE_ERISC)
            // Update every risc's trace ID
            profiler_data_buffer[riscID].data[ID_LH] =
                ((traceCount & PROFILER_ID_TRACE_MASK) << PROFILER_ID_TRACE_SHIFT) |
                (profiler_data_buffer[riscID].data[ID_LH] & PROFILER_ID_RISC_FLAT_FIELD_MASK);
#endif
        }
        profiler_control_buffer[NOC_X] = my_x[0];
        profiler_control_buffer[NOC_Y] = my_y[0];
    }

    for (uint32_t riscID = 0; riscID < PROCESSOR_COUNT; riscID++) {
        for (uint32_t i = GUARANTEED_MARKER_1_H; i < CUSTOM_MARKERS; i++) {
            profiler_data_buffer[riscID].data[i] = PROFILER_MARKER_VALID;
        }
    }
#endif
}

constexpr uint32_t get_const_id(uint32_t id, PacketTypes type) {
    return (
        (id & PROFILER_TIMER_STATIC_ID_MASK) |
        ((type << PROFILER_TIMER_PACKET_TYPE_SHIFT) & PROFILER_MARKER_TIMER_ID_MASK));
}

inline __attribute__((always_inline)) uint32_t get_id(uint32_t id, PacketTypes type) {
    return (
        (id & PROFILER_TIMER_STATIC_ID_MASK) |
        ((type << PROFILER_TIMER_PACKET_TYPE_SHIFT) & PROFILER_MARKER_TIMER_ID_MASK));
}

template <DoingDispatch dispatch = DoingDispatch::NOT_DISPATCH>
inline __attribute__((always_inline)) bool bufferHasRoom(uint32_t additional_slots = 0) {
    bool bufferHasRoom = false;
    if constexpr (dispatch == DoingDispatch::DISPATCH) {
        bufferHasRoom = wIndex + additional_slots < (PROFILER_L1_VECTOR_SIZE - stackSize - DISPATCH_HEADROOM_SIZE);
    } else if constexpr (dispatch == DoingDispatch::DISPATCH_META) {
        bufferHasRoom = wIndex + additional_slots < (PROFILER_L1_VECTOR_SIZE - stackSize -
                                                     (QUICK_PUSH_MARKER_COUNT * PROFILER_L1_MARKER_UINT32_SIZE));
    } else {
        bufferHasRoom = wIndex + additional_slots < (PROFILER_L1_VECTOR_SIZE - stackSize);
    }
    return bufferHasRoom;
}

#if !defined(ARCH_QUASAR)
// HIGH then LOW tears when LOW wraps in between. Read HIGH, LOW, HIGH; if HIGH moved, LOW's top bit picks its HIGH.
// Not the latched WALL_CLOCK_H: it is shared by the RISCs of a core.
inline __attribute__((always_inline)) void read_wall_clock(uint32_t& time_high, uint32_t& time_low) {
    volatile tt_reg_ptr uint32_t* p_reg = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t high = p_reg[WALL_CLOCK_HIGH_INDEX];
    time_low = p_reg[WALL_CLOCK_LOW_INDEX];
    time_high = p_reg[WALL_CLOCK_HIGH_INDEX];
    time_high -= (time_high - high) & (time_low >> 31);
}
#endif

#if defined(ARCH_QUASAR)
inline __attribute__((always_inline)) uint64_t quasar_read_wall_clock_64() {
#if defined(COMPILE_FOR_DISPATCH_ENGINE)
    // Dispatch engines don't have Neos, so they can't read a Neo wall clock.
    return get_timestamp();
#else
#if defined(COMPILE_FOR_TRISC)
    // The wall clock counter is per-Neo. Empirically the four Neo wall clocks are synchronized and
    // cycle-aligned, so a TRISC reading its own Neo's clock stays on the same timeline as the others.
    // Guaranteeing that synchronization explicitly would be better, see the TODO below.
    constexpr uint32_t wall_clock_0_addr = LOCAL_REGS_BASE + NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_WALL_CLOCK_0_REG_OFFSET;
    constexpr uint32_t wall_clock_1_at_addr =
        LOCAL_REGS_BASE + NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_WALL_CLOCK_1_AT_REG_OFFSET;
#else
    // DMs read NEO0's wall clock counter, so DM and TRISC timestamps share one timeline and can be compared directly.
    // TODO: switch to read the DM's own wall clock and synchronize DM and TRISC clock domains.
    constexpr uint32_t wall_clock_0_addr = NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_WALL_CLOCK_0_REG_ADDR;
    constexpr uint32_t wall_clock_1_at_addr = NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_WALL_CLOCK_1_AT_REG_ADDR;
#endif
    uint32_t time_low = *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(wall_clock_0_addr);
    uint32_t time_high = *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(wall_clock_1_at_addr);
    return (static_cast<uint64_t>(time_high) << 32) | time_low;
#endif
}
#endif

inline __attribute__((always_inline)) void mark_time_at_index_inlined(uint32_t index, uint32_t timer_id) {
#if defined(ARCH_QUASAR)
    uint64_t wall_clock = quasar_read_wall_clock_64();
    uint32_t time_low = static_cast<uint32_t>(wall_clock);
    uint32_t time_high = static_cast<uint32_t>(wall_clock >> 32);
    profiler_data_buffer[myRiscID].data[index] =
        PROFILER_MARKER_VALID | ((timer_id & PROFILER_MARKER_TIMER_ID_MASK) << PROFILER_MARKER_TIMER_ID_SHIFT) |
        (time_high & PROFILER_MARKER_TS_HIGH_MASK);
    profiler_data_buffer[myRiscID].data[index + 1] = time_low;
#else
    uint32_t time_high, time_low;
    read_wall_clock(time_high, time_low);
    profiler_data_buffer[myRiscID].data[index] =
        PROFILER_MARKER_VALID | ((timer_id & PROFILER_MARKER_TIMER_ID_MASK) << PROFILER_MARKER_TIMER_ID_SHIFT) |
        (time_high & PROFILER_MARKER_TS_HIGH_MASK);
    profiler_data_buffer[myRiscID].data[index + 1] = time_low;
#endif
}

// Like mark_time_at_index_inlined but writes a pre-captured timestamp (time_h/time_l) instead of sampling now.
inline __attribute__((always_inline)) void mark_time_at_index_with_stamp(
    uint32_t index, uint32_t timer_id, uint32_t time_h, uint32_t time_l) {
    profiler_data_buffer[myRiscID].data[index] = 0x80000000 | ((timer_id & 0x7FFFF) << 12) | (time_h & 0xFFF);
    profiler_data_buffer[myRiscID].data[index + 1] = time_l;
}

inline __attribute__((always_inline)) void mark_padding() {
    if (wIndex < PROFILER_L1_VECTOR_SIZE) {
        profiler_data_buffer[myRiscID].data[wIndex] = PROFILER_MARKER_VALID;
        profiler_data_buffer[myRiscID].data[wIndex + 1] = 0;
        wIndex += PROFILER_L1_MARKER_UINT32_SIZE;
    }
}

inline __attribute__((always_inline)) void mark_dropped_timestamps(uint32_t index) {
    uint32_t curr = profiler_control_buffer[DROPPED_ZONES];
    profiler_control_buffer[DROPPED_ZONES] = (1 << index) | curr;
}

inline __attribute__((always_inline)) bool get_dropped_timestamps(uint32_t index) {
    uint32_t curr = profiler_control_buffer[DROPPED_ZONES];
    return ((curr >> index) & 0x1);
}

inline __attribute__((always_inline)) void set_host_counter(uint32_t counterValue) {
    for (uint32_t riscID = 0; riscID < PROCESSOR_COUNT; riscID++) {
        profiler_data_buffer[riscID].data[ID_LL] = counterValue;
    }
}

inline __attribute__((always_inline)) void set_profiler_zone_valid(bool condition) {
    profiler_control_buffer[PROFILER_DONE] = !condition;
}

// True when PROFILER_DONE is set: either this iteration was marked invalid by
// set_profiler_zone_valid(false), or the cycle has already been finished. Either way
// there is nothing more to do for this iteration.
inline __attribute__((always_inline)) bool get_profiler_zone_invalid() {
    return profiler_control_buffer[PROFILER_DONE] == 1;
}

inline __attribute__((always_inline)) void risc_finished_profiling() {
    for (int i = 0; i < SUM_COUNT; i++) {
        if (sums[i] > 0) {
            if (wIndex < PROFILER_L1_VECTOR_SIZE) {
                profiler_data_buffer[myRiscID].data[wIndex] =
                    PROFILER_MARKER_VALID |
                    ((get_id(sumIDs[i], ZONE_TOTAL) & PROFILER_MARKER_TIMER_ID_MASK) << PROFILER_MARKER_TIMER_ID_SHIFT);
                profiler_data_buffer[myRiscID].data[wIndex + 1] = sums[i];
                wIndex += PROFILER_L1_MARKER_UINT32_SIZE;
            }
        }
    }

    for (uint32_t i = 0; i < (wIndex % NOC_ALIGNMENT_FACTOR); i++) {
        mark_padding();
    }
    profiler_control_buffer[kernel_profiler::DEVICE_BUFFER_END_INDEX_BR_ER + myRiscID] = wIndex;
}

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_ERISC) || \
    defined(COMPILE_FOR_IDLE_ERISC) || (defined(COMPILE_FOR_AERISC) && (COMPILE_FOR_AERISC == 0))

// Saves several NoC register states and restores them when the NocRegisterStateSave is destroyed.
struct NocRegisterStateSave {
    NocCmdBufState state;

    inline __attribute__((always_inline)) NocRegisterStateSave() {
        noc_cmd_buf_save_state(noc_index, write_cmd_buf, &state);
        // Clear packet tag to avoid using stale transaction IDs in profiler writes
        noc_clear_packet_tag(noc_index, write_cmd_buf);
    }

    inline __attribute__((always_inline)) ~NocRegisterStateSave() {
        noc_cmd_buf_restore_state(noc_index, write_cmd_buf, &state);
    }
};

inline void __attribute__((always_inline)) profiler_noc_async_write_posted(
    std::uint32_t src_local_l1_addr, std::uint64_t dst_noc_addr, std::uint32_t size, uint8_t noc = noc_index) {
    WAYPOINT("NAWW");
#if !defined(KERNEL_BUILD)
    constexpr uint8_t noc_mode = DM_DEDICATED_NOC;
#endif
    DEBUG_SANITIZE_NOC_WRITE_TRANSACTION(noc, dst_noc_addr, src_local_l1_addr, size);
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc, write_cmd_buf, src_local_l1_addr, dst_noc_addr, size, NOC_UNICAST_WRITE_VC, false, false, 1, true, true);
    WAYPOINT("NAWD");
}

FORCE_INLINE
void profiler_noc_async_flush_posted_write(uint8_t noc = noc_index) {
    WAYPOINT("NPPW");
#if !defined(KERNEL_BUILD)
    constexpr uint8_t noc_mode = DM_DEDICATED_NOC;
#endif
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        do {
            invalidate_l1_cache();
        } while (!ncrisc_dynamic_noc_posted_writes_sent(noc));
    } else {
        while (!ncrisc_noc_posted_writes_sent(noc));
    }
    invalidate_l1_cache();
    WAYPOINT("NPPD");
}

#endif

// Signal the host that this RISC's destination DRAM buffer is full and wait for a new DRAM profiler address
__attribute__((noinline)) void signal_host_buffer_full(uint32_t control_buffer_index_for_dram = DRAM_PROFILER_ADDRESS) {
    profiler_control_buffer[control_buffer_index_for_dram] = DRAM_PROFILER_ADDRESS_STALLED;

    // Wait for host to give new profiler address
    do {
        invalidate_l1_cache();
#if defined(COMPILE_FOR_ERISC)
        internal_::risc_context_switch(false);
#endif
    } while (profiler_control_buffer[control_buffer_index_for_dram] == DRAM_PROFILER_ADDRESS_STALLED);
}

// do_accumulate is runtime (not template) so dispatch cores (false=classic finish) and workers (true) share one fn,
// keeping BRISC text small.
__attribute__((noinline)) void finish_profiler(bool do_accumulate = DO_ACCUMULATE) {
    if (do_accumulate) {
        // Accumulate: don't reset wIndex/push each iteration. Each RISC publishes its fill level; aggregating RISC
        // flushes ALL only when one is full, then zeros end indices as restart sentinels.
        for (uint32_t i = 0; i < (wIndex % NOC_ALIGNMENT_FACTOR); i++) {
            mark_padding();
        }
        profiler_control_buffer[kernel_profiler::DEVICE_BUFFER_END_INDEX_BR_ER + myRiscID] = wIndex;
#if defined(COMPILE_FOR_IDLE_ERISC) || (defined(COMPILE_FOR_AERISC) && (COMPILE_FOR_AERISC == 0)) || \
    defined(COMPILE_FOR_BRISC)
        constexpr uint32_t ACCUMULATE_FULL_THRESHOLD = PROFILER_L1_VECTOR_SIZE - ACCUMULATE_FLUSH_HEADROOM;
        bool any_full = false;
        for (uint32_t riscID = 0; riscID < PROCESSOR_COUNT; riscID++) {
            if (profiler_control_buffer[kernel_profiler::DEVICE_BUFFER_END_INDEX_BR_ER + riscID] >=
                ACCUMULATE_FULL_THRESHOLD) {
                any_full = true;
                break;
            }
        }
        if (any_full) {
            uint32_t core_flat_id = profiler_control_buffer[FLAT_ID];
            uint32_t profiler_core_count_per_dram = profiler_control_buffer[CORE_COUNT_PER_DRAM];
            bool is_dram_set = profiler_control_buffer[DRAM_PROFILER_ADDRESS] != 0;
            int dramProfilerAddressIndex = DRAM_PROFILER_ADDRESS;
            uint32_t pageSize =
                PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC * MaxProcessorsPerCoreType * profiler_core_count_per_dram;

            // Guaranteed-marker slots are free in accumulate mode, so time the push (slots 1/2) and nested NOC flush
            // (slots 3/4) there.
            uint32_t push_start_h, push_start_l;
            read_wall_clock(push_start_h, push_start_l);

            NocRegisterStateSave noc_state;
            for (uint32_t riscID = 0; riscID < PROCESSOR_COUNT; riscID++) {
                bool do_noc = true;
                if constexpr (NON_DROPPING) {
                    dramProfilerAddressIndex = kernel_profiler::DRAM_PROFILER_ADDRESS_BR_ER_0 + riscID;
                    is_dram_set = profiler_control_buffer[dramProfilerAddressIndex] != 0;
                }
                // Preserve the upper (trace ID) bits of ID_LH; stamp core + risc id.
                profiler_data_buffer[riscID].data[ID_LH] =
                    (profiler_data_buffer[riscID].data[ID_LH] & PROFILER_ID_TRACE_FIELD_MASK) |
                    (((core_flat_id & PROFILER_ID_FLAT_MASK) << PROFILER_ID_FLAT_SHIFT) |
                     (riscID & PROFILER_ID_RISC_MASK));

                int hostIndex = kernel_profiler::HOST_BUFFER_END_INDEX_BR_ER + riscID;
                int deviceIndex = kernel_profiler::DEVICE_BUFFER_END_INDEX_BR_ER + riscID;
                if (profiler_control_buffer[deviceIndex]) {
                    uint32_t currEndIndexAll =
                        profiler_control_buffer[deviceIndex] + profiler_control_buffer[hostIndex];
                    uint32_t send_size = 0;
                    uint32_t dram_offset = (core_flat_id % profiler_core_count_per_dram) * MaxProcessorsPerCoreType *
                                               PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC +
                                           hostIndex * PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC +
                                           profiler_control_buffer[hostIndex] * sizeof(uint32_t);

                    // Only request a fresh DRAM region in NON_DROPPING (debug-dump) mode; in normal profiling nothing
                    // services signal_host_buffer_full so it would deadlock -- drop instead.
                    if constexpr (NON_DROPPING) {
                        if (currEndIndexAll > PROFILER_FULL_HOST_VECTOR_SIZE_PER_RISC) {
                            signal_host_buffer_full(dramProfilerAddressIndex);
                            profiler_control_buffer[hostIndex] = 0;
                            currEndIndexAll = profiler_control_buffer[deviceIndex];
                            dram_offset = (core_flat_id % profiler_core_count_per_dram) * MaxProcessorsPerCoreType *
                                              PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC +
                                          hostIndex * PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC;
                        }
                    }

                    if (currEndIndexAll <= PROFILER_FULL_HOST_VECTOR_SIZE_PER_RISC) {
                        send_size = profiler_control_buffer[deviceIndex] * sizeof(uint32_t);
                        profiler_control_buffer[hostIndex] = currEndIndexAll;
                    } else {
                        do_noc = false;
                        mark_dropped_timestamps(hostIndex);
                    }

                    if (do_noc && is_dram_set) {
                        const auto s = TensorAccessor(
                            tensor_accessor::make_interleaved_dspec</*is_dram=*/true>(),
                            profiler_control_buffer[dramProfilerAddressIndex],
                            pageSize);
                        uint64_t dram_bank_dst_noc_addr =
                            s.get_noc_addr(core_flat_id / profiler_core_count_per_dram, dram_offset);
                        profiler_noc_async_write_posted(
                            reinterpret_cast<uint32_t>(profiler_data_buffer[riscID].data),
                            dram_bank_dst_noc_addr,
                            send_size);
                    }
                }
                // Zeroed end index = sentinel telling this RISC to restart accumulation on next main-scope entry.
                profiler_control_buffer[deviceIndex] = 0;
            }

            uint32_t flush_start_h, flush_start_l, flush_end_h, flush_end_l;
            read_wall_clock(flush_start_h, flush_start_l);
            profiler_noc_async_flush_posted_write();
            read_wall_clock(flush_end_h, flush_end_l);
            // Host pairs guaranteed markers by timestamp, so inner NOC-FLUSH end must be strictly before outer
            // DRAM-PUSH end: emit flush first, sample push_end after.
            {
                SrcLocNameToHash("PROFILER-NOC-FLUSH");
                mark_time_at_index_with_stamp(
                    GUARANTEED_MARKER_3_H, get_const_id(hash, ZONE_START), flush_start_h, flush_start_l);
                mark_time_at_index_with_stamp(
                    GUARANTEED_MARKER_4_H, get_const_id(hash, ZONE_END), flush_end_h, flush_end_l);
            }
            uint32_t push_end_h, push_end_l;
            read_wall_clock(push_end_h, push_end_l);
            {
                SrcLocNameToHash("PROFILER-DRAM-PUSH");
                mark_time_at_index_with_stamp(
                    GUARANTEED_MARKER_1_H, get_const_id(hash, ZONE_START), push_start_h, push_start_l);
                mark_time_at_index_with_stamp(
                    GUARANTEED_MARKER_2_H, get_const_id(hash, ZONE_END), push_end_h, push_end_l);
            }
            profiler_control_buffer[RUN_COUNTER]++;
        }
        profiler_control_buffer[PROFILER_DONE] = 1;
#endif
        return;
    }
    // All workers get a GO regardless of whether they run a kernel. Skip if a worker does not run a kernel,
    // otherwise this risc's end index is published while the ID stamping below is skipped, leaving markers
    // with no identity for the consumer to attribute to the wrong core.
    if (get_profiler_zone_invalid()) {
        return;
    }
    risc_finished_profiling();
#if defined(COMPILE_FOR_DM)
    // Quasar DM0 additionally writes the per-risc ID words the host, then advances RUN_COUNTER and
    // marks PROFILER_DONE.
    // TODO: Quasar profiler is L1-only, no DRAM/NoC push. Can merge with logic below once DRAM path is supported.
    if (myRiscID != 0) {
        return;
    }
    uint32_t core_flat_id = profiler_control_buffer[FLAT_ID];
    for (uint32_t riscID = 0; riscID < PROCESSOR_COUNT; riscID++) {
        profiler_data_buffer[riscID].data[ID_LH] =
            (profiler_data_buffer[riscID].data[ID_LH] & PROFILER_ID_TRACE_FIELD_MASK) |
            (((core_flat_id & PROFILER_ID_FLAT_MASK) << PROFILER_ID_FLAT_SHIFT) | (riscID & PROFILER_ID_RISC_MASK));
    }
    profiler_control_buffer[RUN_COUNTER]++;
    profiler_control_buffer[PROFILER_DONE] = 1;
#elif defined(COMPILE_FOR_IDLE_ERISC) || (defined(COMPILE_FOR_AERISC) && (COMPILE_FOR_AERISC == 0)) || \
    defined(COMPILE_FOR_BRISC)
    uint32_t core_flat_id = profiler_control_buffer[FLAT_ID];
    uint32_t profiler_core_count_per_dram = profiler_control_buffer[CORE_COUNT_PER_DRAM];
    bool is_dram_set = profiler_control_buffer[DRAM_PROFILER_ADDRESS] != 0;
    int dramProfilerAddressIndex = DRAM_PROFILER_ADDRESS;

    uint32_t pageSize =
        PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC * MaxProcessorsPerCoreType * profiler_core_count_per_dram;

    NocRegisterStateSave noc_state;
    for (uint32_t riscID = 0; riscID < PROCESSOR_COUNT; riscID++) {
        bool do_noc = true;

        if constexpr (NON_DROPPING) {
            dramProfilerAddressIndex = kernel_profiler::DRAM_PROFILER_ADDRESS_BR_ER_0 + riscID;
            is_dram_set = profiler_control_buffer[dramProfilerAddressIndex] != 0;
        }

#if defined(COMPILE_FOR_IDLE_ERISC)
        profiler_data_buffer[riscID].data[ID_LH] =
            ((core_flat_id & PROFILER_ID_FLAT_MASK) << PROFILER_ID_FLAT_SHIFT) | (riscID & PROFILER_ID_RISC_MASK);
#else
        // Need to preserve the upper bits of ID_LH which contain the trace ID
        profiler_data_buffer[riscID].data[ID_LH] =
            (profiler_data_buffer[riscID].data[ID_LH] & PROFILER_ID_TRACE_FIELD_MASK) |
            (((core_flat_id & PROFILER_ID_FLAT_MASK) << PROFILER_ID_FLAT_SHIFT) | (riscID & PROFILER_ID_RISC_MASK));
#endif
        int hostIndex = kernel_profiler::HOST_BUFFER_END_INDEX_BR_ER + riscID;
        int deviceIndex = kernel_profiler::DEVICE_BUFFER_END_INDEX_BR_ER + riscID;
        if (profiler_control_buffer[deviceIndex]) {
            uint32_t currEndIndexAll = profiler_control_buffer[deviceIndex] + profiler_control_buffer[hostIndex];
            uint32_t currEndIndexGuaranteed = CUSTOM_MARKERS + profiler_control_buffer[hostIndex];
            uint32_t send_size = 0;
            uint32_t dram_offset = (core_flat_id % profiler_core_count_per_dram) * MaxProcessorsPerCoreType *
                                       PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC +
                                   hostIndex * PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC +
                                   profiler_control_buffer[hostIndex] * sizeof(uint32_t);

            if constexpr (NON_DROPPING) {
                // Send everything
                if (currEndIndexAll > PROFILER_FULL_HOST_VECTOR_SIZE_PER_RISC) {
                    signal_host_buffer_full(dramProfilerAddressIndex);
                    // Host index is reset because we got a new DRAM buffer
                    profiler_control_buffer[hostIndex] = 0;
                    currEndIndexAll = profiler_control_buffer[deviceIndex] + profiler_control_buffer[hostIndex];
                    dram_offset = (core_flat_id % profiler_core_count_per_dram) * MaxProcessorsPerCoreType *
                                      PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC +
                                  hostIndex * PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC +
                                  profiler_control_buffer[hostIndex] * sizeof(uint32_t);
                }
            }

            if (currEndIndexAll <= PROFILER_FULL_HOST_VECTOR_SIZE_PER_RISC) {
                send_size = profiler_control_buffer[deviceIndex] * sizeof(uint32_t);
                profiler_control_buffer[hostIndex] = currEndIndexAll;
            } else if (currEndIndexGuaranteed <= PROFILER_FULL_HOST_VECTOR_SIZE_PER_RISC) {
                // At least send the guaranteed markers
                send_size = CUSTOM_MARKERS * sizeof(uint32_t);
                profiler_control_buffer[hostIndex] = currEndIndexGuaranteed;
                mark_dropped_timestamps(hostIndex);
            } else {
                // If we get here, host will trigger TT_FATAL on missing data
                do_noc = false;
                mark_dropped_timestamps(hostIndex);
            }

            if (do_noc && is_dram_set) {
                const auto s = TensorAccessor(
                    tensor_accessor::make_interleaved_dspec</*is_dram=*/true>(),
                    profiler_control_buffer[dramProfilerAddressIndex],
                    pageSize);

                uint64_t dram_bank_dst_noc_addr =
                    s.get_noc_addr(core_flat_id / profiler_core_count_per_dram, dram_offset);

                profiler_noc_async_write_posted(
                    reinterpret_cast<uint32_t>(profiler_data_buffer[hostIndex].data),
                    dram_bank_dst_noc_addr,
                    send_size);
            }
        }
    }

    profiler_noc_async_flush_posted_write();
    profiler_control_buffer[RUN_COUNTER]++;
    profiler_control_buffer[PROFILER_DONE] = 1;
#endif
}

__attribute__((noinline)) void quick_push() {
#if (                                                                                               \
    defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_IDLE_ERISC) || \
    (defined(COMPILE_FOR_AERISC) && (COMPILE_FOR_AERISC == 0)))

    // tt-metal/issues/22578 - forbid quick_push if any cmd buffer has NOC_CMD_VC_LINKED bit set
    auto linked_bit_is_set = [](const uint32_t reg_val) { return reg_val & NOC_CMD_VC_LINKED; };
    uint32_t read_buf_reg = NOC_CMD_BUF_READ_REG(noc_index, read_cmd_buf, NOC_CTRL);
    uint32_t write_buf_reg = NOC_CMD_BUF_READ_REG(noc_index, write_cmd_buf, NOC_CTRL);
    uint32_t write_reg_buf_reg = NOC_CMD_BUF_READ_REG(noc_index, write_reg_cmd_buf, NOC_CTRL);
    uint32_t write_at_buf_reg = NOC_CMD_BUF_READ_REG(noc_index, write_at_cmd_buf, NOC_CTRL);
    if (linked_bit_is_set(read_buf_reg) || linked_bit_is_set(write_buf_reg) || linked_bit_is_set(write_reg_buf_reg) ||
        linked_bit_is_set(write_at_buf_reg)) {
        return;
    }
    if (!profiler_control_buffer[DRAM_PROFILER_ADDRESS] || get_dropped_timestamps(myRiscID)) {
        return;
    }

    // The quick-push zone is recorded only if its START/END pair fits in this RISC's ring: worker zones and records may
    // fill the ring to its last word, and the next RISC's ring follows it in L1. The chunk is pushed either way.
    const bool mark_push = wIndex + QUICK_PUSH_MARKER_COUNT * PROFILER_L1_MARKER_UINT32_SIZE <= PROFILER_L1_VECTOR_SIZE;
    SrcLocNameToHash("PROFILER-NOC-QUICK-PUSH");
    if (mark_push) {
        mark_time_at_index_inlined(wIndex, hash);
        wIndex += PROFILER_L1_MARKER_UINT32_SIZE;
    }

    uint32_t core_flat_id = profiler_control_buffer[FLAT_ID];
    uint32_t profiler_core_count_per_dram = profiler_control_buffer[CORE_COUNT_PER_DRAM];

    profiler_data_buffer[myRiscID].data[ID_LH] =
        (profiler_data_buffer[myRiscID].data[ID_LH] & PROFILER_ID_TRACE_FIELD_MASK) |
        (((core_flat_id & PROFILER_ID_FLAT_MASK) << PROFILER_ID_FLAT_SHIFT) | (myRiscID & PROFILER_ID_RISC_MASK));

    if (mark_push) {
        mark_time_at_index_inlined(wIndex, get_const_id(hash, ZONE_END));
        wIndex += PROFILER_L1_MARKER_UINT32_SIZE;
    }

    uint32_t currEndIndex = profiler_control_buffer[HOST_BUFFER_END_INDEX] + wIndex;

    if constexpr (NON_DROPPING) {
        if (currEndIndex > PROFILER_FULL_HOST_VECTOR_SIZE_PER_RISC) {
            signal_host_buffer_full();
            // Host index is reset because we got a new DRAM buffer
            profiler_control_buffer[HOST_BUFFER_END_INDEX] = 0;
            currEndIndex = wIndex;
        }
    }

    uint32_t dram_offset = (core_flat_id % profiler_core_count_per_dram) * MaxProcessorsPerCoreType *
                               PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC +
                           HOST_BUFFER_END_INDEX * PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC +
                           profiler_control_buffer[HOST_BUFFER_END_INDEX] * sizeof(uint32_t);

    const auto s = TensorAccessor(
        tensor_accessor::make_interleaved_dspec</*is_dram=*/true>(),
        profiler_control_buffer[DRAM_PROFILER_ADDRESS],
        PROFILER_FULL_HOST_BUFFER_SIZE_PER_RISC * MaxProcessorsPerCoreType * profiler_core_count_per_dram);

    uint64_t dram_bank_dst_noc_addr = s.get_noc_addr(core_flat_id / profiler_core_count_per_dram, dram_offset);

    for (uint32_t i = 0; i < (wIndex % NOC_ALIGNMENT_FACTOR); i++) {
        mark_padding();
    }

    currEndIndex = profiler_control_buffer[HOST_BUFFER_END_INDEX] + wIndex;

    // If sending all optional markers still leaves room for the two guaranteed end markers, send everything
    if (currEndIndex <= PROFILER_FULL_HOST_VECTOR_SIZE_PER_RISC -
                            (PROFILER_L1_GUARANTEED_MARKER_COUNT / 2) * PROFILER_L1_MARKER_UINT32_SIZE) {
        NocRegisterStateSave noc_state;
        profiler_noc_async_write_posted(
            reinterpret_cast<uint32_t>(profiler_data_buffer[myRiscID].data),
            dram_bank_dst_noc_addr,
            wIndex * sizeof(uint32_t));

        profiler_noc_async_flush_posted_write();
        profiler_control_buffer[HOST_BUFFER_END_INDEX] = currEndIndex;
    } else {
        mark_dropped_timestamps(HOST_BUFFER_END_INDEX);
    }

    wIndex = CUSTOM_MARKERS;
#endif
}

// Initiates a quick_push() if the specified cmd buf is NOT currently in linked
// state, and linked arg is set to true. Useful for preemptively flushing to
// DRAM in the event that a long series of linked multicast will prevent
// flushing and cause dropped events.
void quick_push_if_linked(uint32_t cmd_buf, bool linked) {
#if (                                                                                               \
    defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_IDLE_ERISC) || \
    (defined(COMPILE_FOR_AERISC) && (COMPILE_FOR_AERISC == 0)))
    if (!linked) {
        return;
    }
    uint32_t cmd_buf_reg_val = NOC_CMD_BUF_READ_REG(noc_index, cmd_buf, NOC_CTRL);
    bool cmd_buf_currently_linked = cmd_buf_reg_val & NOC_CMD_VC_LINKED;
    if (!cmd_buf_currently_linked) {
        kernel_profiler::quick_push();
    }
#endif
}

template <uint32_t timer_id, DoingDispatch dispatch = DoingDispatch::NOT_DISPATCH>
struct profileScope {
    bool start_marked = false;
    inline __attribute__((always_inline)) profileScope() {
#if defined(ARCH_QUASAR)
        // Quasar is L1-only for now, once the L1 buffer fills, markers are dropped.
        // The ~profileScope() writes the ZONE_END unconditionally, so the constructor reserves room
        // for both the zone's start and end markers. Request (2 * PROFILER_L1_MARKER_UINT32_SIZE - 1)
        // "additional" words.
        if (bufferHasRoom<dispatch>(2 * PROFILER_L1_MARKER_UINT32_SIZE - 1)) {
#else
        // ~profileScope() writes the ZONE_END without a room check, so a worker zone opens only if its END fits too:
        // stackSize reserves the END only once the START is written. Dispatch zones keep DISPATCH_HEADROOM_SIZE free.
        constexpr uint32_t end_slots =
            dispatch == DoingDispatch::NOT_DISPATCH ? 2 * PROFILER_L1_MARKER_UINT32_SIZE - 1 : 0;
        if (bufferHasRoom<dispatch>(end_slots)) {
#endif
            stackSize += PROFILER_L1_MARKER_UINT32_SIZE;
            start_marked = true;
            mark_time_at_index_inlined(wIndex, timer_id);
            wIndex += PROFILER_L1_MARKER_UINT32_SIZE;
        }
    }

    inline __attribute__((always_inline)) ~profileScope() {
        if (start_marked) {
            mark_time_at_index_inlined(wIndex, get_const_id(timer_id, ZONE_END));
            wIndex += PROFILER_L1_MARKER_UINT32_SIZE;
            start_marked = false;
            stackSize -= PROFILER_L1_MARKER_UINT32_SIZE;
            if constexpr (dispatch == DoingDispatch::DISPATCH) {
                if (wIndex >= (PROFILER_L1_VECTOR_SIZE - DISPATCH_HEADROOM_SIZE)) {
                    quick_push();
                }
            }
        }
    }
};

// DeviceZoneScopedNIf: a zone that exists only when `active`, decided at compile time. `active` true is
// profileScope itself (an alias, not a derived type, so the zone's code is exactly DeviceZoneScopedN's);
// `active` false is an empty type, so an inactive zone leaves no code and no marker in the kernel. A
// condition that is not a constant expression does not compile: the DRAM backend records no zone decided at
// run time (the streaming backend's DeviceZoneScopedNIf does).
template <bool active, uint32_t timer_id, DoingDispatch dispatch>
struct profileScopeIfSelect {
    using type = profileScope<timer_id, dispatch>;
};

template <uint32_t timer_id, DoingDispatch dispatch>
struct profileScopeIfSelect<false, timer_id, dispatch> {
    struct type {};
};

template <uint32_t timer_id, DoingDispatch dispatch, bool active>
using profileScopeIf = typename profileScopeIfSelect<active, timer_id, dispatch>::type;

template <uint32_t timer_id, uint32_t index>
struct profileScopeGuaranteed {
    static constexpr uint32_t start_index = (2 * index * PROFILER_L1_MARKER_UINT32_SIZE) + GUARANTEED_MARKER_1_H;
    static constexpr uint32_t end_index = (2 * index * PROFILER_L1_MARKER_UINT32_SIZE) + GUARANTEED_MARKER_2_H;

    static_assert(start_index < CUSTOM_MARKERS);
    static_assert(end_index < CUSTOM_MARKERS);
    inline __attribute__((always_inline)) profileScopeGuaranteed() {
        if constexpr (TRACE_ON_TENSIX) {
            uint32_t trace_replay_status = profiler_control_buffer[TRACE_REPLAY_STATUS];
            if constexpr (index == 0) {
#if !defined(COMPILE_FOR_TRISC)
                if (trace_replay_status & TRACE_MARK_FW_START) {
                    mark_time_at_index_inlined(start_index, get_const_id(timer_id, ZONE_START));
                    profiler_control_buffer[TRACE_REPLAY_STATUS] = TRACE_MARK_KERNEL_START;
                }
#endif
            } else {
                if (trace_replay_status & TRACE_MARK_KERNEL_START) {
                    mark_time_at_index_inlined(start_index, get_const_id(timer_id, ZONE_START));
                    profiler_control_buffer[TRACE_REPLAY_STATUS] = TRACE_MARK_ALL_ENDS;
                }
            }
        } else {
            if constexpr (index == 0) {
                init_profiler();
            }
            mark_time_at_index_inlined(start_index, get_const_id(timer_id, ZONE_START));
        }
    }
    inline __attribute__((always_inline)) ~profileScopeGuaranteed() {
        if constexpr (TRACE_ON_TENSIX) {
            if (profiler_control_buffer[TRACE_REPLAY_STATUS] == TRACE_MARK_ALL_ENDS) {
                mark_time_at_index_inlined(end_index, get_const_id(timer_id, ZONE_END));
#if defined(COMPILE_FOR_BRISC)
                // Validate profiler_data_buffer in L1
                profiler_data_buffer[myRiscID].data[ID_HH] = 0x0;
#endif
            }
            if constexpr (index == 0) {
                profiler_control_buffer[DEVICE_BUFFER_END_INDEX_BR_ER] = wIndex;
            }
        } else {
            mark_time_at_index_inlined(end_index, get_const_id(timer_id, ZONE_END));
            if constexpr (index == 0) {
                finish_profiler();
            }
        }
    }
};

// Out-of-line accumulate main/main-child helpers: timer_id is runtime so all main zones share one begin/end per index,
// keeping BRISC text small. Workers append markers at growing wIndex (flushed when full, residual read via
// DRAM_AND_L1); dispatch cores keep the classic guaranteed-slot layout so their quick_push feed isn't split. index 0 =
// main/FW (owns init + flush), index 1 = main-child/KERNEL.
template <uint32_t index>
__attribute__((noinline)) bool main_accumulate_begin(uint32_t timer_id) {
#if defined(COMPILE_FOR_BRISC)
    // Dispatch-core coexistence is BRISC-only: keep the classic guaranteed-slot layout so the realtime quick_push feed
    // isn't split.
    if (profiler_control_buffer[PROFILER_DISPATCH_CORE] != 0) {
        constexpr uint32_t start_index = (2 * index * PROFILER_L1_MARKER_UINT32_SIZE) + GUARANTEED_MARKER_1_H;
        static_assert(start_index < CUSTOM_MARKERS);
        if constexpr (index == 0) {
            init_profiler();
        }
        mark_time_at_index_inlined(start_index, get_id(timer_id, ZONE_START));
        return false;
    }
#endif
    if constexpr (index == 0) {
        // wIndex is per-RISC (BSS-zeroed, set to CUSTOM_MARKERS by init), so 0 only before this RISC inits. RUN_COUNTER
        // can't guard: it's shared across RISCs.
        if (wIndex == 0) {
            init_profiler();
        } else if (profiler_control_buffer[DEVICE_BUFFER_END_INDEX_BR_ER + myRiscID] == 0) {
            // Aggregating RISC flushed us and zeroed our end index (reset sentinel); restart accumulation from the
            // optional region.
            wIndex = CUSTOM_MARKERS;
            stackSize = 0;
        }
    }
    if (bufferHasRoom()) {
        stackSize += PROFILER_L1_MARKER_UINT32_SIZE;
        mark_time_at_index_inlined(wIndex, get_id(timer_id, ZONE_START));
        wIndex += PROFILER_L1_MARKER_UINT32_SIZE;
        return true;
    }
    return false;
}

template <uint32_t index>
__attribute__((noinline)) void main_accumulate_end(uint32_t timer_id, bool start_marked) {
#if defined(COMPILE_FOR_BRISC)
    if (profiler_control_buffer[PROFILER_DISPATCH_CORE] != 0) {
        constexpr uint32_t end_index = (2 * index * PROFILER_L1_MARKER_UINT32_SIZE) + GUARANTEED_MARKER_2_H;
        static_assert(end_index < CUSTOM_MARKERS);
        mark_time_at_index_inlined(end_index, get_id(timer_id, ZONE_END));
        if constexpr (index == 0) {
            finish_profiler(/*do_accumulate=*/false);
        }
        return;
    }
#endif
    if (start_marked) {
        mark_time_at_index_inlined(wIndex, get_id(timer_id, ZONE_END));
        wIndex += PROFILER_L1_MARKER_UINT32_SIZE;
        stackSize -= PROFILER_L1_MARKER_UINT32_SIZE;
    }
    if constexpr (index == 0) {
        // Publish fill level; aggregating RISC flushes ALL to DRAM iff any is full. finish is the only DRAM push path
        // in worker accumulate mode.
        finish_profiler(/*do_accumulate=*/true);
    }
}

// Thin always-inline wrapper: heavy logic lives once in the helpers, so each site emits only two calls.
template <uint32_t timer_id, uint32_t index>
struct profileScopeMainAccumulate {
    bool start_marked = false;
    inline __attribute__((always_inline)) profileScopeMainAccumulate() {
        start_marked = main_accumulate_begin<index>(timer_id);
    }
    inline __attribute__((always_inline)) ~profileScopeMainAccumulate() {
        main_accumulate_end<index>(timer_id, start_marked);
    }
};

template <uint32_t timer_id, uint32_t index>
struct profileScopeAccumulate {
    uint64_t start_time = 0;

    static inline __attribute__((always_inline)) uint64_t read_wall_clock_64() {
#if defined(ARCH_QUASAR)
        return quasar_read_wall_clock_64();
#else
        uint32_t time_high, time_low;
        read_wall_clock(time_high, time_low);
        return ((uint64_t)time_high << 32) | time_low;
#endif
    }

    inline __attribute__((always_inline)) profileScopeAccumulate() {
        if constexpr (kernel_profiler::DO_SUM) {
            start_time = read_wall_clock_64();
        }
    }
    inline __attribute__((always_inline)) ~profileScopeAccumulate() {
        if constexpr (kernel_profiler::DO_SUM) {
            sumIDs[index] = timer_id;
            sums[index] += read_wall_clock_64() - start_time;
        }
    }
};

// performs quick push to DRAM if buffers appear full
template <DoingDispatch dispatch = DoingDispatch::NOT_DISPATCH>
inline __attribute__((always_inline)) void flush_to_dram_if_full(uint32_t additional_slots = 0) {
    if (not bufferHasRoom<dispatch>(additional_slots)) {
        quick_push();
    }
}

template <
    uint32_t data_id,
    DoingDispatch dispatch = DoingDispatch::NOT_DISPATCH,
    PacketTypes packet_type = kernel_profiler::PacketTypes::TS_DATA,
    typename... Args>
inline __attribute__((always_inline)) void timeStampedData(uint64_t data, Args... trailers) {
    constexpr uint32_t total_data_count = 1 + sizeof...(trailers);
    constexpr uint32_t expected_size = kernel_profiler::TimestampedDataSize<packet_type>::size;

    static_assert(
        expected_size == 0 || total_data_count == expected_size,
        "Number of arguments does not match expected size for this PacketType");

    // Total number of words to write: 2 for the marker + 2 for the data + 2 for each trailer
    constexpr uint32_t words_written = PROFILER_L1_MARKER_UINT32_SIZE * (2 + sizeof...(trailers));

    if (bufferHasRoom<dispatch>(words_written - 1)) {
        mark_time_at_index_inlined(wIndex, get_const_id(data_id, packet_type));
        wIndex += PROFILER_L1_MARKER_UINT32_SIZE;

        profiler_data_buffer[myRiscID].data[wIndex++] = data >> 32;
        profiler_data_buffer[myRiscID].data[wIndex++] = (data << 32) >> 32;

        ((profiler_data_buffer[myRiscID].data[wIndex++] = trailers >> 32,
          profiler_data_buffer[myRiscID].data[wIndex++] = (trailers << 32) >> 32),
         ...);
    }
}

template <DoingDispatch dispatch = DoingDispatch::NOT_DISPATCH>
inline __attribute__((always_inline)) void recordEvent(uint16_t event_id) {
    if (bufferHasRoom<dispatch>()) {
        mark_time_at_index_inlined(wIndex, get_id(event_id, TS_EVENT));
        wIndex += PROFILER_L1_MARKER_UINT32_SIZE;
    }
}

inline __attribute__((always_inline)) void increment_trace_count() {
    if constexpr (!TRACE_ON_TENSIX) {
        traceCount++;
        for (uint32_t riscID = 0; riscID < PROCESSOR_COUNT; riscID++) {
#if !defined(COMPILE_FOR_IDLE_ERISC)
            // Update every risc's trace ID
            profiler_data_buffer[riscID].data[ID_LH] =
                ((traceCount & PROFILER_ID_TRACE_MASK) << PROFILER_ID_TRACE_SHIFT) |
                (profiler_data_buffer[riscID].data[ID_LH] & PROFILER_ID_RISC_FLAT_FIELD_MASK);
#endif
        }
    }
}

__attribute__((noinline)) void trace_only_init() {
    if constexpr (TRACE_ON_TENSIX) {
        if (traceCount > 0) {
            quick_push();
        }
        traceCount++;
        set_host_counter(traceCount);
        profiler_control_buffer[TRACE_REPLAY_STATUS] = TRACE_MARK_FW_START;
        // Invalidate profiler_data_buffer in L1
        // As the start of profiler buffer ID_HH = 0x0
        // indicates valid profiler data
        profiler_data_buffer[myRiscID].data[ID_HH] = 0x80000000;
    }
}

}  // namespace kernel_profiler

#include "internal/profiler/noc_event_profiler.hpp"
#include "internal/profiler/perf_counters.hpp"
#include "internal/profiler/synchronization_event_profiler.hpp"

// Not dispatch
#if (!defined(DISPATCH_KERNEL))

#define DeviceZoneScopedN(name)                                                \
    DO_PRAGMA(message(PROFILER_MSG_NAME(name)));                               \
    auto constexpr hash = kernel_profiler::Hash16_CT(PROFILER_MSG_NAME(name)); \
    kernel_profiler::profileScope<hash> zone = kernel_profiler::profileScope<hash>();

// A zone that exists only when `active`, a constant expression (a template or compile-time arg): false
// compiles the zone out of the kernel entirely.
#define DeviceZoneScopedNIf(name, active)                                                                \
    DO_PRAGMA(message(PROFILER_MSG_NAME(name)));                                                         \
    auto constexpr hash = kernel_profiler::Hash16_CT(PROFILER_MSG_NAME(name));                           \
    kernel_profiler::profileScopeIf<hash, kernel_profiler::DoingDispatch::NOT_DISPATCH, (active)> zone = \
        kernel_profiler::profileScopeIf<hash, kernel_profiler::DoingDispatch::NOT_DISPATCH, (active)>();

#define DeviceTimestampedData(name, data)                                          \
    {                                                                              \
        DO_PRAGMA(message(PROFILER_MSG_NAME(name)));                               \
        auto constexpr hash = kernel_profiler::Hash16_CT(PROFILER_MSG_NAME(name)); \
        kernel_profiler::timeStampedData<hash>(data);                              \
    }

#define DeviceRecordEvent(event_id) kernel_profiler::recordEvent(event_id);

// Dispatch and enabled
#elif (defined(DISPATCH_KERNEL) && (PROFILE_KERNEL & PROFILER_OPT_DO_DISPATCH_CORES))

#define DeviceZoneScopedN(name)                                                          \
    DO_PRAGMA(message(PROFILER_MSG_NAME(name)));                                         \
    auto constexpr hash = kernel_profiler::Hash16_CT(PROFILER_MSG_NAME(name));           \
    kernel_profiler::profileScope<hash, kernel_profiler::DoingDispatch::DISPATCH> zone = \
        kernel_profiler::profileScope<hash, kernel_profiler::DoingDispatch::DISPATCH>();

#define DeviceZoneScopedNIf(name, active)                                                            \
    DO_PRAGMA(message(PROFILER_MSG_NAME(name)));                                                     \
    auto constexpr hash = kernel_profiler::Hash16_CT(PROFILER_MSG_NAME(name));                       \
    kernel_profiler::profileScopeIf<hash, kernel_profiler::DoingDispatch::DISPATCH, (active)> zone = \
        kernel_profiler::profileScopeIf<hash, kernel_profiler::DoingDispatch::DISPATCH, (active)>();

#define DeviceTimestampedData(name, data)                                                            \
    {                                                                                                \
        DO_PRAGMA(message(PROFILER_MSG_NAME(name)));                                                 \
        auto constexpr hash = kernel_profiler::Hash16_CT(PROFILER_MSG_NAME(name));                   \
        kernel_profiler::timeStampedData<hash, kernel_profiler::DoingDispatch::DISPATCH_META>(data); \
    }

#define DeviceRecordEvent(event_id) kernel_profiler::recordEvent<kernel_profiler::DoingDispatch::DISPATCH>(event_id);

// Dispatch but disabled
#else

#define DeviceZoneScopedN(name) (static_cast<void>(sizeof(name)))

#define DeviceZoneScopedNIf(name, active) (static_cast<void>(sizeof(name) + sizeof(active)))

#define DeviceTimestampedData(data_id, data) (static_cast<void>(sizeof(data_id) + sizeof(data)))

#define DeviceRecordEvent(event_id) (static_cast<void>(sizeof(event_id)))

#endif

#define DeviceValidateProfiler(condition) kernel_profiler::set_profiler_zone_valid(condition);

// Pick accumulating scope (workers) vs fixed-slot guaranteed scope (erisc/dispatch) for main/main-child zones; same
// gate as DO_ACCUMULATE.
#if (PROFILE_KERNEL & PROFILER_OPT_DO_ACCUMULATE) && !defined(DISPATCH_KERNEL) && !defined(COMPILE_FOR_ERISC) && \
    !defined(COMPILE_FOR_IDLE_ERISC) && !defined(COMPILE_FOR_AERISC)
#define PROFILER_MAIN_SCOPE kernel_profiler::profileScopeMainAccumulate
#else
#define PROFILER_MAIN_SCOPE kernel_profiler::profileScopeGuaranteed
#endif

#define DeviceZoneScopedMainN(name)                                            \
    DO_PRAGMA(message(PROFILER_MSG_NAME(name)));                               \
    auto constexpr hash = kernel_profiler::Hash16_CT(PROFILER_MSG_NAME(name)); \
    PROFILER_MAIN_SCOPE<hash, 0> zone = PROFILER_MAIN_SCOPE<hash, 0>();

#define DeviceZoneScopedMainChildN(name)                                       \
    DO_PRAGMA(message(PROFILER_MSG_NAME(name)));                               \
    auto constexpr hash = kernel_profiler::Hash16_CT(PROFILER_MSG_NAME(name)); \
    PROFILER_MAIN_SCOPE<hash, 1> zone = PROFILER_MAIN_SCOPE<hash, 1>();

#define DeviceZoneScopedSumN1(name)                                            \
    DO_PRAGMA(message(PROFILER_MSG_NAME(name)));                               \
    auto constexpr hash = kernel_profiler::Hash16_CT(PROFILER_MSG_NAME(name)); \
    kernel_profiler::profileScopeAccumulate<hash, 0> zone = kernel_profiler::profileScopeAccumulate<hash, 0>();

#define DeviceZoneScopedSumN2(name)                                            \
    DO_PRAGMA(message(PROFILER_MSG_NAME(name)));                               \
    auto constexpr hash = kernel_profiler::Hash16_CT(PROFILER_MSG_NAME(name)); \
    kernel_profiler::profileScopeAccumulate<hash, 1> zone = kernel_profiler::profileScopeAccumulate<hash, 1>();

#define DeviceZoneSetCounter(counter)                  \
    if constexpr (!kernel_profiler::TRACE_ON_TENSIX) { \
        kernel_profiler::set_host_counter(counter);    \
    }

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_ERISC) || defined(COMPILE_FOR_AERISC) || defined(COMPILE_FOR_DM)
#define DeviceProfilerInit()                          \
    if constexpr (kernel_profiler::TRACE_ON_TENSIX) { \
        kernel_profiler::init_profiler();             \
    }                                                 \
    kernel_profiler::traceCount = 0;
#else
#define DeviceProfilerInit()                          \
    if constexpr (kernel_profiler::TRACE_ON_TENSIX) { \
        kernel_profiler::init_profiler();             \
    }
#endif

#define DeviceTraceOnlyProfilerInit() kernel_profiler::trace_only_init();

#define DeviceIncrementTraceCount() kernel_profiler::increment_trace_count();

// Accumulate mode keeps only the zone-scope family + DeviceRecordEvent; compile out the rest to fit the
// size-constrained accumulate firmware.
#if (PROFILE_KERNEL & PROFILER_OPT_DO_ACCUMULATE) && !defined(DISPATCH_KERNEL)
#undef DeviceTimestampedData
#define DeviceTimestampedData(data_id, data) (static_cast<void>(sizeof(data_id) + sizeof(data)))
#undef DeviceZoneScopedSumN1
#define DeviceZoneScopedSumN1(name) (static_cast<void>(name))
#undef DeviceZoneScopedSumN2
#define DeviceZoneScopedSumN2(name) (static_cast<void>(name))
#undef DeviceZoneSetCounter
#define DeviceZoneSetCounter(counter) (static_cast<void>(sizeof(counter)))
#undef DeviceValidateProfiler
#define DeviceValidateProfiler(condition) (static_cast<void>(sizeof(condition)))
#endif

#else

// The void(sizeof(FOO)) idiom (a) ensures FOO is syntactically and
// semantically sane and (b) means that we avoid 'var-set-but-unused'
// diagnostics, if the only use of a particular var is here.  The
// sizeof argument is processed in a non-evaluating context -- no code
// is generated.
#define DeviceValidateProfiler(condition) (static_cast<void>(sizeof(condition)))

#define DeviceZoneScopedMainN(name) (static_cast<void>(name))

#define DeviceZoneScopedMainChildN(name) (static_cast<void>(name))

#define DeviceZoneScopedN(name) (static_cast<void>(name))

#define DeviceZoneScopedNIf(name, active) (static_cast<void>(name), static_cast<void>(sizeof(active)))

#define DeviceZoneScopedSumN1(name) (static_cast<void>(name))

#define DeviceZoneScopedSumN2(name) (static_cast<void>(name))

#define DeviceTraceOnlyProfilerInit()

#define DeviceZoneSetCounter(counter) (static_cast<void>(sizeof(counter)))

#define DeviceTimestampedData(data_id, data) (static_cast<void>(sizeof(data_id) + sizeof(data)))

#define DeviceRecordEvent(event_id) (static_cast<void>(sizeof(event_id)))

#define DeviceProfilerInit()

#define DeviceIncrementTraceCount()

// null macros when noc tracing is disabled
#define RECORD_NOC_EVENT_WITH_ADDR(type, local_addr, noc_addr, num_bytes, vc, posted, noc)
#define RECORD_NOC_EVENT_WITH_ID(type, local_addr, noc_id, addrgen, offset, num_bytes, vc, posted, noc)
#define RECORD_NOC_EVENT(type, posted, noc)
#define NOC_TRACE_QUICK_PUSH_IF_LINKED(cmd_buf, linked)

// null macros when noc debugging is disabled
#define RECORD_SCOPED_LOCK_EVENT(event_type, locked_address_base, num_bytes)

// null macros when perf counters are disabled
#define StartPerfCounters()
#define StopPerfCounters()
#define RecordPerfCounters()

#define SYNC_WAIT(name, key) (static_cast<void>(sizeof(key)))
#define SYNC_WAIT_ZONE(name)
#define SYNC_WAIT_KEY(name, key) (static_cast<void>(sizeof(key)))
#define SYNC_SIGNAL(name, key) (static_cast<void>(sizeof(key)))
#define SYNC_SIGNAL_NOC_ADDR(name, addr, noc) (static_cast<void>(sizeof(addr) + sizeof(noc)))

#endif
#endif
