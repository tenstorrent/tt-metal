// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "internal/firmware_common.h"
#include "internal/risc_attribs.h"
#include "internal/hw_thread.h"
#include "internal/tt-2xx/risc_common.h"
#include "api/debug/waypoint.h"
#include "api/debug/ring_buffer.h"
#include "api/debug/device_print.h"
#include "api/debug/assert.h"
#include "internal/debug/stack_usage.h"
#include "api/kernel_thread_globals.h"
#include "internal/tt-2xx/quasar/overlay/rocc_instructions.hpp"
#include "hostdev/dev_msgs.h"
#include "api/debug/kernel_profiler.hpp"

#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
#include "internal/tt-2xx/quasar/cache.h"
#endif

#include <cstddef>

#if defined(PROFILE_KERNEL)
namespace kernel_profiler {
thread_local uint32_t wIndex __attribute__((used));
thread_local uint32_t stackSize __attribute__((used));
thread_local uint32_t sums[SUM_COUNT] __attribute__((used));
thread_local uint32_t sumIDs[SUM_COUNT] __attribute__((used));
uint32_t traceCount __attribute__((used));
}  // namespace kernel_profiler
#endif

uint8_t noc_index;

uint32_t noc_reads_num_issued[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_writes_num_issued[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_writes_acked[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_atomics_acked[NUM_NOCS] __attribute__((used));
uint32_t noc_posted_writes_num_issued[NUM_NOCS] __attribute__((used));
#if defined(NOC_API_V1)
uint32_t noc_cmd_buf_lock[NOC_NUM_CMD_BUFS] __attribute__((used));
#endif

uint8_t my_x[NUM_NOCS] __attribute__((used));
uint8_t my_y[NUM_NOCS] __attribute__((used));
uint8_t my_logical_x_ __attribute__((used));
uint8_t my_logical_y_ __attribute__((used));

thread_local uint32_t hw_thread_idx __attribute__((used));
thread_local uint32_t tt_l1_ptr* rta_l1_base __attribute__((used));
thread_local uint32_t tt_l1_ptr* crta_l1_base __attribute__((used));
thread_local uint32_t tt_l1_ptr* sem_l1_base[ProgrammableCoreType::COUNT] __attribute__((used));

#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT)
thread_local uint32_t rta_count __attribute__((used));
thread_local uint32_t crta_count __attribute__((used));
#endif

bank_noc_xy_t dram_bank_to_noc_xy[NUM_NOCS][NUM_DRAM_BANKS] __attribute__((used));
bank_noc_xy_t l1_bank_to_noc_xy[NUM_NOCS][NUM_L1_BANKS] __attribute__((used));
int32_t bank_to_dram_offset[NUM_DRAM_BANKS] __attribute__((used));
int32_t bank_to_l1_offset[NUM_L1_BANKS] __attribute__((used));

volatile KernelBarrier g_kernel_barrier[NUM_KERNEL_BARRIERS] __attribute__((used));

// Each CCE of an HSIO tile is its own core with its own firmware build, linked into the CCE's SRAM at its native
// address (ETH_CCE_LOCAL_BASE: 0 for CCE0, 4 MiB for CCE1). The sibling CCE's SRAM is MEM_IERISC_PEER_CCE_BASE.
// Uncached alias. L2 does not snoop the host's NOC->TL1 writes, so a cached read of the go
// message would spin on the stale line the previous iteration left behind.
inline tt_l1_ptr mailboxes_t* ierisc_mailboxes() {
    return (tt_l1_ptr mailboxes_t*)(MEM_IERISC_MAILBOX_BASE + MEM_L1_UNCACHED_BASE);
}

inline tt_l1_ptr subordinate_map_t* ierisc_subordinate_sync() {
    return (tt_l1_ptr subordinate_map_t*)(MEM_IERISC_MAILBOX_BASE + MEM_L1_UNCACHED_BASE +
                                          offsetof(mailboxes_t, subordinate_sync));
}

#define mailboxes (ierisc_mailboxes())
#define subordinate_sync (ierisc_subordinate_sync())

inline __attribute__((always_inline)) volatile uint8_t* subordinate_sync_slot(uint32_t hartid) {
    return (volatile uint8_t*)&(subordinate_sync->dm1) + hartid - 1;
}

inline __attribute__((always_inline)) void signal_subordinate_completion() {
    uint32_t hartid = internal_::get_hw_thread_idx();
    *subordinate_sync_slot(hartid) = RUN_SYNC_MSG_DONE;
}

inline void invalidate_kernel_binary_l2_cache(
    uintptr_t kernel_lma, launch_msg_t* launch_msg, uint32_t processor_index) {
    uint32_t kernel_size = launch_msg->kernel_config.kernel_text_size[processor_index];
    if (kernel_size == 0) {
        return;
    }
    invalidate_l2_cache_range(kernel_lma, kernel_size);
}

inline void start_subordinate_kernel_run_early(uint32_t enables) __attribute__((used));
inline void start_subordinate_kernel_run_early(uint32_t enables) {
    for (uint32_t i = 1; i < PROCESSOR_COUNT; i++) {
        if (enables & (1u << i)) {
            *subordinate_sync_slot(i) = RUN_SYNC_MSG_GO;
        }
    }
}

inline void wait_subordinates() {
    WAYPOINT("NTW");
    subordinate_sync->padding = 0;
    while (subordinate_sync->allDMs != RUN_SYNC_MSG_ALL_SUBORDINATES_DMS_DONE) {
    }
    WAYPOINT("NTD");
}

extern "C" uint32_t _start1() {
    // Raw read: hw_thread_idx has not been filled yet, and do_thread_crt1() below zeroes the .tbss
    // it lives in, so caching it any earlier would just be discarded.
    uint32_t hartid = internal_::read_hw_thread_idx();
    configure_csr();
    if (hartid == 0) {
        extern uint32_t __ldm_data_start[];
        do_crt1(__ldm_data_start);
        WATCHER_RING_BUFFER_INIT();
        zero_semaphore_regions();
        DEVICE_PRINT_INITIALIZE_LOCK();
        mailboxes->fw_shared_globals_ready[hartid] = SHARED_GLOBALS_READY_GO;
    }
    extern uint32_t __ldm_tdata_init[];
    do_thread_crt1(__ldm_tdata_init);
    internal_::init_hw_thread_idx();
    while (mailboxes->fw_shared_globals_ready[0] != SHARED_GLOBALS_READY_GO) {
    }
    WAYPOINT("I");

    my_logical_x_ = mailboxes->core_info.absolute_logical_x;
    my_logical_y_ = mailboxes->core_info.absolute_logical_y;
    noc_index = 0;
    setup_isr_csrs();

    if (hartid > 0) {
        signal_subordinate_completion();
        while (1) {
            WAYPOINT("W1");
            while (*subordinate_sync_slot(hartid) != RUN_SYNC_MSG_GO &&
                   *subordinate_sync_slot(hartid) != RUN_SYNC_MSG_LOAD) {
                asm("nop; nop; nop; nop; nop");
            }
            uint32_t launch_msg_rd_ptr = mailboxes->launch_msg_rd_ptr;
            launch_msg_t* launch_msg = &mailboxes->launch[launch_msg_rd_ptr];
            firmware_config_init(mailboxes, ProgrammableCoreType::IDLE_ETH, hartid);
            WAYPOINT("NAW");
            while (!ncrisc_noc_nonposted_atomics_flushed(noc_index)) {
            }
            WAYPOINT("NAD");
            overlay_cmd_buff_init(MEM_NOC_ATOMIC_RET_VAL_ADDR);
            WAYPOINT("R1");
            while (*subordinate_sync_slot(hartid) != RUN_SYNC_MSG_GO) {
                asm("nop; nop; nop; nop; nop");
            }
            uintptr_t kernel_lma = launch_msg->kernel_config.kernel_text_offset[hartid];
            invalidate_kernel_binary_l2_cache(kernel_lma, launch_msg, hartid);
            WAYPOINT("L1");
            invalidate_l1_icache();
            WAYPOINT("I1");
            {
                DeviceZoneScopedMainN("ERISC-FW");
                auto stack_free = reinterpret_cast<uint32_t (*)()>(kernel_lma)();
                record_stack_usage(stack_free);
            }
            WAYPOINT("D1");
            DEVICE_PRINT_KERNEL_FINISHED();
            *subordinate_sync_slot(hartid) = RUN_SYNC_MSG_DONE;
        }
    }

    risc_init();
    noc_bank_table_init(MEM_L1_UNCACHED_BASE + MEM_IERISC_BANK_TO_NOC_SCRATCH);
    noc_init(MEM_NOC_ATOMIC_RET_VAL_ADDR);
    for (uint32_t n = 0; n < NUM_NOCS; n++) {
        noc_local_state_init(n);
    }
    // Disabled on the CCE until hardware confirms where the throttler registers are; on the emulator they
    // read back filler values.
    // #if WATCHER_ASSERT_ENABLED
    //     ASSERT(noc_throttler_at_reset());
    // #endif

    mailboxes->launch_msg_rd_ptr = 0;
    wait_subordinates();
    mailboxes->go_messages[0].slot[0].signal = RUN_MSG_DONE;

    DeviceProfilerInit();
    while (1) {
        WAYPOINT("GW");
        while (mailboxes->go_messages[0].slot[0].signal != RUN_MSG_GO) {
        }
        // GO can become visible before earlier inbound writes have committed to L1.
        asm volatile("fence" ::: "memory");
        NOC_FENCE();
        asm volatile("fence" ::: "memory");
        WAYPOINT("GD");

        {
            DeviceZoneScopedMainN("ERISC-FW");
            uint32_t launch_msg_rd_ptr = mailboxes->launch_msg_rd_ptr;
            launch_msg_t* launch_msg = &mailboxes->launch[launch_msg_rd_ptr];
            ASSERT(launch_msg->kernel_config.mode == DISPATCH_MODE_HOST);
            uint32_t enables = launch_msg->kernel_config.enables;
            DeviceValidateProfiler(enables);
            DeviceZoneSetCounter(launch_msg->kernel_config.host_assigned_id);
            firmware_config_init(mailboxes, ProgrammableCoreType::IDLE_ETH, hartid);
            // A stale GO from the previous launch would release subordinate harts before thread 0 finishes CRT.
            for (uint32_t i = 0; i < MaxNumKernels; i++) {
                mailboxes->shared_globals_ready[i] = SHARED_GLOBALS_READY_WAIT;
            }
            start_subordinate_kernel_run_early(enables);
            WAYPOINT("NAW");
            while (!ncrisc_noc_nonposted_atomics_flushed(noc_index)) {
            }
            WAYPOINT("NAD");
            overlay_cmd_buff_init(MEM_NOC_ATOMIC_RET_VAL_ADDR);

            WAYPOINT("R");
            if (enables & (1u << hartid)) {
                uintptr_t kernel_lma = launch_msg->kernel_config.kernel_text_offset[hartid];
                invalidate_kernel_binary_l2_cache(kernel_lma, launch_msg, hartid);
                WAYPOINT("RL");
                invalidate_l1_icache();
                WAYPOINT("RI");
                auto stack_free = reinterpret_cast<uint32_t (*)()>(kernel_lma)();
                record_stack_usage(stack_free);
            }
            WAYPOINT("D");
            DEVICE_PRINT_KERNEL_FINISHED();

            wait_subordinates();
        }
        mailboxes->go_messages[0].slot[0].signal = RUN_MSG_DONE;
        WAYPOINT("GW");
    }

    return 0;
}
