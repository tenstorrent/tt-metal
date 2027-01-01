// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "risc_common.h"
#include "noc.h"
#include "noc_overlay_parameters.h"
#include "ckernel_structs.h"
#include "stream_io_map.h"
#include "c_tensix_core.h"
#include "tdma_xmov.h"
#include "noc_nonblocking_api.h"
#include "internal/firmware_common.h"
#include "api/debug/kernel_profiler.hpp"
#include "hostdev/dev_msgs.h"
#include "internal/risc_attribs.h"
#include "internal/circular_buffer_interface.h"
#include "internal/ethernet/dataflow_api.h"
#include "internal/ethernet/tunneling.h"
#include "dev_mem_map.h"
#include "eth_fw_api.h"
#include "internal/ethernet/erisc.h"
#include "internal/ethernet/eth_fw_stage.h"

#include "internal/debug/watcher_common.h"
#include "internal/hw_thread.h"
#include "api/debug/waypoint.h"
#include "api/debug/device_print.h"

uint8_t noc_index;
// Renamed to kg_noc_mode to avoid conflict with noc_mode in dataflow_api_comon
// noc_mode is the same for all erisc kernels in the program
uint8_t kg_noc_mode;

uint32_t noc_reads_num_issued[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_writes_num_issued[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_writes_acked[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_atomics_acked[NUM_NOCS] __attribute__((used));
uint32_t noc_posted_writes_num_issued[NUM_NOCS] __attribute__((used));

uint32_t tt_l1_ptr* rta_l1_base __attribute__((used));
uint32_t tt_l1_ptr* crta_l1_base __attribute__((used));
uint32_t tt_l1_ptr* sem_l1_base[ProgrammableCoreType::COUNT] __attribute__((used));

#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT)
uint32_t rta_count __attribute__((used));
uint32_t crta_count __attribute__((used));
#endif

uint8_t my_x[NUM_NOCS] __attribute__((used));
uint8_t my_y[NUM_NOCS] __attribute__((used));
uint8_t my_logical_x_ __attribute__((used));
uint8_t my_logical_y_ __attribute__((used));
uint8_t my_relative_x_ __attribute__((used));
uint8_t my_relative_y_ __attribute__((used));

// These arrays are stored in local memory of FW, but primarily used by the kernel which shares
// FW symbols. Hence mark these as 'used' so that FW compiler doesn't optimize it out.
bank_noc_xy_t dram_bank_to_noc_xy[NUM_NOCS][NUM_DRAM_BANKS] __attribute__((used));
bank_noc_xy_t l1_bank_to_noc_xy[NUM_NOCS][NUM_L1_BANKS] __attribute__((used));
int32_t bank_to_dram_offset[NUM_DRAM_BANKS] __attribute__((used));
int32_t bank_to_l1_offset[NUM_L1_BANKS] __attribute__((used));

CBInterface cb_interface[NUM_CIRCULAR_BUFFERS] __attribute__((used));

#if defined(PROFILE_KERNEL)
namespace kernel_profiler {
uint32_t wIndex __attribute__((used));
uint32_t stackSize __attribute__((used));
uint32_t sums[SUM_COUNT] __attribute__((used));
uint32_t sumIDs[SUM_COUNT] __attribute__((used));
uint32_t traceCount __attribute__((used));
}  // namespace kernel_profiler
#endif

void set_deassert_addresses() {
#if defined(ENABLE_2_ERISC_MODE)
    WRITE_REG(SUBORDINATE_AERISC_RESET_PC, MEM_SUBORDINATE_AERISC_FIRMWARE_BASE);
#endif
}

inline void run_subordinate_eriscs(uint32_t enables) {
#if defined(ENABLE_2_ERISC_MODE)
    tt_l1_ptr subordinate_map_t* const subordinate_sync = (subordinate_map_t*)mailboxes->subordinate_sync.map;
    // List of subordinate eriscs to run
    if (enables & (1u << static_cast<std::underlying_type<EthProcessorTypes>::type>(EthProcessorTypes::DM1))) {
        subordinate_sync->dm1 = RUN_SYNC_MSG_GO;
    }
#endif
}

inline void wait_subordinate_eriscs() {
#if defined(ENABLE_2_ERISC_MODE)
    WAYPOINT("SEW");
    tt_l1_ptr subordinate_map_t* const subordinate_sync = (subordinate_map_t*)mailboxes->subordinate_sync.map;
    do {
        invalidate_l1_cache();
        // If the subordinate is using dynamic NOC mode, it may use NOC0 but we don't need to sync the counters
        // as they are in a shared L1 region with base firmware
        internal_::risc_context_switch(kg_noc_mode == DM_DYNAMIC_NOC);
    } while (subordinate_sync->all != RUN_SYNC_MSG_ALL_SUBORDINATES_DONE);
    WAYPOINT("SED");
#endif
}

// Copy from init scratch space to local memory
inline void initialize_local_memory() {
    uint32_t* data_image = (uint32_t*)MEM_AERISC_INIT_LOCAL_L1_BASE_SCRATCH;
    extern uint32_t __ldm_data_start[];
    extern uint32_t __ldm_data_end[];
    l1_to_local_mem_copy(__ldm_data_start, data_image, l1_word_count_from_range(__ldm_data_start, __ldm_data_end));
}

#define STR(x) #x
#define STRINGIFY(s) STR(s)
#define MEM_ERISC_HALT_STACK_MAILBOX_ADDRESS (MEM_AERISC_MAILBOX_BASE + 4)
#define COPY_WORDS(src, dst, size) \
    "li   t0, " STRINGIFY(src) "\n\t"            \
    "li   t1, " STRINGIFY(dst) "\n\t"            \
    "li   t2, " STRINGIFY((size) / 4) "\n\t"     \
    "0:\n\t"                                     \
    "lw   t3, 0(t0)\n\t"                         \
    "sw   t3, 0(t1)\n\t"                         \
    "addi t0, t0, 4\n\t"                         \
    "addi t1, t1, 4\n\t"                         \
    "addi t2, t2, -1\n\t"                        \
    "bnez t2, 0b\n\t"
// Base firmware keeps its variables at the start of local memory and its stack at the end
#define MEM_BASE_FW_STACK (MEM_LOCAL_BASE + MEM_ERISC_LOCAL_SIZE - MEM_AERISC_BASE_FW_STACK_SIZE)
#define MEM_BASE_FW_STACK_COPY (MEM_AERISC_BASE_FW_STATE_BASE + MEM_ERISC_BASE_FW_LOCAL_SIZE)

extern "C" __attribute__((naked, used)) void resume_from_reset() {
    __asm__ volatile(
        // Restore the local memory of base firmware from L1
	    ".option push\n"
        ".option norelax\n"
        COPY_WORDS(MEM_AERISC_BASE_FW_STATE_BASE, MEM_LOCAL_BASE, MEM_ERISC_BASE_FW_LOCAL_SIZE)
        COPY_WORDS(MEM_BASE_FW_STACK_COPY, MEM_BASE_FW_STACK, MEM_AERISC_BASE_FW_STACK_SIZE)
        "lw  sp, " STRINGIFY(MEM_ERISC_HALT_STACK_MAILBOX_ADDRESS) "( zero )\n"
        // Restore contents of callee-saved registers from the stack.
        "lw  ra, 0 * 4( sp )\n"
        "lw  s0, 1 * 4( sp )\n"
        "lw  s1, 2 * 4( sp )\n"
        "lw  s2, 3 * 4( sp )\n"
        "lw  s3, 4 * 4( sp )\n"
        "lw  s4, 5 * 4( sp )\n"
        "lw  s5, 6 * 4( sp )\n"
        "lw  s6, 7 * 4( sp )\n"
        "lw  s7, 8 * 4( sp )\n"
        "lw  s8, 9 * 4( sp )\n"
        "lw  s9, 10 * 4( sp )\n"
        "lw  s10, 11 * 4( sp )\n"
        "lw  s11, 12 * 4( sp )\n"
        "lw gp, 13 * 4( sp )\n"
        ".option pop\n"
        "addi sp, sp, (16 * 4)\n"
        "ret\n"
    );
}

// After running the base firmware, some core state (for erisc0) seems broken, so jumps into the kernel may occasionally
// hang. Resetting the core fixes the issue. We need to save all the GPR and local memory to L1, because local memory is
// cleared on reset. ERISC1 is responsible for triggering the reset, which will start execution in resume_from_reset.
extern "C" __attribute__((naked)) void enter_reset(void) {
    __asm__ volatile(
        // Save contents to stack
        "addi sp, sp, -(16 * 4)\n"
        "sw ra, 0 * 4( sp )\n"
        "sw s0, 1 * 4( sp )\n"
        "sw s1, 2 * 4( sp )\n"
        "sw s2, 3 * 4( sp )\n"
        "sw s3, 4 * 4( sp )\n"
        "sw s4, 5 * 4( sp )\n"
        "sw s5, 6 * 4( sp )\n"
        "sw s6, 7 * 4( sp )\n"
        "sw s7, 8 * 4( sp )\n"
        "sw s8, 9 * 4( sp )\n"
        "sw s9, 10 * 4( sp )\n"
        "sw s10, 11 * 4( sp )\n"
        "sw s11, 12 * 4( sp )\n"
        "sw gp, 13 * 4( sp )\n"

        // Copy the local memory of base firmware to L1, because local memory is cleared on reset. There is a register
        // that in theory can be set to prevent resetting the core from clearing local memory, but the hardware doesn't
        // support it.
        COPY_WORDS(MEM_LOCAL_BASE, MEM_AERISC_BASE_FW_STATE_BASE, MEM_ERISC_BASE_FW_LOCAL_SIZE)
        COPY_WORDS(MEM_BASE_FW_STACK, MEM_BASE_FW_STACK_COPY, MEM_AERISC_BASE_FW_STACK_SIZE)

        // Store stack pointer to allow restoring after reset.
        "sw sp, " STRINGIFY(MEM_ERISC_HALT_STACK_MAILBOX_ADDRESS) "( zero )\n"
        // Infinite loop to prevent the core from continuing execution.
        "done_loop:\n"
        "j done_loop\n"
    );
}

#if defined(ENABLE_2_ERISC_MODE)
// Called by active_erisc-crt0 before it returns to base firmware
void __attribute__((noinline)) on_erisc_exit() {
    mailboxes->ncrisc_halt.resume_addr = 0;
    set_eth_fw_stage(ETH_FW_STAGE_BASE_FW);
}

// Resets this core and returns false. If the host resets it again, because a kernel hangs, this returns a second time,
// with true, and the caller goes back to base firmware.
bool __attribute__((noinline)) reset_erisc0() {
    WAYPOINT("I");
    set_eth_fw_stage(ETH_FW_STAGE_FW_INIT);
    configure_csr();
    disable_interrupts();
    {
        tt_l1_ptr subordinate_map_t* const subordinate_sync = (subordinate_map_t*)mailboxes->subordinate_sync.map;
        subordinate_sync->all = RUN_SYNC_MSG_ALL_SUBORDINATES_DONE;
        subordinate_sync->dm1 = RUN_SYNC_MSG_INIT;
    }
    set_deassert_addresses();
    deassert_all_reset();

    WRITE_REG(AERISC_RESET_PC, (uint32_t)(void*)resume_from_reset);
    enter_reset();
    if (mailboxes->ncrisc_halt.resume_addr != 0) {
        return true;
    }
    // Tells the host that it may reset this core, see restart_hung_erisc0 in llrt.cpp
    mailboxes->ncrisc_halt.resume_addr = (uint32_t)(void*)resume_from_reset;
    return false;
}
#endif

int __attribute__((noinline)) main(void) {
#if !defined(ENABLE_2_ERISC_MODE)
    WAYPOINT("I");
    set_eth_fw_stage(ETH_FW_STAGE_FW_INIT);
    configure_csr();
    disable_interrupts();
#endif
    initialize_local_memory();
    noc_bank_table_init(MEM_AERISC_BANK_TO_NOC_SCRATCH);

    update_next_link_status_check_timestamp();
    aerisc_ptp_trace_entry();

    noc_index = PHYSICAL_AERISC_ID;
    my_logical_x_ = mailboxes->core_info.absolute_logical_x;
    my_logical_y_ = mailboxes->core_info.absolute_logical_y;

    risc_init();

#if defined(ENABLE_2_ERISC_MODE)
    // ERISC firmware >= 1.7.2 has already done this step. But on older firmware versions we need to do it here
    // and it will write to an "unused" region in base firmware.
    dynamic_noc_local_state_init();
#endif

    kg_noc_mode = DM_DEDICATED_NOC;
#if defined(ENABLE_2_ERISC_MODE)
    noc_init(MEM_NOC_ATOMIC_RET_VAL_ADDR);
    for (uint32_t n = 0; n < NUM_NOCS; n++) {
        noc_local_state_init(n);
    }
    noc_clear_all_packet_tags();
    ncrisc_noc_full_sync();
#else
    static_assert(PHYSICAL_AERISC_ID == 1);
    // Base FW on ERISC0 uses NoC0 concurrently, so only touch our own NoC.
    noc_init_one(PHYSICAL_AERISC_ID, MEM_NOC_ATOMIC_RET_VAL_ADDR);
    noc_local_state_init(PHYSICAL_AERISC_ID);
    noc_clear_packet_tags(PHYSICAL_AERISC_ID);
    ncrisc_noc_sync(PHYSICAL_AERISC_ID);
#endif
    uint8_t prev_noc_mode = DM_DEDICATED_NOC;

    DEVICE_PRINT_INITIALIZE_LOCK();
    wait_subordinate_eriscs();
    flag_disable[0] = 1;
    mailboxes->go_messages[0].slot[0].signal = RUN_MSG_DONE;
    mailboxes->launch_msg_rd_ptr = 0;  // Initialize the rdptr to 0

    // Add an invalidate before the first read of mailboxes->go_messages[0].slot[0].signal
    invalidate_l1_cache();

    DeviceProfilerInit();
    while (1) {
        // Wait...
        WAYPOINT("GW");
        set_eth_fw_stage(ETH_FW_STAGE_FW_LOOP);

        uint8_t go_message_signal = RUN_MSG_DONE;
        while ((go_message_signal = mailboxes->go_messages[0].slot[0].signal) != RUN_MSG_GO) {
            invalidate_l1_cache();

            // While the go signal for kernel execution is not sent, check if the worker was signalled
            // to reset its launch message read pointer.
            if (flag_disable[0] != 1) {
                aerisc_ptp_trace_exit();
                set_eth_fw_stage(ETH_FW_STAGE_BASE_FW);
                return 0;
            } else if (go_message_signal == RUN_MSG_RESET_READ_PTR_FROM_HOST) {
                // Host-driven (slow dispatch) read-pointer reset. The dispatcher-driven resets
                // (RUN_MSG_RESET_READ_PTR / RUN_MSG_REPLAY_TRACE) and the done notify were removed
                // with fast dispatch to ethernet.
                mailboxes->launch_msg_rd_ptr = 0;
            } else {
                internal_::risc_context_switch();
            }
        }
        WAYPOINT("GD");

        {
            // Only include this iteration in the device profile if the launch message is valid. This is because all
            // workers get a go signal regardless of whether they're running a kernel or not. We don't want to profile
            // "invalid" iterations.
            DeviceZoneScopedMainN("ERISC-FW");
            uint32_t launch_msg_rd_ptr = mailboxes->launch_msg_rd_ptr;
            launch_msg_t* launch_msg_address = &(mailboxes->launch[launch_msg_rd_ptr]);
#if defined(PROFILE_STREAMING)
            // The streaming profiler publishes this launch's zones only after this call validates the launch.
            DeviceValidateProfiler(launch_msg_address->kernel_config.enables);
#endif

            DeviceZoneSetCounter(launch_msg_address->kernel_config.host_assigned_id);

            // Host side guarantees that if active_erisc is running on ERISC1 (single ERISC mode),
            // the noc_index will be NOC_1 which ensures no conflict with base firmware running concurrently on ERISC0
            //
            // cmd_buf allocation is determined based on the physical ERISC index in tt_metal/hw/inc/dataflow_cmd_bufs.h
            // ERISC0 is BRISC, ERISC1 is NCRISC.
            //
            kg_noc_mode = launch_msg_address->kernel_config.brisc_noc_mode;
            noc_index = launch_msg_address->kernel_config.brisc_noc_id;
            my_relative_x_ = my_logical_x_ - launch_msg_address->kernel_config.sub_device_origin_x;
            my_relative_y_ = my_logical_y_ - launch_msg_address->kernel_config.sub_device_origin_y;

            if (kg_noc_mode == DM_DEDICATED_NOC) {
                if (prev_noc_mode != kg_noc_mode) {
                    noc_init(MEM_NOC_ATOMIC_RET_VAL_ADDR);
                }
                noc_local_state_init(noc_index);
            } else {
                if (prev_noc_mode != kg_noc_mode) {
                    dynamic_noc_init();
                }
                dynamic_noc_local_state_init();
            }
            prev_noc_mode = kg_noc_mode;

            uint32_t enables = launch_msg_address->kernel_config.enables;
            run_subordinate_eriscs(enables);

            constexpr int index = static_cast<std::underlying_type<EthProcessorTypes>::type>(EthProcessorTypes::DM0);
            if (enables & (1u << index)) {
                WAYPOINT("R");
                set_eth_fw_stage(ETH_FW_STAGE_KERNEL);

                manually_flush_icache();
                uint32_t kernel_config_base =
                    firmware_config_init(mailboxes, ProgrammableCoreType::ACTIVE_ETH, internal_::get_hw_thread_idx());
                uint32_t kernel_lma =
                    kernel_config_base +
                    mailboxes->launch[mailboxes->launch_msg_rd_ptr].kernel_config.kernel_text_offset[index];
                reinterpret_cast<void (*)()>(kernel_lma)();
                set_eth_fw_stage(ETH_FW_STAGE_FW_LOOP);
                WAYPOINT("D");
            }

            wait_subordinate_eriscs();
            mailboxes->go_messages[0].slot[0].signal = RUN_MSG_DONE;
            DEVICE_PRINT_KERNEL_FINISHED();
            // Fast dispatch to ethernet is removed: no dispatcher done-notify / launch-ring advance.
            // Slow (host) dispatch polls go_messages[0].slot[0].signal and manages the read pointer itself.
        }
    }

    // Getting here is an invalid state
    return 0;
}
