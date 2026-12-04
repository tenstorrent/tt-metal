// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "internal/firmware_common.h"
// #include "risc_common.h"
#include "internal/risc_attribs.h"
#include "internal/debug/watcher_common.h"
#include "internal/hw_thread.h"
#include "api/debug/waypoint.h"
#include "api/debug/dprint.h"
#include "api/debug/ring_buffer.h"
#include "internal/debug/stack_usage.h"
#include "internal/debug/sanitize.h"
#include "internal/tt-2xx/dataflow_buffer/dataflow_buffer_init.h"
#include "internal/tt-2xx/dataflow_buffer/dataflow_buffer_finish.h"
#include "internal/tt-2xx/quasar/overlay/rocc_instructions.hpp"
#include "hostdev/dev_msgs.h"
#include "api/debug/kernel_profiler.hpp"
#include "internal/profiler/perf_counters.hpp"
#include "internal/profiler/riscv_pmc.hpp"
#include "internal/profiler/tile_counters.hpp"
#include "api/kernel_thread_globals.h"
#include "internal/tt-2xx/machine_external_interrupts.h"
#include "internal/quiesce_common.h"
#include "internal/tt-2xx/quasar/noc_quiesce.h"
#include "internal/tt-2xx/worker_go_signalling.h"
// The TensorAccessor address-generator path (internal/tensor/generated_noc_addr.h) only exists with the ATT backend,
// and ttsim doesn't model the address generators.
#if defined(NOC_ATT_ENABLED) && !defined(TT_METAL_TTSIM)
#define DM_RESET_ADDRGENS 1
#include "internal/tt-2xx/quasar/overlay/addrgen_api.hpp"
#endif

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
constexpr uint8_t noc_mode = DM_DEDICATED_NOC;

constexpr uint32_t RISCV_IC_TRISC3_MASK = 0x1;
constexpr uint32_t RISCV_IC_TRISC2_MASK = 0x2;
constexpr uint32_t RISCV_IC_TRISC1_MASK = 0x4;
constexpr uint32_t RISCV_IC_TRISC0_MASK = 0x8;
constexpr uint32_t RISCV_IC_TRISC_ALL_MASK =
    RISCV_IC_TRISC0_MASK | RISCV_IC_TRISC1_MASK | RISCV_IC_TRISC2_MASK | RISCV_IC_TRISC3_MASK;

uint8_t my_x[NUM_NOCS] __attribute__((used));
uint8_t my_y[NUM_NOCS] __attribute__((used));
uint8_t my_logical_x_ __attribute__((used));
uint8_t my_logical_y_ __attribute__((used));
uint8_t my_relative_x_ __attribute__((used));
uint8_t my_relative_y_ __attribute__((used));

uint32_t noc_reads_num_issued[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_writes_num_issued[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_writes_acked[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_atomics_acked[NUM_NOCS] __attribute__((used));
uint32_t noc_posted_writes_num_issued[NUM_NOCS] __attribute__((used));
#if defined(NOC_API_V1)
uint32_t noc_cmd_buf_lock[NOC_NUM_CMD_BUFS] __attribute__((used));
#endif

// temporary for things to build
thread_local CBInterface cb_interface[NUM_CIRCULAR_BUFFERS] __attribute__((used));

thread_local uint32_t hw_thread_idx __attribute__((used));
thread_local uint32_t tt_l1_ptr* rta_l1_base __attribute__((used));
thread_local uint32_t tt_l1_ptr* crta_l1_base __attribute__((used));
thread_local uint32_t tt_l1_ptr* sem_l1_base[ProgrammableCoreType::COUNT] __attribute__((used));

#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT)
thread_local uint32_t rta_count __attribute__((used));
thread_local uint32_t crta_count __attribute__((used));
#endif

// These arrays are stored in local memory of FW, but primarily used by the kernel which shares
// FW symbols. Hence mark these as 'used' so that FW compiler doesn't optimize it out.
bank_noc_xy_t dram_bank_to_noc_xy[NUM_NOCS][NUM_DRAM_BANKS] __attribute__((used));
bank_noc_xy_t l1_bank_to_noc_xy[NUM_NOCS][NUM_L1_BANKS] __attribute__((used));
int32_t bank_to_dram_offset[NUM_DRAM_BANKS] __attribute__((used));
int32_t bank_to_l1_offset[NUM_L1_BANKS] __attribute__((used));
uint32_t tensor_prefetcher_signal_noc_xy[NUM_DRAM_BANKS] __attribute__((used));

tt_l1_ptr mailboxes_t* const mailboxes = (tt_l1_ptr mailboxes_t*)(UNCACHED_MEM_MAILBOX_BASE);
tt_l1_ptr subordinate_map_t* const subordinate_sync = (subordinate_map_t*)mailboxes->subordinate_sync.map;

inline void invalidate_kernel_binary_l2_cache(
    uintptr_t kernel_lma, launch_msg_t* launch_msg, uint32_t processor_index) {
    uint32_t kernel_size = launch_msg->kernel_config.kernel_text_size[processor_index];
    if (kernel_size == 0) {
        return;
    }
    invalidate_l2_cache_range(kernel_lma, kernel_size);
}

void set_deassert_addresses() {
    WRITE_REG(NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_TRISC0_RESET_PC_REG_ADDR, MEM_TRISC0_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_TRISC1_RESET_PC_REG_ADDR, MEM_TRISC1_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_TRISC2_RESET_PC_REG_ADDR, MEM_TRISC2_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_TRISC3_RESET_PC_REG_ADDR, MEM_TRISC3_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_TRISC_RESET_PC_OVERRIDE_REG_ADDR, 0b1111);
    WRITE_REG(NEO_REGS_1__LOCAL_REGS_DEBUG_REGS_TRISC0_RESET_PC_REG_ADDR, MEM_TRISC0_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_1__LOCAL_REGS_DEBUG_REGS_TRISC1_RESET_PC_REG_ADDR, MEM_TRISC1_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_1__LOCAL_REGS_DEBUG_REGS_TRISC2_RESET_PC_REG_ADDR, MEM_TRISC2_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_1__LOCAL_REGS_DEBUG_REGS_TRISC3_RESET_PC_REG_ADDR, MEM_TRISC3_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_1__LOCAL_REGS_DEBUG_REGS_TRISC_RESET_PC_OVERRIDE_REG_ADDR, 0b1111);
    WRITE_REG(NEO_REGS_2__LOCAL_REGS_DEBUG_REGS_TRISC0_RESET_PC_REG_ADDR, MEM_TRISC0_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_2__LOCAL_REGS_DEBUG_REGS_TRISC1_RESET_PC_REG_ADDR, MEM_TRISC1_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_2__LOCAL_REGS_DEBUG_REGS_TRISC2_RESET_PC_REG_ADDR, MEM_TRISC2_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_2__LOCAL_REGS_DEBUG_REGS_TRISC3_RESET_PC_REG_ADDR, MEM_TRISC3_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_2__LOCAL_REGS_DEBUG_REGS_TRISC_RESET_PC_OVERRIDE_REG_ADDR, 0b1111);
    WRITE_REG(NEO_REGS_3__LOCAL_REGS_DEBUG_REGS_TRISC0_RESET_PC_REG_ADDR, MEM_TRISC0_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_3__LOCAL_REGS_DEBUG_REGS_TRISC1_RESET_PC_REG_ADDR, MEM_TRISC1_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_3__LOCAL_REGS_DEBUG_REGS_TRISC2_RESET_PC_REG_ADDR, MEM_TRISC2_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_3__LOCAL_REGS_DEBUG_REGS_TRISC3_RESET_PC_REG_ADDR, MEM_TRISC3_FIRMWARE_BASE);
    WRITE_REG(NEO_REGS_3__LOCAL_REGS_DEBUG_REGS_TRISC_RESET_PC_OVERRIDE_REG_ADDR, 0b1111);
}

void invalidate_trisc_instruction_cache() {
    // invalidate TRISCs
    WRITE_REG(NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_RISCV_IC_INVALIDATE_REG_ADDR, RISCV_IC_TRISC_ALL_MASK);
    WRITE_REG(NEO_REGS_1__LOCAL_REGS_DEBUG_REGS_RISCV_IC_INVALIDATE_REG_ADDR, RISCV_IC_TRISC_ALL_MASK);
    WRITE_REG(NEO_REGS_2__LOCAL_REGS_DEBUG_REGS_RISCV_IC_INVALIDATE_REG_ADDR, RISCV_IC_TRISC_ALL_MASK);
    WRITE_REG(NEO_REGS_3__LOCAL_REGS_DEBUG_REGS_RISCV_IC_INVALIDATE_REG_ADDR, RISCV_IC_TRISC_ALL_MASK);
}

void deassert_trisc() {
    // Temporary workaround due to race vs. host deasserting TRISC reset.
    // Workaround includes both the assert_trisc_reset() and the DPRINT workaround.
    // https://github.com/tenstorrent/tt-metal/issues/48064
    assert_trisc_reset();
#if defined(DEBUG_PRINT_ENABLED) && !defined(FORCE_DPRINT_OFF)
    // Host may have released TRISCs early; a TRISC can hold the shared compute DPRINT lock
    // (or leave wpos/rpos mid-print) when we assert reset. Clear that state while TRISCs are
    // held so the next boot cannot hang in acquire_lock / wait_for_space before writing DONE.
    {
        auto* trisc_print = GET_MAILBOX_ADDRESS_DEV(dprint_buf.buffer_triscs);
        trisc_print->aux.lock = 0;
        uint32_t wpos = trisc_print->aux.wpos;
        if (wpos != DEBUG_PRINT_SERVER_DISABLED_MAGIC && wpos != DEBUG_PRINT_SERVER_STARTING_MAGIC) {
            trisc_print->aux.wpos = DEBUG_PRINT_SERVER_STARTING_MAGIC;
        }
    }
#endif
    subordinate_sync->allNeo0 = RUN_SYNC_MSG_ALL_INIT;
    subordinate_sync->allNeo1 = RUN_SYNC_MSG_ALL_INIT;
    subordinate_sync->allNeo2 = RUN_SYNC_MSG_ALL_INIT;
    subordinate_sync->allNeo3 = RUN_SYNC_MSG_ALL_INIT;
    deassert_trisc_reset();
}

thread_local LocalDFBInterface g_dfb_interface[dfb::NUM_DFBS] __attribute__((used));
thread_local uintptr_t g_dfb_config_base_addr __attribute__((used));
overlay::RemapperAPI g_remapper_configurator __attribute__((used));
volatile TxnDFBDescriptor g_txn_dfb_descriptor[32] __attribute__((used));
volatile KernelBarrier g_kernel_barrier[NUM_KERNEL_BARRIERS] __attribute__((used));
thread_local DFBImplicitProgress g_dfb_progress[dfb::NUM_DFBS] __attribute__((used));
// Accessed only through the uncached alias, so it must not share a 64B cache line with cached data.
alignas(64) uint32_t g_dfb_exit_record[dfb::NUM_KERNEL_DM_HARTS][NUM_DFB_POOL_TXN_IDS] __attribute__((used));

void device_setup() {
    // instn_buf
    // pc_buf
    // clock gating
    set_deassert_addresses();
    setup_isr_csrs();
    // invalidate_l1_cache
    // clear_destination_registers
    // set_default_sfpu_constant_register_state
}

inline __attribute__((always_inline)) void signal_subordinate_completion() {
    uint32_t hartid = internal_::get_hw_thread_idx();
    *((volatile uint8_t*)&(subordinate_sync->dm1) + hartid - 1) = RUN_SYNC_MSG_DONE;
}

inline void run_triscs(uint32_t enables) {
    // Wait for init_sync_registers to complete. Should always be done by the time we get here.
    DPRINT("DM-FW: waiting for TRISCs to complete\n");
    while (subordinate_sync->allNeo0 != RUN_SYNC_MSG_ALL_SUBORDINATES_DONE ||
           subordinate_sync->allNeo1 != RUN_SYNC_MSG_ALL_SUBORDINATES_DONE ||
           subordinate_sync->allNeo2 != RUN_SYNC_MSG_ALL_SUBORDINATES_DONE ||
           subordinate_sync->allNeo3 != RUN_SYNC_MSG_ALL_SUBORDINATES_DONE) {
    }
    DPRINT("DM-FW: running TRISCs {}\n", enables);
    invalidate_trisc_instruction_cache();
    if (enables &
        (1u << static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::E0_MATH0))) {
        subordinate_sync->neo0_trisc0 = RUN_SYNC_MSG_GO;
        subordinate_sync->neo0_trisc1 = RUN_SYNC_MSG_GO;
        subordinate_sync->neo0_trisc2 = RUN_SYNC_MSG_GO;
        subordinate_sync->neo0_trisc3 = RUN_SYNC_MSG_GO;
    }
    if (enables &
        (1u << static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::E1_MATH0))) {
        subordinate_sync->neo1_trisc0 = RUN_SYNC_MSG_GO;
        subordinate_sync->neo1_trisc1 = RUN_SYNC_MSG_GO;
        subordinate_sync->neo1_trisc2 = RUN_SYNC_MSG_GO;
        subordinate_sync->neo1_trisc3 = RUN_SYNC_MSG_GO;
    }
    if (enables &
        (1u << static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::E2_MATH0))) {
        subordinate_sync->neo2_trisc0 = RUN_SYNC_MSG_GO;
        subordinate_sync->neo2_trisc1 = RUN_SYNC_MSG_GO;
        subordinate_sync->neo2_trisc2 = RUN_SYNC_MSG_GO;
        subordinate_sync->neo2_trisc3 = RUN_SYNC_MSG_GO;
    }
    if (enables &
        (1u << static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::E3_MATH0))) {
        subordinate_sync->neo3_trisc0 = RUN_SYNC_MSG_GO;
        subordinate_sync->neo3_trisc1 = RUN_SYNC_MSG_GO;
        subordinate_sync->neo3_trisc2 = RUN_SYNC_MSG_GO;
        subordinate_sync->neo3_trisc3 = RUN_SYNC_MSG_GO;
    }
}

inline void start_subordinate_kernel_run_early(uint32_t enables) {
    for (int i = 1; i < NUM_DM_CORES; i++) {  // start from 1 to skip DM0
        if (enables & (1u << i)) {
            *((volatile uint8_t*)&(subordinate_sync->dm1) + i - 1) = RUN_SYNC_MSG_GO;
        }
    }
}

// Wake DM1 to run setup_dfb_remapper in parallel with DM0's ISR setup.
// DM1 has a dedicated DFB-init-only loop and never runs user kernels.
// Called before DM0's setup_dfb_implicit_sync so both run concurrently.
inline void start_dm1_dfb_init() { *((volatile uint8_t*)&(subordinate_sync->dm1)) = RUN_SYNC_MSG_GO; }

// Idle cores still receive the go signal and read the launch slot at launch_msg_rd_ptr, which was not
// written for this program: enables is 0 but local_cb_mask/local_cb_offset are stale and point at L1 that
// may have been reused. Such a slot describes no DFBs.
inline uint32_t get_num_local_dfbs(const launch_msg_t* launch_msg) {
    return launch_msg->kernel_config.enables ? launch_msg->kernel_config.local_cb_mask : 0;
}

inline bool subordinates_done() {
    return subordinate_sync->allDMs == RUN_SYNC_MSG_ALL_SUBORDINATES_DMS_DONE &&
           subordinate_sync->allNeo0 == RUN_SYNC_MSG_ALL_SUBORDINATES_DONE &&
           subordinate_sync->allNeo1 == RUN_SYNC_MSG_ALL_SUBORDINATES_DONE &&
           subordinate_sync->allNeo2 == RUN_SYNC_MSG_ALL_SUBORDINATES_DONE &&
           subordinate_sync->allNeo3 == RUN_SYNC_MSG_ALL_SUBORDINATES_DONE;
}

inline void wait_subordinates() {
    WAYPOINT("NTW");
    // Set subordinate_sync->padding to 0 to make checks against subordinate_sync->allDMs correct.
    subordinate_sync->padding = 0;
    while (!subordinates_done());
    WAYPOINT("NTD");
}

// Bit per kernel DM whose run state is DFB_DRAINING or DONE, i.e. whose DFB exit records are written.
inline uint8_t dfb_dm0_draining_harts(uint64_t all_dms) {
    uint8_t ready = 0;
    for (uint32_t hart = ReservedDMProcessorsPerCoreType; hart < NUM_DM_CORES; hart++) {
        const uint8_t state = static_cast<uint8_t>(all_dms >> (8 * (hart - 1)));
        if (state == RUN_SYNC_MSG_DFB_DRAINING || state == RUN_SYNC_MSG_DONE) {
            ready |= static_cast<uint8_t>(1u << hart);
        }
    }
    return ready;
}

// Waits for all subordinates. Whenever a DM's run state changes, flushes each implicit-sync DFB side whose
// issuing DMs are all draining and have written their exit records (dataflow_buffer_finish.h). Checks again
// on every poll while a side is waiting only on records.
inline void wait_subordinates_and_finish_dfbs(DfbImplicitSyncTxnMasks pending) {
    WAYPOINT("NTW");
    subordinate_sync->padding = 0;
    uint64_t seen_dms = RUN_SYNC_MSG_ALL_SUBORDINATES_DMS_INIT;
    bool records_missing = false;
    while (true) {
        const uint64_t dms = subordinate_sync->allDMs;
        if (dms == RUN_SYNC_MSG_ALL_SUBORDINATES_DMS_DONE && subordinates_done()) {
            if ((pending.producer | pending.consumer) != 0) {
                dfb_dm0_discard_records(pending.producer);
                dfb_dm0_discard_records(pending.consumer);
                // Land the empty slots before dispatch hears DONE and a kernel DM can write the next launch's records.
                asm volatile("fence w, w" ::: "memory");
            }
            break;
        }
        if ((pending.producer | pending.consumer) == 0) {
            continue;
        }
        if (dms != seen_dms || records_missing) {
            seen_dms = dms;
            const uint8_t ready = dfb_dm0_draining_harts(dms);
            records_missing = false;
            if (pending.producer != 0) {
                records_missing |= dfb_dm0_flush_ready_sides(pending.producer, ready, /*is_producer=*/true);
            }
            if (pending.consumer != 0) {
                records_missing |= dfb_dm0_flush_ready_sides(pending.consumer, ready, /*is_producer=*/false);
            }
        }
        // Polling flags other cores are about to write slows those cores down; pause briefly between polls.
        for (uint32_t i = 0; i < 4; i++) {
            asm volatile("nop; nop; nop; nop; nop");
        }
    }
    WAYPOINT("NTD");
}

inline void trigger_sync_register_init() { subordinate_sync->neo0_trisc0 = RUN_SYNC_MSG_INIT_SYNC_REGISTERS; }

inline void init_quiesce_slot() {
    invalidate_l2_cache_range(MEM_QUIESCE_BASE, MEM_QUIESCE_SIZE);
    volatile tt_l1_ptr quiesce_msg_t* slot = quiesce_slot();
    for (uint32_t i = 0; i < QUIESCE_MAX_CQS; ++i) {
        slot->target_op_count[i] = 0U;
        slot->op_started_count[i] = 0U;
    }
    slot->control = QUIESCE_CTRL_NONE;
    slot->status = QUIESCE_STATUS_RUNNING;
    asm volatile("fence" ::: "memory");
}

[[noreturn]] __attribute__((noinline, cold)) void quiesce_and_park_worker_tile() {
    constexpr uint32_t RUN_SYNC_MSG_ALL_PARK = 0x05050505U;
    static_assert(RUN_SYNC_MSG_PARK == 0x05U);
    WAYPOINT("QP");
    // Ensure neo0_trisc0 has finished any pending init_sync_registers() and all harts are idle.
    wait_subordinates();
    for (int i = 1; i < NUM_DM_CORES; i++) {
        *((volatile uint8_t*)&(subordinate_sync->dm1) + i - 1) = RUN_SYNC_MSG_PARK;
    }
    subordinate_sync->allNeo0 = RUN_SYNC_MSG_ALL_PARK;
    subordinate_sync->allNeo1 = RUN_SYNC_MSG_ALL_PARK;
    subordinate_sync->allNeo2 = RUN_SYNC_MSG_ALL_PARK;
    subordinate_sync->allNeo3 = RUN_SYNC_MSG_ALL_PARK;
    asm volatile("fence" ::: "memory");
    wait_subordinates();
    quiesce_go_signalling();
    noc_quiesce_hart_barrier();
    noc_quiesce_router_drain_delay();
    WAYPOINT("QD");
    asm volatile("fence" ::: "memory");
    quiesce_slot()->status = QUIESCE_STATUS_QUIESCED;
    asm volatile("fence" ::: "memory");
    while (true) {
        asm volatile("nop");
    }
}

// Publishes RUN_MSG_DONE in go_message, the go being completed, and tells the dispatcher. worker_completion_group is
// the FDS group for this launch, or 0 when the launch is on the NOC.
inline void signal_dispatch_core_done(volatile tt_l1_ptr go_msg_t* go_message, uint32_t worker_completion_group) {
    go_message->signal = RUN_MSG_DONE;
    if (worker_completion_group != 0) {
        DPRINT("DM0-FW: completion FDS\n");
        signal_worker_completion(worker_completion_group);
    } else {
        DPRINT("DM0-FW: completion NOC\n");
        const uint64_t dispatch_addr = calculate_dispatch_addr(go_message);
        DEBUG_SANITIZE_NOC_ADDR(noc_index, dispatch_addr, 4);
        notify_dispatch_core_done(dispatch_addr, noc_index);
    }
}

extern "C" uint32_t _start1() {
    configure_csr();
    // Raw read: hw_thread_idx has not been filled yet, and do_thread_crt1() below zeroes the .tbss
    // it lives in, so caching it any earlier would just be discarded.
    uint32_t hartid = internal_::read_hw_thread_idx();
    if (hartid == 0) {
        do {
            set_deassert_addresses();
            assert_trisc_reset();
        } while (READ_REG(NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_TRISC_RESET_PC_OVERRIDE_REG_ADDR) != 0b1111);
        extern uint32_t __ldm_data_start[];
        do_crt1(__ldm_data_start);
        // do_crt1 cleared the records through the cache. Flush those lines now, so a later eviction cannot
        // write the zeros over the NONE values stored below.
        flush_l2_cache_range(reinterpret_cast<uintptr_t>(&g_dfb_exit_record[0][0]), sizeof(g_dfb_exit_record));
        volatile uint32_t* const exit_records =
            dfb_l1_uncached_u32_ptr(reinterpret_cast<uintptr_t>(&g_dfb_exit_record[0][0]));
        for (uint32_t i = 0; i < dfb::NUM_KERNEL_DM_HARTS * NUM_DFB_POOL_TXN_IDS; i++) {
            exit_records[i] = DFB_EXIT_RECORD_NONE;
        }
        // Must precede the ready flag below, which releases the other pushers.
        WATCHER_RING_BUFFER_INIT();
        zero_semaphore_regions();
        init_quiesce_slot();
        // Originally initialized to WAIT by host firmware initializer.
        // Will be set back to WAIT immediately before running kernels.
        (*GET_MAILBOX_ADDRESS_DEV(fw_shared_globals_ready))[hartid] = SHARED_GLOBALS_READY_GO;
    }
    extern uint32_t __ldm_tdata_init[];
    do_thread_crt1(__ldm_tdata_init);
    // .tbss has been zeroed: cache this thread's hw index.
    internal_::init_hw_thread_idx();

    // Remapper can always stay enabled even if no remapper pairs are configured.
    // The default mirroring scheme is used if a particular remapper entry's clientR[0] valid bit is not set.
    g_remapper_configurator.enable_remapper();

    while ((*GET_MAILBOX_ADDRESS_DEV(fw_shared_globals_ready))[0] != SHARED_GLOBALS_READY_GO) {
    }
    WAYPOINT("I");
    if (hartid == 0) {
        // Reset the shared print lock and announce from DM0 only.
        DEVICE_PRINT_INITIALIZE_LOCK();
        DPRINT("DM0-FW: initialized\n");
    }

    // handle noc_tobank ???
    mailboxes->launch_msg_rd_ptr = 0;  // Initialize the rdptr to 0
    noc_index = 0;
    my_logical_x_ = mailboxes->core_info.absolute_logical_x;
    my_logical_y_ = mailboxes->core_info.absolute_logical_y;

    device_setup();
    overlay_cmd_buff_init(MEM_NOC_ATOMIC_RET_VAL_ADDR);
    if (hartid > 0) {
        signal_subordinate_completion();
    } else {  // This is DM0
        risc_init();
        noc_bank_table_init(MEM_BANK_TO_NOC_SCRATCH);
        tensor_prefetcher_signal_table_init(MEM_BANK_TO_NOC_SCRATCH);
        thread_sync_init();

        // Reset all remapper pairs, in case they are in some invalid sticky state left from previous
        // program runs.
        for (uint32_t pair = 0; pair < REMAP_NUM_PAIRS; pair++) {
            WRITE_REG32(REMAP_CLIENT_L_CONFIG_REG_ADDR32(pair), 0u);
        }
        // The writes are posted, read back the last one so every clear has fully completed.
        (void)READ_REG32(REMAP_CLIENT_L_CONFIG_REG_ADDR32(REMAP_NUM_PAIRS - 1));

        // Initialize wait for trisc FW
        for (uint32_t i = MaxDMProcessorsPerCoreType; i < MaxNumKernels; i++) {
            mailboxes->fw_shared_globals_ready[i] = SHARED_GLOBALS_READY_WAIT;
        }
        deassert_trisc();
        DPRINT("DM0-FW: deasserted TRISC\n");
        wait_subordinates();
#ifdef FDS_SIGNALLING
        // FDS go groups are the only PLIC sources, and builds without FDS leave the PLIC untouched.
        init_machine_external_interrupts();
#endif
        init_go_signalling(mailboxes);
        trigger_sync_register_init();
#if WATCHER_ASSERT_ENABLED
        // Quasar-only: the droop detector wait-counter delay never works; register stays at 0.
        ASSERT(droop_ctrl_at_reset());
        // Quasar-only: per-VC initiator throttler desynchronises the router state machine for that VC; stays at reset.
        ASSERT(noc_throttler_at_reset());
#endif

        DeviceProfilerInit();
        while (1) {
            // The next launch does not rewrite these fields, and the previous completion atomic may still be
            // outstanding.
            while (!ncrisc_noc_nonposted_atomics_flushed(noc_index));
            overlay_cmd_buff_restore_launch_state(MEM_NOC_ATOMIC_RET_VAL_ADDR);
            WAYPOINT("GW");
            uint8_t go_message_signal = RUN_MSG_DONE;
            // kernel_configs.preload is last in the launch message. so other data is
            // valid by the time it's set. All multicast data from the dispatcher is
            // written in order, so it will arrive in order. We also have a barrier
            // before mcasting the launch message (as a hang workaround), which
            // ensures that the unicast data will also have been received.
            DPRINT("DM0-FW: waiting for GO message\n");
            // The go message is looked up again on every pass: a sub-device reconfigure rewrites go_message_index, and
            // a reset moves the launch message read pointer, while this core waits here.
            volatile tt_l1_ptr go_msg_t* go_message;
            while (((go_message_signal = (go_message = current_go_message(mailboxes))->signal) != RUN_MSG_GO) &&
                   !(mailboxes->launch[mailboxes->launch_msg_rd_ptr].kernel_config.preload &
                     DISPATCH_ENABLE_FLAG_PRELOAD)) {
                // While the go signal for kernel execution is not sent, check if the worker was signalled
                // to reset its launch message read pointer.
                if (go_message_signal == RUN_MSG_RESET_READ_PTR_FROM_HOST) {
                    // The host writes this into slot 0 and then overwrites it with the next go.
                    mailboxes->launch_msg_rd_ptr = 0;
                    reset_go_ring_write_slot();
                } else if (go_message_signal == RUN_MSG_RESET_READ_PTR || go_message_signal == RUN_MSG_REPLAY_TRACE) {
                    if (go_message_signal == RUN_MSG_REPLAY_TRACE) {
                        DeviceIncrementTraceCount();
                        DeviceTraceOnlyProfilerInit();
                    }
                    mailboxes->launch_msg_rd_ptr = 0;
                    reset_go_ring_write_slot();
                    // Querying the noc_index is safe here, since the RUN_MSG_RESET_READ_PTR go signal is currently
                    // guaranteed to only be seen after a RUN_MSG_GO signal, which will set the noc_index to a valid
                    // value. For future proofing, the noc_index value is initialized to 0, to ensure an invalid NOC
                    // txn is not issued. dispatch_s only puts RUN_MSG_GO on the FDS wire, so this always uses NOC.
                    // The ack also frees the slot the reset arrived in, before the dispatcher sends the next go.
                    signal_dispatch_core_done(go_message, /*worker_completion_group=*/0);
                } else if (quiesce_park_ready()) {
                    quiesce_and_park_worker_tile();
                }
            }

            // GO can become visible before earlier inbound writes have committed to L1.
            // Order the observed signal, then wait for flits already in the local NIU
            // before consuming the launch message.
            asm volatile("fence" ::: "memory");
            NOC_FENCE();
            asm volatile("fence" ::: "memory");
            WAYPOINT("GD");

            uint32_t launch_msg_rd_ptr = mailboxes->launch_msg_rd_ptr;
            launch_msg_t* launch_msg_address = &(mailboxes->launch[launch_msg_rd_ptr]);
            uint32_t worker_completion_group =
                go_message_signal == RUN_MSG_GO
                    ? prepare_worker_completion_signal(mailboxes, launch_msg_address, /*wait_for_go=*/false)
                    : 0;
            {
                // Only include this iteration in the device profile if the launch message is valid. This is because all
                // workers get a go signal regardless of whether they're running a kernel or not. We don't want to
                // profile "invalid" iterations.
                DeviceZoneScopedMainN("DM0-FW");
                DeviceValidateProfiler(launch_msg_address->kernel_config.enables);
                DeviceZoneSetCounter(launch_msg_address->kernel_config.host_assigned_id);
                uint32_t enables = launch_msg_address->kernel_config.enables;
                // Trigger the NCRISC to start loading CBs and IRAM as soon as possible.
                // if (enables &
                //     (1u << static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::DM1)))
                //     { subordinate_sync.dm1 = RUN_SYNC_MSG_LOAD;
                // }
                // Copies from L1 to IRAM on chips where NCRISC has IRAM
                uintptr_t kernel_config_base = firmware_config_init(mailboxes, ProgrammableCoreType::TENSIX, hartid);

                // Initialize wait for kernels
                for (uint32_t i = 0; i < MaxNumKernels; i++) {
                    mailboxes->shared_globals_ready[i] = SHARED_GLOBALS_READY_WAIT;
                }

                // The NoC window opens first so its register reads fall in neither the Tensix counter window nor the
                // RISC-V monitor window.
                TileCountersBegin();
                TileCountersReserve();
                // The counter window runs from here to StopPerfCounters after wait_subordinates.
                StartPerfCounters();
                RiscvPmcBegin();
                run_triscs(enables);

                // noc_index = launch_msg_address->kernel_config.brisc_noc_id;
                // noc_mode = launch_msg_address->kernel_config.brisc_noc_mode;
                my_relative_x_ = my_logical_x_ - launch_msg_address->kernel_config.sub_device_origin_x;
                my_relative_y_ = my_logical_y_ - launch_msg_address->kernel_config.sub_device_origin_y;
                // re-initialize the NoCs
                // uint8_t cmd_buf;
                // if (noc_mode == DM_DEDICATED_NOC) {
                //     if (prev_noc_mode != noc_mode) {
                //         noc_init(MEM_NOC_ATOMIC_RET_VAL_ADDR);
                //     }
                //     cmd_buf = BRISC_AT_CMD_BUF;
                // } else {
                //     if (prev_noc_mode != noc_mode) {
                //         dynamic_noc_init();
                //     }
                //     dynamic_noc_local_state_init();
                //     cmd_buf = DYNAMIC_NOC_BRISC_AT_CMD_BUF;
                // }
                // prev_noc_mode = noc_mode;

                uint32_t tt_l1_ptr* dfb_l1_base =
                    (uint32_t tt_l1_ptr*)(kernel_config_base + launch_msg_address->kernel_config.local_cb_offset);
                start_subordinate_kernel_run_early(enables);

                // DM0 needs to setup DFBs to program implicit synchronization regardless of whether it runs a kernel or
                // not.
                uint32_t num_local_dfbs = get_num_local_dfbs(launch_msg_address);
                // Kick DM1 to run remapper config in parallel with DM0's ISR setup.
                if (num_local_dfbs != 0) {
                    start_dm1_dfb_init();
                }
                WAYPOINT("R");
                const DfbImplicitSyncTxnMasks implicit_sync_txn_ids =
                    setup_dfb_implicit_sync(dfb_l1_base, num_local_dfbs);
                WAYPOINT("D");

                if (worker_completion_group == 0 && go_message_signal != RUN_MSG_GO) {
                    worker_completion_group =
                        prepare_worker_completion_signal(mailboxes, launch_msg_address, /*wait_for_go=*/true);
                }
                wait_subordinates_and_finish_dfbs(implicit_sync_txn_ids);
                RiscvPmcEnd();
                TileCountersEnd();

                // Every TRISC is done: the window spans the whole kernel and the TRISC profiler buffers are final.
                StopPerfCounters();
                ReadPerfCounters(enables);

                trigger_sync_register_init();

                // Need to ensure that Remapper state is cleared for next kernel launch
                // Remapper initialization by DM1 tracks which pairs were configured. This will clear valid bits for all
                // configured remappings.
                // Once a pair is off, reset counters 0-15 of each of its ends so the DM and Neo copies agree again.
                g_remapper_configurator.clear_clientL_valid_up_to_high_watermark_hw(
                    [](uint32_t client_id, uint32_t counter) {
                        if (counter < dfb::NUM_TENSIX_TILE_COUNTERS_FOR_DM) {
                            overlay::fast_llk_intf_reset(client_id % overlay::NEO_0, counter);
                        }
                    });
                // Land the resets before DONE is reported.
                asm volatile("fence w, w" ::: "memory");
                g_remapper_configurator.reset_pair_high_watermark();
#if defined(NOC_API_V1)
                // Plain reads/writes reuse whatever trid is left on the cmd buf. v1 has no per-launch cmd buf restore
                // (overlay_cmd_buff_restore_launch_state is a stub), and its cmd bufs are shared by all DMs, so reset
                // here once everyone is done. Doing it at one kernel's exit hangs the DMs still running.
                ncrisc_noc_set_transaction_id(noc_index, OVERLAY_RD_CMD_BUF, 0 /*trid*/);
                ncrisc_noc_set_transaction_id(noc_index, OVERLAY_WR_CMD_BUF, 0 /*trid*/);
#endif
            }

            // Signal host/dispatcher completion after the DM0-FW zone above has finalized, so DM0's markers
            // are readable when the host wakes on RUN_MSG_DONE.
            // Look the go message up again: a preloaded launch can leave the wait loop holding the row from before a
            // sub-device reconfigure, and its go then arrives on the new row.
            go_message = current_go_message(mailboxes);
            // Notify dispatcher core that tensix has completed running kernels, if the launch_msg was populated
            if (launch_msg_address->kernel_config.mode == DISPATCH_MODE_DEV) {
                // Set launch message to invalid, so that the next time this slot is encountered, kernels are only
                // run if a valid launch message is sent.
                launch_msg_address->kernel_config.enables = 0;
                launch_msg_address->kernel_config.preload = 0;
                // Only executed if watcher is enabled. Ensures that we don't report stale data due to invalid
                // launch messages in the ring buffer. Must be executed before signalling completion, as after that
                // the launch message is no longer owned by us.
                CLEAR_PREVIOUS_LAUNCH_MESSAGE_ENTRY_FOR_WATCHER();
                signal_dispatch_core_done(go_message, worker_completion_group);
                mailboxes->launch_msg_rd_ptr = (launch_msg_rd_ptr + 1) & (launch_msg_buffer_num_entries - 1);
            } else {
                go_message->signal = RUN_MSG_DONE;
            }
        }
    }
    // Subordinates run this
    while (1) {
        // WAYPOINT("GW");
        WAYPOINT("W1");
        while (true) {
            const uint8_t sync_msg = *((volatile uint8_t*)&(subordinate_sync->dm1) + hartid - 1);
            if (sync_msg == RUN_SYNC_MSG_GO || sync_msg == RUN_SYNC_MSG_LOAD) {
                break;
            }
            if (sync_msg == RUN_SYNC_MSG_PARK) {
                noc_quiesce_hart_barrier();
                *((volatile uint8_t*)&(subordinate_sync->dm1) + hartid - 1) = RUN_SYNC_MSG_DONE;
                asm volatile("fence" ::: "memory");
                while (true) {
                    asm volatile("nop");
                }
            }
            asm("nop; nop; nop; nop; nop");
        }
        // The next read, write, and atomic leave these fields as the previous kernel set them.
        while (!ncrisc_noc_nonposted_atomics_flushed(noc_index));
        overlay_cmd_buff_restore_launch_state(MEM_NOC_ATOMIC_RET_VAL_ADDR);
        uint32_t launch_msg_rd_ptr = mailboxes->launch_msg_rd_ptr;
        launch_msg_t* launch_msg = &(mailboxes->launch[launch_msg_rd_ptr]);

        uintptr_t kernel_config_base = firmware_config_init(mailboxes, ProgrammableCoreType::TENSIX, hartid);
        int index = hartid;

        uintptr_t kernel_lma =
            static_cast<uint32_t>(kernel_config_base) + launch_msg->kernel_config.kernel_text_offset[index];

        uint32_t tt_l1_ptr* dfb_l1_base =
            (uint32_t tt_l1_ptr*)(kernel_config_base + launch_msg->kernel_config.local_cb_offset);
        uint32_t num_local_dfbs = get_num_local_dfbs(launch_msg);

        if (hartid == 1) {
            setup_dfb_remapper(dfb_l1_base, num_local_dfbs);
            *((volatile uint8_t*)&(subordinate_sync->dm1)) = RUN_SYNC_MSG_DONE;
            continue;
        }

        setup_local_dfb_interfaces(dfb_l1_base, num_local_dfbs);

        my_relative_x_ = my_logical_x_ - launch_msg->kernel_config.sub_device_origin_x;
        my_relative_y_ = my_logical_y_ - launch_msg->kernel_config.sub_device_origin_y;

        WAYPOINT("R1");
        while (*((volatile uint8_t*)&(subordinate_sync->dm1) + hartid - 1) != RUN_SYNC_MSG_GO) {
            asm("nop; nop; nop; nop; nop");
        }
        // Invalidate the i$ now the kernels have loaded and before running
        invalidate_kernel_binary_l2_cache(kernel_lma, launch_msg, index);
        invalidate_l1_icache();
#if defined(DM_RESET_ADDRGENS)
        // Clear the state to ensure previous state is not leaked
        overlay::reset_addrgen<overlay::ADDRGEN_0>();
        overlay::reset_addrgen<overlay::ADDRGEN_1>();
#endif
        {
            // Profiler FW zone for subordinate DMs (DM1-DM7).
            DeviceZoneScopedMainN("DM-FW");
            auto stack_free = reinterpret_cast<uint32_t (*)()>(kernel_lma)();

            record_stack_usage(stack_free);
        }
        WAYPOINT("D1");
        DEVICE_PRINT_KERNEL_FINISHED();
        noc_drain_trid_range(0U, NOC_QUIESCE_USER_TRID_MAX);

        *((volatile uint8_t*)&(subordinate_sync->dm1) + hartid - 1) = RUN_SYNC_MSG_DONE;
    }

    return 0;
}
