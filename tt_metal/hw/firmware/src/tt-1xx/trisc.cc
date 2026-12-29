// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
#include "ckernel.h"
#include "internal/firmware_common.h"
#include "risc_common.h"
#include <tensix.h>
#include "hostdev/dev_msgs.h"
#include "hostdev/rta_constants.h"

#include "api/debug/kernel_profiler.hpp"

#include "internal/debug/fw_debug.h"
#include "api/debug/waypoint.h"
#include "api/debug/dprint.h"
#include "api/debug/device_print.h"
#include "internal/debug/stack_usage.h"
#if !defined(UCK_CHLKC_MATH)
#include "internal/circular_buffer_interface.h"
#include "internal/circular_buffer_init.h"
#include "internal/hw_thread.h"
#endif
#include "api/circular_buffer_constants.h"
// clang-format on

#if defined(PROFILE_KERNEL)
namespace kernel_profiler {
uint32_t wIndex __attribute__((used));
uint32_t stackSize __attribute__((used));
uint32_t sums[SUM_COUNT] __attribute__((used));
uint32_t sumIDs[SUM_COUNT] __attribute__((used));
}  // namespace kernel_profiler
#endif

uint32_t tt_l1_ptr* rta_l1_base __attribute__((used));
uint32_t tt_l1_ptr* crta_l1_base __attribute__((used));

#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT)
uint32_t rta_count __attribute__((used));
uint32_t crta_count __attribute__((used));
#endif

uint8_t my_logical_x_ __attribute__((used));
uint8_t my_logical_y_ __attribute__((used));
uint8_t my_relative_x_ __attribute__((used));
uint8_t my_relative_y_ __attribute__((used));

namespace ckernel {

enum class ttRiscCores : std::uint32_t { Unpack = 0, Math = 1, Pack = 2, Brisc = 3, Nrisc = 4 };
// Transition shim
#if defined(__PTR_CONST)
#define PTR_CONST const
#else
#define PTR_CONST
#endif
volatile tt_reg_ptr uint* PTR_CONST reg_base = reinterpret_cast<volatile uint*>(0xFFB10000);
volatile tt_reg_ptr uint* PTR_CONST pc_buf_base = reinterpret_cast<volatile uint*>(PC_BUF_BASE);
volatile tt_reg_ptr uint* PTR_CONST regfile = reinterpret_cast<volatile uint*>(REGFILE_BASE);
#undef PTR_CONST
#if defined(__INSTRN_BUFFER_TOS)
volatile tt_reg_ptr uint32_t* const instrn_buffer = reinterpret_cast<volatile uint32_t*>(INSTRN_BUF_BASE);
#endif
uint32_t cfg_state_id __attribute__((used)) = 0;    // Flip between 0 and 1 to keep state between kernel calls
uint32_t dest_offset_id __attribute__((used)) = 0;  // Flip between 0 and 1 to keep dest pointer between kernel calls

uint32_t op_info_offset __attribute__((used)) = 0;

const uint8_t thread_id = COMPILE_FOR_TRISC;

volatile tt_l1_ptr uint8_t* const trisc_run =
    &((tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE))
         ->subordinate_sync.map[COMPILE_FOR_TRISC + 1];  // first entry is for NCRISC
tt_l1_ptr mailboxes_t* const mailboxes = (tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE);
}  // namespace ckernel

#if !defined(UCK_CHLKC_MATH)
uint32_t tt_l1_ptr* cb_l1_base __attribute__((used));
CBInterface cb_interface[NUM_CIRCULAR_BUFFERS] __attribute__((used));
#endif

#if defined(UCK_CHLKC_UNPACK)
constexpr bool cb_init_read = true;
#else
constexpr bool cb_init_read = false;
#endif
#if defined(UCK_CHLKC_PACK)
constexpr bool cb_init_write = true;
#else
constexpr bool cb_init_write = false;
#endif

using namespace ckernel;

// TRISC0 parks once idle only on Blackhole, where a parked TRISC's clock gater stops its clock. On Wormhole the clock
// keeps running, so parking TRISC0 would save nothing and its wake path costs launch latency; TRISC0 keeps polling
// there. Defined the same in brisc.cc and trisc.cc.
#if defined(ARCH_BLACKHOLE)
constexpr bool TRISC0_PARKS_WHEN_IDLE = true;
#else
constexpr bool TRISC0_PARKS_WHEN_IDLE = false;
#endif

// Parks this TRISC on a read of its own PC buffer until BRISC pushes to it (wake_triscs() in brisc.cc). While the
// buffer is empty the read blocks, and with this TRISC's clock gater enabled its clock stops
// (tt-isa-documentation TensixTile/ClockGating.md, idle RISCV cores). The instruction after the load must not be a
// branch or jump, or instruction fetch keeps the clock running, so the load is followed by an instruction that uses
// its result. The push only wakes the TRISC: what to do next is read from subordinate_sync.
inline __attribute__((always_inline)) void park_on_pc_buf() {
    uint32_t doorbell;
    asm volatile(
        "lw %[doorbell], 0(%[pc_buf])\n\t"
        "and x0, x0, %[doorbell]"
        : [doorbell] "=r"(doorbell)
        : [pc_buf] "r"(pc_buf_base)
        : "memory");
}

// Invalidates this TRISC's own instruction cache. BRISC invalidates every core's cache once a launch's kernels are in
// L1 (brisc.cc), but a TRISC parked on its PC buffer has its clock stopped then, and the invalidate doesn't reach
// it: on Blackhole the TRISC went on to run the previous launch's kernel text from its cache, and hung (not seen with
// the TRISC clock gaters disabled). So the TRISC invalidates again once it is awake, before it reads anything of the
// launch. Loading the register back waits for the write (tt-isa-documentation BabyRISCV/MemoryOrdering.md).
// Instructions already in the pipeline are firmware, which does not change between launches, so no padding is needed
// (BabyRISCV/InstructionCache.md).
inline __attribute__((always_inline)) void invalidate_own_icache() {
    volatile tt_reg_ptr uint32_t* const ic_invalidate =
        reinterpret_cast<volatile tt_reg_ptr uint32_t*>(TENSIX_CFG_BASE) + RISCV_IC_INVALIDATE_InvalidateAll_ADDR32;
    *ic_invalidate = 1u << (COMPILE_FOR_TRISC + 1);  // RISCV_IC_TRISC{0,1,2}_MASK in brisc.cc
    uint32_t landed;
    asm volatile("lw %[landed], 0(%[reg])\n\tand x0, x0, %[landed]"
                 : [landed] "=r"(landed)
                 : [reg] "r"(ic_invalidate)
                 : "memory");
}

void init_sync_registers() {
    volatile tt_reg_ptr uint* tiles_received_ptr;
    volatile tt_reg_ptr uint* tiles_acked_ptr;
    for (uint32_t operand = 0; operand < NUM_CIRCULAR_BUFFERS; operand++) {
        tiles_received_ptr = get_cb_tiles_received_ptr(operand);
        tiles_received_ptr[0] = 0;
        tiles_acked_ptr = get_cb_tiles_acked_ptr(operand);
        tiles_acked_ptr[0] = 0;
    }
}

int main(int argc, char* argv[]) {
    configure_csr();
    WAYPOINT("I");

    do_crt1((uint32_t tt_l1_ptr*)PREPROCESSOR_EXPAND(MEM_TRISC, COMPILE_FOR_TRISC, _INIT_LOCAL_L1_BASE_SCRATCH));

    // Initialize GPRs to all 0s
#pragma GCC unroll 0
    for (int i = 0; i < 64; i++) {
        regfile[i] = 0;
    }

    reset_cfg_state_id();

    {
        // #31901: initialize PRNG seed to 0 to avoid nondeterministic behavior
        volatile uint tt_reg_ptr* cfg = get_cfg_pointer();
        cfg[PRNG_SEED_Seed_Val_ADDR32] = 0;
        riscv_wait(600);
    }
    my_logical_x_ = mailboxes->core_info.absolute_logical_x;
    my_logical_y_ = mailboxes->core_info.absolute_logical_y;
    if constexpr (COMPILE_FOR_TRISC == 0 && TRISC0_PARKS_WHEN_IDLE) {
        // Not parked. Should BRISC still read a 1 left from before a reset, it only pushes once more than needed.
        mailboxes->trisc0_parked = 0;
    }
    *trisc_run = RUN_SYNC_MSG_DONE;

    DeviceProfilerInit();
    // TRISC0 only: whether it has parked since its last GO.
    [[maybe_unused]] bool parked_since_go = false;
    while (1) {
        WAYPOINT("W");
        if constexpr (COMPILE_FOR_TRISC == 0 && !TRISC0_PARKS_WHEN_IDLE) {
            // TRISC0 polls (see TRISC0_PARKS_WHEN_IDLE); it also clears the sync registers after every launch.
            while (*trisc_run != RUN_SYNC_MSG_GO) {
                if (*trisc_run == RUN_SYNC_MSG_INIT_SYNC_REGISTERS) {
                    init_sync_registers();
                    *trisc_run = RUN_SYNC_MSG_DONE;
                }
#if defined(ARCH_WORMHOLE)
                // Avoid hammering L1 while other cores are trying to work. Seems not to
                // be needed on Blackhole, probably because invalidate_l1_cache takes
                // time.
                asm volatile("nop; nop; nop; nop; nop");
#endif
                invalidate_l1_cache();
                // Tells the core it's waiting (Zihintpause). On Blackhole it's a fence, on Wormhole a no-op, and ttsim
                // stops stepping the core for a while, which matters with hundreds of idle cores.
                __builtin_riscv_pause();
            }
        } else if constexpr (COMPILE_FOR_TRISC == 0) {
            // TRISC0 also clears the sync registers after every launch, and waking it from a park for each of those
            // put the wake between back-to-back launches (+30 ns per traced single-core launch on Blackhole). So it
            // polls while launches keep coming and parks only once it has polled TRISC0_IDLE_POLLS times with nothing
            // to do; BRISC pushes its PC buffer only while trisc0_parked is set, so a busy TRISC0 costs BRISC nothing.
            // No lost wakeup: TRISC0 sets the flag and then checks for a message; BRISC stores the message and then
            // checks the flag (for GO at once, for INIT only if TRISC0 hasn't answered it well into the next launch).
            // Each waits for its store to land before its check, so at least one of them sees the other's store. Where
            // both do, BRISC pushes for a message TRISC0 handles without parking, and that push makes a later park
            // return at once; TRISC0 then parks again.
            constexpr uint32_t TRISC0_IDLE_POLLS = 32768;
            uint32_t idle_polls = 0;
            while (true) {
                invalidate_l1_cache();
                uint8_t run = *trisc_run;
                if (run == RUN_SYNC_MSG_INIT_SYNC_REGISTERS) {
                    init_sync_registers();
                    *trisc_run = RUN_SYNC_MSG_DONE;
                    idle_polls = 0;
                    continue;
                }
                if (run == RUN_SYNC_MSG_GO) {
                    // BRISC's i-cache invalidate for this launch doesn't reach a TRISC whose clock was stopped.
                    if (parked_since_go) {
                        invalidate_own_icache();
                        parked_since_go = false;
                    }
                    break;
                }
                if (idle_polls < TRISC0_IDLE_POLLS) {
                    idle_polls++;
                    // Tells the core it's waiting (Zihintpause): a fence on Blackhole, and ttsim stops stepping the
                    // core for a while, which matters with hundreds of idle cores.
                    __builtin_riscv_pause();
                    continue;
                }
                mailboxes->trisc0_parked = 1;
                uint32_t landed;  // loading the flag back waits for the store (BabyRISCV/MemoryOrdering.md)
                asm volatile("lbu %[landed], 0(%[flag])\n\tand x0, x0, %[landed]"
                             : [landed] "=r"(landed)
                             : [flag] "r"(&mailboxes->trisc0_parked)
                             : "memory");
                invalidate_l1_cache();
                run = *trisc_run;
                if (run != RUN_SYNC_MSG_GO && run != RUN_SYNC_MSG_INIT_SYNC_REGISTERS) {
                    park_on_pc_buf();
                    parked_since_go = true;
                }
                mailboxes->trisc0_parked = 0;
                // Then re-read the message. With none (an extra push, or a simulator where the park doesn't block),
                // TRISC0 sets the flag and parks again at once.
            }
        } else {
            // BRISC pushes once for every GO it writes to trisc_run, after the write has landed, and this loop parks
            // once for every GO it reads. So a push is never missed: one that arrives before the park makes the park
            // return at once.
            while (true) {
                park_on_pc_buf();
                invalidate_l1_cache();
                if (*trisc_run == RUN_SYNC_MSG_GO) {
                    invalidate_own_icache();
                    break;
                }
                // Rare on hardware (an extra push, e.g. one left queued across a soft reset); every pass where the
                // park doesn't block (a simulator that doesn't model it), and the pause (Zihintpause) then lets ttsim
                // stop stepping the core.
                __builtin_riscv_pause();
            }
        }
        DeviceZoneScopedMainN("TRISC-FW");

        uint32_t launch_msg_rd_ptr = mailboxes->launch_msg_rd_ptr;
        launch_msg_t* launch_msg = &(mailboxes->launch[launch_msg_rd_ptr]);

        uint32_t kernel_config_base = launch_msg->kernel_config.kernel_config_base[ProgrammableCoreType::TENSIX];

#if !defined(UCK_CHLKC_MATH)
        uint32_t tt_l1_ptr* cb_l1_base =
            (uint32_t tt_l1_ptr*)(kernel_config_base + launch_msg->kernel_config.local_cb_offset);
        // Split 64-bit CB mask into 32-bit halves for efficient RISC-V processing
        // Wormhole: lower half only (TRISC memory constraint), Blackhole: both halves
        uint64_t local_cb_mask = launch_msg->kernel_config.local_cb_mask;
        uint32_t local_cb_mask_low = static_cast<uint32_t>(local_cb_mask & 0xFFFFFFFFULL);
        setup_local_cb_read_write_interfaces<cb_init_read, cb_init_write, cb_init_write, false>(
            cb_l1_base, 0, local_cb_mask_low);
#ifdef ARCH_BLACKHOLE
        uint32_t local_cb_mask_upper = static_cast<uint32_t>(local_cb_mask >> 32);
        setup_local_cb_read_write_interfaces<cb_init_read, cb_init_write, cb_init_write, false>(
            cb_l1_base, 32, local_cb_mask_upper);
#endif

        cb_l1_base = (uint32_t tt_l1_ptr*)(kernel_config_base + launch_msg->kernel_config.remote_cb_offset);
        uint32_t end_cb_index = launch_msg->kernel_config.min_remote_cb_start_index;
        // NOC argument is unused
        experimental::setup_remote_cb_interfaces<false>(cb_l1_base, end_cb_index, 0, 0, 0, 0);
#endif

        rta_l1_base =
            (uint32_t tt_l1_ptr*)(kernel_config_base +
                                  launch_msg->kernel_config.rta_offset[internal_::get_hw_thread_idx()].rta_offset);
        crta_l1_base =
            (uint32_t tt_l1_ptr*)(kernel_config_base +
                                  launch_msg->kernel_config.rta_offset[internal_::get_hw_thread_idx()].crta_offset);
#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT)
        // Initialize RTA count from L1 memory
        // Set to 0 if: 1. offset is sentinel (no args set)
        //              2. memory contains known garbage pattern 0xBEEF#### (uninitialized slot)
        if (launch_msg->kernel_config.rta_offset[internal_::get_hw_thread_idx()].rta_offset ==
                RTA_CRTA_NO_ARGS_SENTINEL ||
            ((rta_l1_base[0] & 0xFFFF0000) == WATCHER_RTA_UNSET_PATTERN)) {
            rta_count = 0;
        } else {
            rta_count = rta_l1_base[0];
            rta_l1_base += 1;  // Skip count word
        }

        // Initialize CRTA count from L1 memory
        // Set to 0 if: 1. offset is sentinel (no common args set)
        //              2. memory contains known garbage pattern 0xBEEF#### (unicast mode, kernel has no CRTAs)
        if (launch_msg->kernel_config.rta_offset[internal_::get_hw_thread_idx()].crta_offset ==
                RTA_CRTA_NO_ARGS_SENTINEL ||
            ((crta_l1_base[0] & 0xFFFF0000) == WATCHER_RTA_UNSET_PATTERN)) {
            crta_count = 0;
        } else {
            crta_count = crta_l1_base[0];
            crta_l1_base += 1;  // Skip count word
        }
#endif
        my_relative_x_ = my_logical_x_ - launch_msg->kernel_config.sub_device_origin_x;
        my_relative_y_ = my_logical_y_ - launch_msg->kernel_config.sub_device_origin_y;

        WAYPOINT("R");
        int index =
            static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::MATH0) + thread_id;
        uint32_t kernel_lma = (kernel_config_base + launch_msg->kernel_config.kernel_text_offset[index]);
        auto stack_free = reinterpret_cast<uint32_t (*)()>(kernel_lma)();
        record_stack_usage(stack_free);
        WAYPOINT("D");
        DEVICE_PRINT_KERNEL_FINISHED();

        // Signal completion
        tensix_sync();
        *trisc_run = RUN_SYNC_MSG_DONE;
    }
}
