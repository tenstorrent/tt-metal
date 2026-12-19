// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// This c-file's purpose is:
// 1) include the generated list of kernels
//      The files hold run_kernel() definition and inline kernel_main functions for every ckernel
//      Need to make sure no other file includes these lists since it also include global parameter definitions
// 2) instantiate global variables

#include "defines_generated.h"

#include "ckernel.h"
#include "internal/firmware_common.h"
#include "api/compile_time_args.h"

#include "chlkc_list.h"

#include "api/debug/kernel_profiler.hpp"
#include "internal/profiler/riscv_pmc.hpp"

#if defined ALIGN_LOCAL_CBS_TO_REMOTE_CBS
#include "api/remote_circular_buffer_api.h"
#endif
#include "internal/debug/stack_usage.h"
#include "api/kernel_thread_globals.h"
#include "internal/tt-2xx/dataflow_buffer/dataflow_buffer_finish.h"

// Global vars
uint32_t unp_cfg_context = 0;
uint32_t pack_sync_tile_dst_ptr = 0;
uint32_t math_sync_tile_dst_index = 0;
uint32_t gl_alu_format_spec_reg = 0;
uint32_t op_info_offset = 0;

// Per-processor kernel thread info for Quasar (set from kernel_config before kernel runs)
thread_local uint32_t num_sw_threads __attribute__((used));
thread_local uint32_t my_thread_id __attribute__((used));

// namespace ckernel {
// volatile tt_reg_ptr uint* regfile = reinterpret_cast<volatile uint*>(REGFILE_BASE);
// volatile tt_reg_ptr uint* pc_buf_base = reinterpret_cast<volatile uint*>(PC_BUF_BASE);
// volatile tt_reg_ptr uint* mailbox_base[4] = {
//     reinterpret_cast<volatile uint tt_reg_ptr*>(TENSIX_MAILBOX0_BASE),
//     reinterpret_cast<volatile uint tt_reg_ptr*>(TENSIX_MAILBOX1_BASE),
//     reinterpret_cast<volatile uint tt_reg_ptr*>(TENSIX_MAILBOX2_BASE),
//     reinterpret_cast<volatile uint tt_reg_ptr*>(TENSIX_MAILBOX3_BASE)};
// }  // namespace ckernel

#if defined(__riscv_tt_init_code)
// The compiler generates this kernel's start-up code, in place of the clear and copy of whatever
// size the kernel's data has (do_crt1, do_thread_crt1): it replaces the call to the function
// declared rvtt_init_data with code that initialises exactly the shared static objects the kernel
// has, and the call to the one declared rvtt_init_tdata with code for its thread-local objects.
// Those objects have no load image (see toolchain/script_tng.ld).
extern "C" [[gnu::rvtt_init_data]] void __kernel_init_data();
extern "C" [[gnu::rvtt_init_tdata]] void __kernel_init_tdata();
// Shared data that is not a variable in the compilation (a table from libgcc, a constant or a string
// the compiler keeps in memory) stays in .data and .bss. The kernel build defines this function,
// sized for the kernel, only for a kernel that has such data (jit_build/kernel_init_leftover.cpp).
// Otherwise this empty one is used; inlined at link time, it leaves no code.
extern "C" [[gnu::weak]] void __kernel_init_leftover() {}
#endif

extern "C" [[gnu::section(".start")]]
uint32_t _start() {
    // Enable GPREL optimizations.
    // asm("0: .reloc 0b, R_RISCV_NONE, __global_pointer$");
#if defined(DEBUG_NULL_KERNELS) && !defined(DISPATCH_KERNEL)
    mark_stack_usage();
    wait_for_go_message();
    DPRINT("DEBUG_NULL_KERNELS got go message\n");
    DeviceZoneScopedMainChildN("TRISC-KERNEL");
#ifdef KERNEL_RUN_TIME
    ckernel::wait(KERNEL_RUN_TIME);
#endif
#else
    extern uint32_t __tdata_lma[];
    extern uint32_t __ldm_tdata_start[];
    extern uint32_t __ldm_tdata_end[];
    uint32_t neo_id = internal_::get_neo_id();
    uint32_t trisc_id = internal_::get_trisc_id();

    // Obtain launch message from mailbox.
    uint32_t launch_idx = *GET_MAILBOX_ADDRESS_DEV(launch_msg_rd_ptr);
    launch_msg_t tt_l1_ptr* launch_msg = &(*GET_MAILBOX_ADDRESS_DEV(launch))[launch_idx];

#if defined(__riscv_tt_init_code)
    // Marks the ELF for the kernel build: this start-up code sets up only what the three calls below
    // cover, so data left in .data and .bss needs __kernel_init_leftover() (see the linker script).
    [[gnu::used, gnu::section(".tt_init_info")]] static const uint32_t kernel_init_is_generated = 1;

    // NEO0 initializes the shared data for this TRISC role, then publishes GO, which every NEO waits
    // for below. Each NEO initializes its own thread-local data.
    if (neo_id == 0) {
        __kernel_init_data();
        __kernel_init_leftover();
        (*GET_MAILBOX_ADDRESS_DEV(shared_globals_ready))[MaxDMProcessorsPerCoreType + trisc_id] =
            SHARED_GLOBALS_READY_GO;
    }
    __kernel_init_tdata();
#else
    // Materialize &__tdata_lma[0] EXACTLY ONCE. Both uses below otherwise emit their own
    // `lui %hi(__tdata_lma)` + `addi %lo(...)`; instruction scheduling can sink one `lui` to after
    // its `addi`. tt-metalium's ELF relocator (tt_elffile.cpp) rewrites absolute addressing to
    // PC-relative and pairs HI20<->LO12 by searching backwards for the nearest preceding HI20, so a
    // `lui` placed after its `addi` is never matched, throwing "R_RISCV_HI20 ... has no matching
    // R_RISCV_LO12" at kernel load. The opaque asm pins the address into one register so only a
    // single HI20/LO12 pair is emitted and reused.
    uint32_t* tdata_lma = __tdata_lma;
    asm volatile("" : "+r"(tdata_lma));

    // NEO0 initializes shared .bss/.data (do_crt1) for this TRISC role, then publishes GO. All NEOs must wait
    // before do_thread_crt1: running TLS init on non-NEO0 before NEO0 finishes do_crt1 races the shared LDM image.
    if (neo_id == 0) {
        do_crt1(&tdata_lma[__ldm_tdata_end - __ldm_tdata_start]);
        (*GET_MAILBOX_ADDRESS_DEV(shared_globals_ready))[MaxDMProcessorsPerCoreType + trisc_id] =
            SHARED_GLOBALS_READY_GO;
    }
    do_thread_crt1(tdata_lma);
#endif
    // Wait until first thread in the group has set its slot to GO.
    while ((*GET_MAILBOX_ADDRESS_DEV(shared_globals_ready))[MaxDMProcessorsPerCoreType + trisc_id] !=
           SHARED_GLOBALS_READY_GO) {
        invalidate_l1_cache();
    }

    // DM use indices 0-7; compute engines 0-3 use indices 8-11 (one slot per engine, 4 TRISCs share).
    uint32_t config_index = MaxDMProcessorsPerCoreType + neo_id;
    num_sw_threads = launch_msg->kernel_config.num_sw_threads[config_index];
    my_thread_id = launch_msg->kernel_config.kernel_thread_id[config_index];

// #if defined(UCK_CHLKC_UNPACK)
//     // Make sure DBG_FEATURE_DISABLE register is cleared before every kernel is executed
//     memory_write(RISCV_DEBUG_REG_DBG_FEATURE_DISABLE, 0);
// #endif
#if !defined(UCK_CHLKC_MATH) and defined ALIGN_LOCAL_CBS_TO_REMOTE_CBS
    ALIGN_LOCAL_CBS_TO_REMOTE_CBS
#endif
    wait_for_go_message();
    RecordPerfCounters();

    // Paint stack after all thread_local writes and CRT init are done.
    mark_stack_usage();

    DeviceZoneScopedMainChildN("TRISC-KERNEL");

    EARLY_RETURN_FOR_DEBUG

#ifdef ARCH_QUASAR
    // Raise the Memory Access Hang timeout so that it does not falsely trip a 0x19/0x119 hw trap.
#ifndef CSR_TIMEOUT_COUNT
#define CSR_TIMEOUT_COUNT 0xBD0
#endif
    asm volatile("csrw %0, %1" : : "i"(CSR_TIMEOUT_COUNT), "r"(0x100000));
#endif

    disable_trisc_instrn_cache();
    WAYPOINT("K");
    RiscvPmcBegin();
    run_kernel();
    RiscvPmcEnd();
    WAYPOINT("KD");
#if DFB_TRISC_HAS_INTERFACE
    // Drain every DFB this TRISC produces or consumes (dataflow_buffer_finish.h). It runs here, linked
    // into the kernel, rather than in trisc.cc: TRISC firmware has no room for it.
    dfb_trisc_kernel_exit();
#endif
    EARLY_RETURN_FOR_DEBUG_EXIT;
#endif
    return measure_stack_usage();
}
