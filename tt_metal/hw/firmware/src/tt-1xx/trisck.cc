// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// This c-file's purpose is:
// 1) include the generated list of kernels
//      The files hold run_kernel() definition and inline kernel_main functions for every ckernel
//      Need to make sure no other file includes these lists since it also include global parameter definitions
// 2) instantiate global variables

#include "defines_generated.h"

#include "internal/firmware_common.h"
#include "api/compile_time_args.h"

#include "chlkc_list.h"

#include "api/debug/kernel_profiler.hpp"

#if defined ALIGN_LOCAL_CBS_TO_REMOTE_CBS
#include "api/remote_circular_buffer.h"
#endif
#include "internal/debug/stack_usage.h"
#include "internal/profiler/riscv_pmc.hpp"

#include "sanitizer/api.h"

// Global vars
uint32_t unp_cfg_context = 0;
uint32_t pack_sync_tile_dst_ptr = 0;
uint32_t math_sync_tile_dst_index = 0;
uint32_t gl_alu_format_spec_reg = 0;
uint32_t op_info_offset = 0;

#if defined(LLK_SAN_ENABLE)
namespace llk::san {

static_assert(
    sizeof(State) <= MEM_LLK_DEBUG_SIZE, "llk::san | fault   | sanitizer state must fit in MEM_LLK_DEBUG region");
static_assert(
    alignof(State) <= 32, "llk::san | fault   | sanitizer state is aligned more strictly than MEM_LLK_DEBUG_BASE");

extern State* const state = reinterpret_cast<State*>(MEM_LLK_DEBUG_BASE);
}  // namespace llk::san
#endif

namespace ckernel {
// Transition shim
#if defined(__PTR_CONST)
#define PTR_CONST const
#else
#define PTR_CONST
#endif
volatile tt_reg_ptr uint* PTR_CONST regfile = reinterpret_cast<volatile uint*>(REGFILE_BASE);
volatile tt_reg_ptr uint* PTR_CONST pc_buf_base = reinterpret_cast<volatile uint*>(PC_BUF_BASE);
#if defined(__INSTRN_BUFFER_TOS)
volatile tt_reg_ptr uint32_t* const instrn_buffer = reinterpret_cast<volatile uint32_t*>(INSTRN_BUF_BASE);
#endif
volatile tt_reg_ptr uint* PTR_CONST mailbox_base[4] = {
    reinterpret_cast<volatile uint tt_reg_ptr*>(TENSIX_MAILBOX0_BASE),
    reinterpret_cast<volatile uint tt_reg_ptr*>(TENSIX_MAILBOX1_BASE),
    reinterpret_cast<volatile uint tt_reg_ptr*>(TENSIX_MAILBOX2_BASE),
    reinterpret_cast<volatile uint tt_reg_ptr*>(TENSIX_MAILBOX3_BASE)};
#undef PTR_CONST
}  // namespace ckernel

#if defined(__riscv_tt_init_code)
// The compiler generates this kernel's start-up code: it replaces the call to the function declared
// rvtt_init_data with code that initialises exactly the static objects the kernel has, in place of
// do_crt1's clear and copy of whatever size .bss and .data have. Those objects have no load image
// and are placed in .tt_init_data (see toolchain/main.ld).
extern "C" [[gnu::rvtt_init_data]] void __kernel_init_data();
// Data that is not a variable in the compilation (a table from libgcc, a constant or a string the
// compiler keeps in memory) stays in .data and .bss. The kernel build defines this function, sized
// for the kernel, only for a kernel that has such data (jit_build/kernel_init_leftover.cpp).
// Otherwise this empty one is used; inlined at link time, it leaves no code.
extern "C" [[gnu::weak]] void __kernel_init_leftover() {}
#endif

extern "C" [[gnu::section(".start")]]
uint32_t _start() {
    // Enable GPREL optimizations.
    asm("0: .reloc 0b, R_RISCV_NONE, __global_pointer$");
    mark_stack_usage();
#if defined(DEBUG_NULL_KERNELS) && !defined(DISPATCH_KERNEL)
    wait_for_go_message();
    DeviceZoneScopedMainChildN("TRISC-KERNEL");
#ifdef KERNEL_RUN_TIME
    ckernel::wait(KERNEL_RUN_TIME);
#endif
#else
#if defined(__riscv_tt_init_code)
    // Marks the ELF for the kernel build: this start-up code sets up only what the two calls below
    // cover, so data left in .data and .bss needs __kernel_init_leftover() (see the linker script).
    [[gnu::used, gnu::section(".tt_init_info")]] static const uint32_t kernel_init_is_generated = 1;
    __kernel_init_data();
    __kernel_init_leftover();
#else
    extern uint32_t __kernel_data_lma[];
    do_crt1((uint32_t tt_l1_ptr*)__kernel_data_lma);
#endif

#if defined(UCK_CHLKC_UNPACK)
    // Make sure DBG_FEATURE_DISABLE register is cleared before every kernel is executed
    memory_write(RISCV_DEBUG_REG_DBG_FEATURE_DISABLE, 0);
#endif
#if !defined(UCK_CHLKC_MATH) and defined ALIGN_LOCAL_CBS_TO_REMOTE_CBS
    ALIGN_LOCAL_CBS_TO_REMOTE_CBS
#endif
    wait_for_go_message();
    SAN_HOOK(thread_init());
    RecordPerfCounters();
    DeviceZoneScopedMainChildN("TRISC-KERNEL");
    EARLY_RETURN_FOR_DEBUG
    WAYPOINT("K");
    RiscvPmcBegin();
    run_kernel();
    RiscvPmcEnd();
    WAYPOINT("KD");
    EARLY_RETURN_FOR_DEBUG_EXIT;
#endif
    return measure_stack_usage();
}
