// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
// clang-format on

//--- common.h
#pragma once

#include <cstdint>

#include "hal/mop.h"

namespace mop = hal::mop;

inline constexpr mop::Slot<mop::MopTemplate::Template0> MASK {};
inline constexpr mop::Slot<mop::MopTemplate::Template0, mop::Bank::Bank1> MASK_BANK1 {};
inline constexpr mop::Queue<mop::MopTemplate::Template0> MASK_QUEUE {};
inline constexpr mop::Slot<mop::MopTemplate::Template1> LOOP {};
inline constexpr mop::Slot<mop::MopTemplate::Template1, mop::Bank::Bank1> LOOP_BANK1 {};
inline constexpr mop::Queue<mop::MopTemplate::Template1> LOOP_QUEUE {};

//--- codegen.cpp
#include "common.h"

// Template 0 keeps the low 8 mask bits in MOP and the upper 24 in MOP_CFG.

extern "C" __attribute__((noinline, used)) void run_template0_short()
{
    MASK.run<4, 0x5u>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_short()
{
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 3 /*loop_count*/, 0x5 /*zmask_lo8*/);
}

// Boundary: count == 8 and mask == 0xff needs no MOP_CFG.
extern "C" __attribute__((noinline, used)) void run_template0_boundary()
{
    MASK.run<8, 0xffu>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_boundary()
{
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 7 /*loop_count*/, 0xff /*zmask_lo8*/);
}

// Past boundary: count == 9 reads bit 8 from MOP_CFG.
extern "C" __attribute__((noinline, used)) void run_template0_past_boundary()
{
    MASK.run<9, 0x145u>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_past_boundary()
{
    TTI_MOP_CFG(0x1u /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 8 /*loop_count*/, 0x45u /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) void run_template0_long_count()
{
    MASK.run<128, 0x5u>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_long_count()
{
    TTI_MOP_CFG(0 /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 127 /*loop_count*/, 0x5 /*zmask_lo8*/);
}

// Iterations > 8 read the upper 24 mask bits, so MOP_CFG writes them first.
extern "C" __attribute__((noinline, used)) void run_template0_wide_mask()
{
    MASK.run<32, 0xabcdef12u>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_wide_mask()
{
    TTI_MOP_CFG(0xabcdefu /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 31 /*loop_count*/, 0x12u /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) void run_template0_bank1()
{
    MASK_BANK1.run<4, 0x5u>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_bank1()
{
    TTI_MOP(0 /*mop_type*/, 1 /*done*/, 3 /*loop_count*/, 0x5 /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) void run_template0_queued_keep()
{
    MASK_QUEUE.run<4, 0x5u, mop::MaskHigh::Auto, mop::BankAction::Keep>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_queued_keep()
{
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 3 /*loop_count*/, 0x5 /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) void run_template0_queued_release()
{
    MASK_QUEUE.run<9, 0x145u>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_queued_release()
{
    TTI_MOP_CFG(0x1u /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 1 /*done*/, 8 /*loop_count*/, 0x45u /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) void run_template0_preset()
{
    MASK.configure_mask_high<0x12345u>();
    MASK.run<32, 0x12345u, mop::MaskHigh::Preset>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_preset()
{
    TTI_MOP_CFG(0x123u /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 31 /*loop_count*/, 0x45u /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template0_operation_boundary()
{
    return MASK.operation<8, 0xffu>().word;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template0_operation_boundary()
{
    return TT_OP_MOP(0 /*mop_type*/, 0 /*done*/, 7 /*loop_count*/, 0xffu /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template0_operation_bank1_preset()
{
    return MASK_BANK1.operation<128, 0x12345u, mop::MaskHigh::Preset>().word;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template0_operation_bank1_preset()
{
    return TT_OP_MOP(0 /*mop_type*/, 1 /*done*/, 127 /*loop_count*/, 0x45u /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template0_operation_queued_release()
{
    return MASK_QUEUE.operation<3, 0x5u>().word;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template0_operation_queued_release()
{
    return TT_OP_MOP(0 /*mop_type*/, 1 /*done*/, 2 /*loop_count*/, 0x5u /*zmask_lo8*/);
}

// Template 1 overrides are 10 bits for the outer count and 9 bits for the inner count.

extern "C" __attribute__((noinline, used)) void run_template1_bank0()
{
    LOOP.run();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_bank0()
{
    TTI_MOP(1 /*mop_type*/, 0 /*done*/, 0 /*loop_count*/, 0 /*zmask_lo8_or_loop_count*/);
}

extern "C" __attribute__((noinline, used)) void run_template1_bank1()
{
    LOOP_BANK1.run();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_bank1()
{
    TTI_MOP(1 /*mop_type*/, 1 /*done*/, 0 /*loop_count*/, 0 /*zmask_lo8_or_loop_count*/);
}

extern "C" __attribute__((noinline, used)) void run_template1_queued_keep()
{
    LOOP_QUEUE.run<mop::Overrides {}, mop::BankAction::Keep>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_queued_keep()
{
    TTI_MOP(1 /*mop_type*/, 0 /*done*/, 0 /*loop_count*/, 0 /*zmask_lo8_or_loop_count*/);
}

extern "C" __attribute__((noinline, used)) void run_template1_queued_release()
{
    LOOP_QUEUE.run();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_queued_release()
{
    TTI_MOP(1 /*mop_type*/, 1 /*done*/, 0 /*loop_count*/, 0 /*zmask_lo8_or_loop_count*/);
}

extern "C" __attribute__((noinline, used)) void run_template1_max_overrides()
{
    LOOP.run<mop::Overrides {.outer = 1023u, .inner = 511u}>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_max_overrides()
{
    TTI_MOP(1 /*mop_type*/, 0 /*done*/, 1023u >> 6, ((1023u & 0x3fu) << 9) | 511u);
}

extern "C" __attribute__((noinline, used)) void run_template1_outer_only()
{
    LOOP.run<mop::Overrides {.outer = 5u}>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_outer_only()
{
    TTI_MOP(1 /*mop_type*/, 0 /*done*/, 0 /*loop_count*/, 5u << 9);
}

extern "C" __attribute__((noinline, used)) void run_template1_bank1_overrides()
{
    LOOP_BANK1.run<mop::Overrides {.outer = 3u, .inner = 4u}>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_bank1_overrides()
{
    TTI_MOP(1 /*mop_type*/, 1 /*done*/, 0 /*loop_count*/, (3u << 9) | 4u);
}

extern "C" __attribute__((noinline, used)) void run_template1_queued_overrides()
{
    LOOP_QUEUE.run<mop::Overrides {.outer = 3u, .inner = 4u}>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_queued_overrides()
{
    TTI_MOP(1 /*mop_type*/, 1 /*done*/, 0 /*loop_count*/, (3u << 9) | 4u);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template1_operation_default()
{
    return LOOP.operation().word;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template1_operation_default()
{
    return TT_OP_MOP(1 /*mop_type*/, 0 /*done*/, 0 /*loop_count*/, 0 /*zmask_lo8_or_loop_count*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template1_operation_overrides()
{
    return LOOP_BANK1.operation<mop::Overrides {.outer = 0x2a5u, .inner = 0x15au}>().word;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template1_operation_overrides()
{
    return TT_OP_MOP(1 /*mop_type*/, 1 /*done*/, 0x2a5u >> 6, ((0x2a5u & 0x3fu) << 9) | 0x15au);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template1_operation_queued()
{
    return LOOP_QUEUE.operation<mop::Overrides {.outer = 7u, .inner = 3u}>().word;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template1_operation_queued()
{
    return TT_OP_MOP(1 /*mop_type*/, 1 /*done*/, 7u >> 6, ((7u & 0x3fu) << 9) | 3u);
}

// An op programs its slot in init and runs it in execute; both name the same slot, so the bank cannot diverge.
inline constexpr mop::Slot<mop::MopTemplate::Template1, mop::Bank::Bank1> SPLIT_LOOP {};

extern "C" __attribute__((noinline, used)) void split_init()
{
    SPLIT_LOOP.program(mop::outer<2>(mop::inner<4>(hal::nop::operation::scalar())));
}

extern "C" __attribute__((noinline, used)) void reference_split_init()
{
    volatile mop_config_regs_t *regs = reinterpret_cast<volatile mop_config_regs_t *>(MOP_CFG_BASE);
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK1_LOOP0_LEN         = 2;
    regs->BANK1_LOOP1_LEN         = 4;
    regs->BANK1_LOOP_START_INSTR0 = TT_OP_NOP;
    regs->BANK1_LOOP_END_INSTR0   = TT_OP_NOP;
    regs->BANK1_LOOP_INSTR0       = hal::nop::operation::scalar().word;
    regs->BANK1_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK1_LOOP0_LAST_INSTR  = hal::nop::operation::scalar().word;
    regs->BANK1_LOOP1_LAST_INSTR  = hal::nop::operation::scalar().word;
}

extern "C" __attribute__((noinline, used)) void split_execute()
{
    SPLIT_LOOP.run<mop::Overrides {.inner = 3u}>();
}

extern "C" __attribute__((noinline, used)) void reference_split_execute()
{
    TTI_MOP(1 /*mop_type*/, 1 /*done*/, 0 /*loop_count*/, 3u /*zmask_lo8_or_loop_count*/);
}

//--- asserts.cpp
#include "common.h"

// ASSERT-LABEL: <assert_template1_end_op>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void assert_template1_end_op(hal::Operation end)
{
    LOOP.program(mop::outer<2>(mop::inner<1>(hal::nop::operation::scalar()), end, hal::nop::operation::vector()));
}
