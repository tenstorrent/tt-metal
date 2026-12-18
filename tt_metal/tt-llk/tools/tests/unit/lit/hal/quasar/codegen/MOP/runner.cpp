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

using Template0Runner = mop::Runner<mop::MopTemplate::Template0>;
using Template1Runner = mop::Runner<mop::MopTemplate::Template1>;

//--- codegen.cpp
#include "common.h"

// ---- Template 0: compile-time count and mask; 8-bit low mask in MOP, 24-bit high mask in MOP_CFG ----

extern "C" __attribute__((noinline, used)) void run_template0_short()
{
    Template0Runner::run<4, 0x5u>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_short()
{
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 3 /*loop_count*/, 0x5 /*zmask_lo8*/);
}

// Boundary: count == 8 and mask == 0xff needs no MOP_CFG.
extern "C" __attribute__((noinline, used)) void run_template0_boundary()
{
    Template0Runner::run<8, 0xffu>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_boundary()
{
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 7 /*loop_count*/, 0xff /*zmask_lo8*/);
}

// Past boundary: count == 9 reads bit 8 from MOP_CFG.
extern "C" __attribute__((noinline, used)) void run_template0_past_boundary()
{
    Template0Runner::run<9, 0x145u>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_past_boundary()
{
    TTI_MOP_CFG(0x1u /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 8 /*loop_count*/, 0x45u /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) void run_template0_long_count()
{
    Template0Runner::run<128, 0x5u>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_long_count()
{
    TTI_MOP_CFG(0 /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 127 /*loop_count*/, 0x5 /*zmask_lo8*/);
}

// Iterations > 8 read the upper 24 mask bits, so MOP_CFG writes them first.
extern "C" __attribute__((noinline, used)) void run_template0_wide_mask()
{
    Template0Runner::run<32, 0xabcdef12u>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_wide_mask()
{
    TTI_MOP_CFG(0xabcdefu /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 31 /*loop_count*/, 0x12u /*zmask_lo8*/);
}

// SW Bank1 sets done = 1.
extern "C" __attribute__((noinline, used)) void run_template0_bank1()
{
    Template0Runner::run<4, 0x5u, mop::MaskHigh::Auto, mop::Bank::Bank1>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_bank1()
{
    TTI_MOP(0 /*mop_type*/, 1 /*done*/, 3 /*loop_count*/, 0x5 /*zmask_lo8*/);
}

// HW automatic handoff: Keep -> done = 0, Release -> done = 1.
extern "C" __attribute__((noinline, used)) void run_template0_queued_keep()
{
    Template0Runner::run_queued<4, 0x5u, mop::MaskHigh::Auto, mop::BankAction::Keep>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_queued_keep()
{
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 3 /*loop_count*/, 0x5 /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) void run_template0_queued_release()
{
    Template0Runner::run_queued<9, 0x145u>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_queued_release()
{
    TTI_MOP_CFG(0x1u /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 1 /*done*/, 8 /*loop_count*/, 0x45u /*zmask_lo8*/);
}

// MaskHigh::Preset omits MOP_CFG; configure_mask_high writes the upper 24 bits explicitly.
extern "C" __attribute__((noinline, used)) void run_template0_preset()
{
    Template0Runner::configure_mask_high<0x12345u>();
    Template0Runner::run<32, 0x12345u, mop::MaskHigh::Preset>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_preset()
{
    TTI_MOP_CFG(0x123u /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 31 /*loop_count*/, 0x45u /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template0_operation_boundary()
{
    return Template0Runner::operation<8, 0xffu>().word;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template0_operation_boundary()
{
    return TT_OP_MOP(0 /*mop_type*/, 0 /*done*/, 7 /*loop_count*/, 0xffu /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template0_operation_bank1_preset()
{
    return Template0Runner::operation<128, 0x12345u, mop::MaskHigh::Preset, mop::Bank::Bank1>().word;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template0_operation_bank1_preset()
{
    return TT_OP_MOP(0 /*mop_type*/, 1 /*done*/, 127 /*loop_count*/, 0x45u /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template0_operation_queued_release()
{
    return Template0Runner::operation_queued<3, 0x5u>().word;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template0_operation_queued_release()
{
    return TT_OP_MOP(0 /*mop_type*/, 1 /*done*/, 2 /*loop_count*/, 0x5u /*zmask_lo8*/);
}

// ---- Template 1: programmed counts and compile-time 10-bit outer / 9-bit inner overrides ----

extern "C" __attribute__((noinline, used)) void run_template1_bank0()
{
    Template1Runner::run();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_bank0()
{
    TTI_MOP(1 /*mop_type*/, 0 /*done*/, 0 /*loop_count*/, 0 /*zmask_lo8_or_loop_count*/);
}

extern "C" __attribute__((noinline, used)) void run_template1_bank1()
{
    Template1Runner::run<mop::Overrides {}, mop::Bank::Bank1>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_bank1()
{
    TTI_MOP(1 /*mop_type*/, 1 /*done*/, 0 /*loop_count*/, 0 /*zmask_lo8_or_loop_count*/);
}

extern "C" __attribute__((noinline, used)) void run_template1_queued_keep()
{
    Template1Runner::run_queued<mop::Overrides {}, mop::BankAction::Keep>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_queued_keep()
{
    TTI_MOP(1 /*mop_type*/, 0 /*done*/, 0 /*loop_count*/, 0 /*zmask_lo8_or_loop_count*/);
}

extern "C" __attribute__((noinline, used)) void run_template1_queued_release()
{
    Template1Runner::run_queued();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_queued_release()
{
    TTI_MOP(1 /*mop_type*/, 1 /*done*/, 0 /*loop_count*/, 0 /*zmask_lo8_or_loop_count*/);
}

extern "C" __attribute__((noinline, used)) void run_template1_max_overrides()
{
    Template1Runner::run<mop::Overrides {.outer = 1023u, .inner = 511u}>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_max_overrides()
{
    TTI_MOP(1 /*mop_type*/, 0 /*done*/, 1023u >> 6, ((1023u & 0x3fu) << 9) | 511u);
}

extern "C" __attribute__((noinline, used)) void run_template1_outer_only()
{
    Template1Runner::run<mop::Overrides {.outer = 5u}>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_outer_only()
{
    TTI_MOP(1 /*mop_type*/, 0 /*done*/, 0 /*loop_count*/, 5u << 9);
}

extern "C" __attribute__((noinline, used)) void run_template1_bank1_overrides()
{
    Template1Runner::run<mop::Overrides {.outer = 3u, .inner = 4u}, mop::Bank::Bank1>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_bank1_overrides()
{
    TTI_MOP(1 /*mop_type*/, 1 /*done*/, 0 /*loop_count*/, (3u << 9) | 4u);
}

extern "C" __attribute__((noinline, used)) void run_template1_queued_overrides()
{
    Template1Runner::run_queued<mop::Overrides {.outer = 3u, .inner = 4u}>();
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_queued_overrides()
{
    TTI_MOP(1 /*mop_type*/, 1 /*done*/, 0 /*loop_count*/, (3u << 9) | 4u);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template1_operation_default()
{
    return Template1Runner::operation().word;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template1_operation_default()
{
    return TT_OP_MOP(1 /*mop_type*/, 0 /*done*/, 0 /*loop_count*/, 0 /*zmask_lo8_or_loop_count*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template1_operation_overrides()
{
    return Template1Runner::operation<mop::Overrides {.outer = 0x2a5u, .inner = 0x15au}, mop::Bank::Bank1>().word;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template1_operation_overrides()
{
    return TT_OP_MOP(1 /*mop_type*/, 1 /*done*/, 0x2a5u >> 6, ((0x2a5u & 0x3fu) << 9) | 0x15au);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template1_operation_queued()
{
    return Template1Runner::operation_queued<mop::Overrides {.outer = 7u, .inner = 3u}>().word;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template1_operation_queued()
{
    return TT_OP_MOP(1 /*mop_type*/, 1 /*done*/, 7u >> 6, ((7u & 0x3fu) << 9) | 3u);
}

//--- asserts.cpp
#include "common.h"

// ASSERT-LABEL: <assert_template1_end_op>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void assert_template1_end_op(hal::Operation end)
{
    mop::program(mop::outer<2>(mop::inner<1>(hal::nop::operation::scalar()), end, hal::nop::operation::vector()));
}
