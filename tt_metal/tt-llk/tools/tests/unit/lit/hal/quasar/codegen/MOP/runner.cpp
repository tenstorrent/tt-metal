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

// ---- Template 0: 8-bit low mask in MOP, 24-bit high mask in MOP_CFG ----

extern "C" __attribute__((noinline, used)) void run_template0_short()
{
    Template0Runner::run(4, 0x5);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_short()
{
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 3 /*loop_count*/, 0x5 /*zmask_lo8*/);
}

// Boundary: count == 8 and mask == 0xff needs no MOP_CFG.
extern "C" __attribute__((noinline, used)) void run_template0_boundary()
{
    Template0Runner::run(8, 0xff);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_boundary()
{
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 7 /*loop_count*/, 0xff /*zmask_lo8*/);
}

// Past boundary: count == 9 reads bit 8 from MOP_CFG.
extern "C" __attribute__((noinline, used)) void run_template0_past_boundary()
{
    Template0Runner::run(9, 0x5);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_past_boundary()
{
    TTI_MOP_CFG(0 /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 8 /*loop_count*/, 0x5 /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) void run_template0_long_count()
{
    Template0Runner::run(128, 0x5);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_long_count()
{
    TTI_MOP_CFG(0 /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 127 /*loop_count*/, 0x5 /*zmask_lo8*/);
}

// Iterations > 8 read the upper 24 mask bits, so MOP_CFG writes them first.
extern "C" __attribute__((noinline, used)) void run_template0_wide_mask()
{
    Template0Runner::run(32, 0xabcdef12u);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_wide_mask()
{
    TTI_MOP_CFG(0xabcdefu /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 31 /*loop_count*/, 0x12u /*zmask_lo8*/);
}

// Iterations <= 8 never read the upper 24 mask bits, so MOP_CFG is elided even for a wide mask.
extern "C" __attribute__((noinline, used)) void run_template0_short_wide_mask()
{
    Template0Runner::run(1, 0xabcdef12u);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_short_wide_mask()
{
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 0 /*loop_count*/, 0x12u /*zmask_lo8*/);
}

// SW Bank1 sets done = 1.
extern "C" __attribute__((noinline, used)) void run_template0_bank1()
{
    Template0Runner::run(4, 0x5, mop::Bank::Bank1);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_bank1()
{
    TTI_MOP(0 /*mop_type*/, 1 /*done*/, 3 /*loop_count*/, 0x5 /*zmask_lo8*/);
}

// HW automatic handoff: Keep -> done = 0, Release -> done = 1.
extern "C" __attribute__((noinline, used)) void run_template0_queued_keep()
{
    Template0Runner::run_queued(4, 0x5, mop::BankAction::Keep);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_queued_keep()
{
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 3 /*loop_count*/, 0x5 /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) void run_template0_queued_release()
{
    Template0Runner::run_queued(9, 0x12345u, mop::BankAction::Release);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_queued_release()
{
    TTI_MOP_CFG(0x123u /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 1 /*done*/, 8 /*loop_count*/, 0x45u /*zmask_lo8*/);
}

// Runtime count conditionally emits MOP_CFG only when count > 8.
extern "C" __attribute__((noinline, used)) void run_template0_runtime_count(const std::uint32_t count)
{
    Template0Runner::run(count, 0x5);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_runtime_count(const std::uint32_t count)
{
    // Hoisting the loop count avoids an incidental scheduling difference from the HAL body.
    const std::uint32_t loop_count = count - 1;
    if (count > 8u)
    {
        TTI_MOP_CFG(0 /*zmask_hi24*/);
    }
    TT_MOP(0 /*mop_type*/, 0 /*done*/, loop_count, 0x5 /*zmask_lo8*/);
}

// Constant count <= 8 with runtime mask omits MOP_CFG and the branch.
extern "C" __attribute__((noinline, used)) void run_template0_runtime_mask_short(const std::uint32_t mask)
{
    Template0Runner::run(8, mask);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_runtime_mask_short(const std::uint32_t mask)
{
    TT_MOP(0 /*mop_type*/, 0 /*done*/, 7 /*loop_count*/, mask & 0xffu);
}

// Unrolled loop whose induction count stays <= 8 also elides MOP_CFG and branches.
extern "C" __attribute__((noinline, used)) void run_template0_unrolled_short(const std::uint32_t mask)
{
    for (std::uint32_t i = 1; i <= 4; ++i)
    {
        Template0Runner::run(i, mask);
    }
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_unrolled_short(const std::uint32_t mask)
{
    for (std::uint32_t i = 1; i <= 4; ++i)
    {
        TT_MOP(0 /*mop_type*/, 0 /*done*/, i - 1, mask & 0xffu);
    }
}

// Constant count > 8 with runtime mask writes MOP_CFG unconditionally.
extern "C" __attribute__((noinline, used)) void run_template0_runtime_mask_long(const std::uint32_t mask)
{
    Template0Runner::run(9, mask);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_runtime_mask_long(const std::uint32_t mask)
{
    TT_MOP_CFG(mask >> 8);
    TT_MOP(0 /*mop_type*/, 0 /*done*/, 8 /*loop_count*/, mask & 0xffu);
}

extern "C" __attribute__((noinline, used)) void run_template0_runtime(const std::uint32_t count, const std::uint32_t mask)
{
    Template0Runner::run(count, mask);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_runtime(const std::uint32_t count, const std::uint32_t mask)
{
    // Hoisting the loop count avoids an incidental reassociation difference from the HAL body.
    const std::uint32_t loop_count = count - 1;
    if (count > 8u)
    {
        TT_MOP_CFG(mask >> 8);
    }
    TT_MOP(0 /*mop_type*/, 0 /*done*/, loop_count, mask & 0xffu);
}

// MaskHigh::Preset omits MOP_CFG; configure_mask_high writes the upper 24 bits explicitly.
extern "C" __attribute__((noinline, used)) void run_template0_preset()
{
    Template0Runner::configure_mask_high(0x12345u);
    Template0Runner::run<mop::MaskHigh::Preset>(32, 0x12345u);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_preset()
{
    TTI_MOP_CFG(0x123u /*zmask_hi24*/);
    TTI_MOP(0 /*mop_type*/, 0 /*done*/, 31 /*loop_count*/, 0x45u /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) void run_template0_runtime_preset(const std::uint32_t count, const std::uint32_t mask)
{
    Template0Runner::run<mop::MaskHigh::Preset>(count, mask);
}

extern "C" __attribute__((noinline, used)) void reference_run_template0_runtime_preset(const std::uint32_t count, const std::uint32_t mask)
{
    TT_MOP(0 /*mop_type*/, 0 /*done*/, count - 1, mask & 0xffu);
}

extern "C" __attribute__((noinline, used)) void configure_runtime_mask_high(const std::uint32_t mask)
{
    Template0Runner::configure_mask_high(mask);
}

extern "C" __attribute__((noinline, used)) void reference_configure_runtime_mask_high(const std::uint32_t mask)
{
    TT_MOP_CFG(mask >> 8);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template0_operation_boundary()
{
    return Template0Runner {.count = 8, .mask = 0xffu}.operation();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template0_operation_boundary()
{
    return TT_OP_MOP(0 /*mop_type*/, 0 /*done*/, 7 /*loop_count*/, 0xffu /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template0_operation_bank1_preset()
{
    return Template0Runner {.count = 128, .mask = 0x12345u, .mask_high = mop::MaskHigh::Preset, .bank = mop::Bank::Bank1}.operation();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template0_operation_bank1_preset()
{
    return TT_OP_MOP(0 /*mop_type*/, 1 /*done*/, 127 /*loop_count*/, 0x45u /*zmask_lo8*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template0_operation_queued_release()
{
    return Template0Runner {.count = 3, .mask = 0x5u}.operation(mop::BankAction::Release);
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template0_operation_queued_release()
{
    return TT_OP_MOP(0 /*mop_type*/, 1 /*done*/, 2 /*loop_count*/, 0x5u /*zmask_lo8*/);
}

// ---- Template 1: programmed counts & inline 10-bit outer / 9-bit inner overrides ----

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
    Template1Runner::run(mop::Bank::Bank1);
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_bank1()
{
    TTI_MOP(1 /*mop_type*/, 1 /*done*/, 0 /*loop_count*/, 0 /*zmask_lo8_or_loop_count*/);
}

extern "C" __attribute__((noinline, used)) void run_template1_queued_keep()
{
    Template1Runner::run_queued(mop::BankAction::Keep);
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

extern "C" __attribute__((noinline, used)) void run_template1_const_overrides()
{
    Template1Runner::run(1023u, 511u);
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_const_overrides()
{
    TTI_MOP(1 /*mop_type*/, 0 /*done*/, 1023u >> 6, ((1023u & 0x3fu) << 9) | 511u);
}

extern "C" __attribute__((noinline, used)) void run_template1_runtime_outer(const std::uint32_t outer)
{
    Template1Runner::run(outer);
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_runtime_outer(const std::uint32_t outer)
{
    TT_MOP(1 /*mop_type*/, 0 /*done*/, 0 /*loop_count*/, outer << 9);
}

extern "C" __attribute__((noinline, used)) void run_template1_runtime_both(const std::uint32_t outer, const std::uint32_t inner)
{
    Template1Runner::run(mop::Bank::Bank1, outer, inner);
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_runtime_both(const std::uint32_t outer, const std::uint32_t inner)
{
    TT_MOP(1 /*mop_type*/, 1 /*done*/, 0 /*loop_count*/, (outer << 9) | inner);
}

extern "C" __attribute__((noinline, used)) void run_template1_queued_overrides(const std::uint32_t outer, const std::uint32_t inner)
{
    Template1Runner::run_queued(mop::BankAction::Release, outer, inner);
}

extern "C" __attribute__((noinline, used)) void reference_run_template1_queued_overrides(const std::uint32_t outer, const std::uint32_t inner)
{
    TT_MOP(1 /*mop_type*/, 1 /*done*/, 0 /*loop_count*/, (outer << 9) | inner);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template1_operation_default()
{
    return Template1Runner {}.operation();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template1_operation_default()
{
    return TT_OP_MOP(1 /*mop_type*/, 0 /*done*/, 0 /*loop_count*/, 0 /*zmask_lo8_or_loop_count*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template1_operation_overrides()
{
    return Template1Runner {.outer_count = 0x2a5u, .inner_count = 0x15au, .bank = mop::Bank::Bank1}.operation();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template1_operation_overrides()
{
    return TT_OP_MOP(1 /*mop_type*/, 1 /*done*/, 0x2a5u >> 6, ((0x2a5u & 0x3fu) << 9) | 0x15au);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_template1_operation_queued()
{
    return Template1Runner {.outer_count = 7u, .inner_count = 3u}.operation(mop::BankAction::Release);
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_template1_operation_queued()
{
    return TT_OP_MOP(1 /*mop_type*/, 1 /*done*/, 7u >> 6, ((7u & 0x3fu) << 9) | 3u);
}

//--- asserts.cpp
#include "common.h"

// ASSERT-LABEL: <assert_template0_runtime_count>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void assert_template0_runtime_count(const std::uint32_t count)
{
    Template0Runner::run(count, 0x5u);
}

// ASSERT-LABEL: <assert_template1_runtime_outer>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void assert_template1_runtime_outer(const std::uint32_t outer)
{
    Template1Runner::run(outer);
}

// ASSERT-LABEL: <assert_template1_runtime_inner>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void assert_template1_runtime_inner(const std::uint32_t inner)
{
    Template1Runner::run(0u, inner);
}

// ASSERT-LABEL: <assert_template1_update_count>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void assert_template1_update_count(const std::uint32_t inner)
{
    mop::update(mop::inner_count, inner);
}

// ASSERT-LABEL: <assert_template1_loop_count>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void assert_template1_loop_count(const std::uint32_t outer)
{
    mop::program(mop::loop(outer, mop::loop(1u, 0x10001000u)));
}
