// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_objdump} -h %t/codegen.o | FileCheck %s --check-prefix=NO_RODATA
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
//
// NO_RODATA-NOT: .rodata
// clang-format on

// Compare each hal::rwc counter function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

//--- common.h
#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "hal/mop.h"
#include "hal/rwc.h"

//--- codegen.cpp
#include "common.h"

namespace rwc = hal::rwc;

// -----------------------------------------------------------------------------
// Layer 2: Compile-time single-instruction SETRWC plans (uniform & mixed-mode)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void setrwc_single_plans()
{
    rwc::set<rwc::reset_all_math(rwc::ClearDvalid::SrcB)>();
    rwc::set<rwc::Counters {.src_a = rwc::Clear {}, .src_b = rwc::Clear {}, .clear_dvalid = rwc::ClearDvalid::Both}>();
    rwc::set<rwc::Counters {.dest = rwc::Set(64u)}>();
    rwc::set<rwc::Counters {.src_a = rwc::Set(16u), .dest = rwc::Set(16u), .clear_dvalid = rwc::ClearDvalid::SrcA}>();
    rwc::set<rwc::Counters {.dest = rwc::AdvanceCr(512u)}>();
    rwc::set<rwc::Counters {.dest = rwc::Save(32u)}>();
    rwc::set<rwc::Counters {.dest = rwc::Save {}, .fidelity = rwc::Clear {}, .clear_dvalid = rwc::ClearDvalid::SrcB}>();
    rwc::set<rwc::Counters {.fidelity = rwc::Clear {}}>();
    rwc::set<rwc::Counters {.sfpu_sp = rwc::Set(256u)}>();

    // Mixed-mode single SETRWC: Clear + Rewind, Clear + Save, Set + AdvanceCr + Fidelity.
    rwc::set<rwc::Counters {
        .src_a        = rwc::Clear {},
        .src_b        = rwc::Clear {},
        .dest         = rwc::Rewind {},
        .fidelity     = rwc::Clear {},
        .clear_dvalid = rwc::ClearDvalid::Both,
    }>();
    rwc::set<rwc::Counters {
        .src_a        = rwc::Clear {},
        .src_b        = rwc::Clear {},
        .dest         = rwc::Save {},
        .fidelity     = rwc::Clear {},
        .clear_dvalid = rwc::ClearDvalid::SrcA,
    }>();
    rwc::set<rwc::Counters {.src_a = rwc::Set(16u), .dest = rwc::AdvanceCr(16u), .fidelity = rwc::Clear {}}>();

    // Step(0) normalizes to no-op and does not emit an empty INCRWC.
    rwc::set<rwc::Counters {.src_a = rwc::Step(0u), .dest = rwc::Set(8u)}>();
}

extern "C" __attribute__((noinline, used)) void reference_setrwc_single_plans()
{
    TTI_SETRWC(ckernel::p_setrwc::CLR_B, 0u, 0u, ckernel::p_setrwc::SET_ABD_F);
    TTI_SETRWC(ckernel::p_setrwc::CLR_AB, 0u, 0u, ckernel::p_setrwc::SET_AB);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 64u, ckernel::p_setrwc::SET_D);
    TTI_SETRWC(ckernel::p_setrwc::CLR_A, 0u, 16u, ckernel::p_setrwc::SET_AD);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, ckernel::p_setrwc::CR_D, 512u, ckernel::p_setrwc::SET_D);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, ckernel::p_setrwc::CR_D | ckernel::p_setrwc::C_TO_CR_MODE, 32u, ckernel::p_setrwc::SET_D);
    TTI_SETRWC(ckernel::p_setrwc::CLR_B, ckernel::p_setrwc::CR_D | ckernel::p_setrwc::C_TO_CR_MODE, 0u, ckernel::p_setrwc::SET_D | ckernel::p_setrwc::SET_F);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 0u, ckernel::p_setrwc::SET_F);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 256u, 0x10u);

    TTI_SETRWC(ckernel::p_setrwc::CLR_AB, ckernel::p_setrwc::CR_D, 0u, ckernel::p_setrwc::SET_ABD_F);
    TTI_SETRWC(ckernel::p_setrwc::CLR_A, ckernel::p_setrwc::CR_D | ckernel::p_setrwc::C_TO_CR_MODE, 0u, ckernel::p_setrwc::SET_ABD_F);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, ckernel::p_setrwc::CR_D, 16u, ckernel::p_setrwc::SET_AD | ckernel::p_setrwc::SET_F);

    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 8u, ckernel::p_setrwc::SET_D);
}

// -----------------------------------------------------------------------------
// Layer 2: Compile-time INCRWC and unsplit 2-candidate multi-instruction plans
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void incrwc_and_multi_plans()
{
    // Pure Step / in-range AdvanceCr / Rewind -> 1 TTI_INCRWC (prefers INCRWC on equal-cost ties).
    rwc::set<rwc::Counters {.src_a = rwc::Step(8u), .src_b = rwc::Step(16u), .dest = rwc::Step(64u)}>();
    rwc::set<rwc::Counters {.src_a = rwc::Rewind {}, .src_b = rwc::AdvanceCr(4u), .dest = rwc::AdvanceCr(255u)}>();
    rwc::set<rwc::Counters {.dest = rwc::Step(16u)}>();
    rwc::set<rwc::Counters {.dest = rwc::AdvanceCr(128u)}>();
    rwc::set<rwc::Counters {.dest = rwc::Rewind {}}>();
    rwc::set<rwc::Counters {.src_a = rwc::Rewind {}, .src_b = rwc::Rewind {}, .dest = rwc::Rewind {}}>();

    // Step + control-only SETRWC -> 2 ops (SETRWC first, INCRWC last).
    rwc::set<rwc::Counters {.dest = rwc::Step(8u), .clear_dvalid = rwc::ClearDvalid::SrcA}>();
    rwc::set<rwc::Counters {.dest = rwc::Step(8u), .fidelity = rwc::Clear {}}>();

    // Equal-cost control tie-break: Candidate B (1 SETRWC + 1 INCRWC) preferred over Candidate A (2 SETRWCs).
    rwc::set<rwc::Counters {.src_a = rwc::Rewind {}, .dest = rwc::AdvanceCr(8u), .fidelity = rwc::Clear {}}>();

    // Distinct SETRWC values -> 2 TTI_SETRWCs (clear_dvalid attached once to sets[0]).
    rwc::set<rwc::Counters {.src_a = rwc::Set(16u), .dest = rwc::Set(64u), .clear_dvalid = rwc::ClearDvalid::SrcA}>();

    // Boundary 31 vs 32 and 255 vs 256 with Step.
    rwc::set<rwc::Counters {.src_a = rwc::Step(1u), .src_b = rwc::AdvanceCr(31u), .dest = rwc::AdvanceCr(255u)}>();
    rwc::set<rwc::Counters {.src_a = rwc::Step(1u), .src_b = rwc::AdvanceCr(32u)}>();
    rwc::set<rwc::Counters {.src_a = rwc::Step(8u), .dest = rwc::AdvanceCr(256u)}>();

    // Mandatory SETRWC + 2 distinct in-range AdvanceCrs -> 1 TTI_SETRWC + 1 TTI_INCRWC (2 ops, not 3).
    rwc::set<rwc::Counters {.src_a = rwc::Clear {}, .src_b = rwc::AdvanceCr(8u), .dest = rwc::AdvanceCr(64u)}>();

    // Dest Save cannot share a SETRWC with SfpuSp (must emit 2 TTI_SETRWCs, even for value 0).
    rwc::set<rwc::Counters {.dest = rwc::Save(8u), .sfpu_sp = rwc::Set(8u)}>();
    rwc::set<rwc::Counters {.dest = rwc::Save(0u), .sfpu_sp = rwc::Clear {}}>();

    // 3- and 4-instruction unsplit plans.
    rwc::set<rwc::Counters {.src_a = rwc::Step(4u), .src_b = rwc::Set(16u), .dest = rwc::Set(64u)}>();
    rwc::set<rwc::Counters {.src_a = rwc::Set(1u), .src_b = rwc::Set(2u), .dest = rwc::Set(3u), .sfpu_sp = rwc::Set(4u)}>();
}

extern "C" __attribute__((noinline, used)) void reference_incrwc_and_multi_plans()
{
    TTI_INCRWC(0u, 8u, 16u, 64u);
    TTI_INCRWC(ckernel::p_setrwc::CR_ABD, 0u, 4u, 255u);
    TTI_INCRWC(0u, 0u, 0u, 16u);
    TTI_INCRWC(ckernel::p_setrwc::CR_D, 0u, 0u, 128u);
    TTI_INCRWC(ckernel::p_setrwc::CR_D, 0u, 0u, 0u);
    TTI_INCRWC(ckernel::p_setrwc::CR_ABD, 0u, 0u, 0u);

    TTI_SETRWC(ckernel::p_setrwc::CLR_A, 0u, 0u, 0u);
    TTI_INCRWC(0u, 0u, 0u, 8u);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 0u, ckernel::p_setrwc::SET_F);
    TTI_INCRWC(0u, 0u, 0u, 8u);

    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 0u, ckernel::p_setrwc::SET_F);
    TTI_INCRWC(ckernel::p_setrwc::CR_A | ckernel::p_setrwc::CR_D, 0u, 0u, 8u);

    TTI_SETRWC(ckernel::p_setrwc::CLR_A, 0u, 16u, ckernel::p_setrwc::SET_A);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 64u, ckernel::p_setrwc::SET_D);

    TTI_INCRWC(ckernel::p_setrwc::CR_B | ckernel::p_setrwc::CR_D, 1u, 31u, 255u);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, ckernel::p_setrwc::CR_B, 32u, ckernel::p_setrwc::SET_B);
    TTI_INCRWC(0u, 1u, 0u, 0u);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, ckernel::p_setrwc::CR_D, 256u, ckernel::p_setrwc::SET_D);
    TTI_INCRWC(0u, 8u, 0u, 0u);

    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 0u, ckernel::p_setrwc::SET_A);
    TTI_INCRWC(ckernel::p_setrwc::CR_B | ckernel::p_setrwc::CR_D, 0u, 8u, 64u);

    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, ckernel::p_setrwc::CR_D | ckernel::p_setrwc::C_TO_CR_MODE, 8u, ckernel::p_setrwc::SET_D);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 8u, 0x10u);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, ckernel::p_setrwc::CR_D | ckernel::p_setrwc::C_TO_CR_MODE, 0u, ckernel::p_setrwc::SET_D);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 0u, 0x10u);

    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 16u, ckernel::p_setrwc::SET_B);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 64u, ckernel::p_setrwc::SET_D);
    TTI_INCRWC(0u, 4u, 0u, 0u);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 1u, ckernel::p_setrwc::SET_A);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 2u, ckernel::p_setrwc::SET_B);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 3u, ckernel::p_setrwc::SET_D);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, 4u, 0x10u);
}

// -----------------------------------------------------------------------------
// Layer 1: Explicit runtime SetRwc and IncRwc (exact parity, zero branches)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void setrwc_runtime(const std::uint32_t dest_row, const std::uint32_t delta, const std::uint32_t sp)
{
    rwc::set(rwc::SetRwc {.value = dest_row, .dest = rwc::DestSetMode::Set});
    rwc::set(rwc::SetRwc {.value = delta, .src_a = rwc::SetMode::AdvanceCr, .dest = rwc::DestSetMode::AdvanceCr});
    rwc::set(rwc::SetRwc {.value = delta, .dest = rwc::DestSetMode::Save});
    rwc::set(rwc::SetRwc {.value = sp, .sfpu_sp = true});
}

extern "C" __attribute__((noinline, used)) void reference_setrwc_runtime(const std::uint32_t dest_row, const std::uint32_t delta, const std::uint32_t sp)
{
    TT_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, dest_row, ckernel::p_setrwc::SET_D);
    TT_SETRWC(ckernel::p_setrwc::CLR_NONE, ckernel::p_setrwc::CR_A | ckernel::p_setrwc::CR_D, delta, ckernel::p_setrwc::SET_AD);
    TT_SETRWC(ckernel::p_setrwc::CLR_NONE, ckernel::p_setrwc::CR_D | ckernel::p_setrwc::C_TO_CR_MODE, delta, ckernel::p_setrwc::SET_D);
    TT_SETRWC(ckernel::p_setrwc::CLR_NONE, 0u, sp, 0x10u);
}

extern "C" __attribute__((noinline, used)) void incrwc_runtime(const std::uint32_t a, const std::uint32_t b, const std::uint32_t d)
{
    rwc::set(rwc::IncRwc {.src_a = rwc::Step(a), .src_b = rwc::AdvanceCr(b), .dest = rwc::Step(d)});
}

extern "C" __attribute__((noinline, used)) void reference_incrwc_runtime(const std::uint32_t a, const std::uint32_t b, const std::uint32_t d)
{
    TT_INCRWC(ckernel::p_setrwc::CR_B, a, b, d);
}

// Runtime .operation() must produce the exact encoded word without dropping operands.
extern "C" __attribute__((noinline, used)) std::uint32_t runtime_operation_shared(const std::uint32_t x)
{
    return static_cast<std::uint32_t>(rwc::SetRwc {.value = x, .src_a = rwc::SetMode::AdvanceCr, .dest = rwc::DestSetMode::AdvanceCr}.operation());
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_runtime_operation_shared(const std::uint32_t x)
{
    return TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, ckernel::p_setrwc::CR_A | ckernel::p_setrwc::CR_D, x, ckernel::p_setrwc::SET_AD);
}

// -----------------------------------------------------------------------------
// MOP Template 1 composition with operation<Counters>()
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void program_mop_with_rwc()
{
    hal::mop::program(hal::mop::loop(
        1u,
        rwc::operation<rwc::reset_all_math()>(),
        hal::mop::loop(4u, rwc::operation<rwc::Counters {.src_a = rwc::Step(8u), .dest = rwc::Step(8u)}>()),
        rwc::operation<rwc::Counters {
            .src_a        = rwc::Clear {},
            .src_b        = rwc::Clear {},
            .dest         = rwc::Rewind {},
            .fidelity     = rwc::Clear {},
            .clear_dvalid = rwc::ClearDvalid::Both,
        }>()));
}

extern "C" __attribute__((noinline, used)) void reference_program_mop_with_rwc()
{
    constexpr std::uint32_t start_op = TT_OP_SETRWC(0u, 0u, 0u, ckernel::p_setrwc::SET_ABD_F);
    constexpr std::uint32_t loop_op  = TT_OP_INCRWC(0u, 8u, 0u, 8u);
    constexpr std::uint32_t end_op   = TT_OP_SETRWC(ckernel::p_setrwc::CLR_AB, ckernel::p_setrwc::CR_D, 0u, ckernel::p_setrwc::SET_ABD_F);

    hal::sync::wait::mop_expander_idle();
    auto* const regs              = reinterpret_cast<volatile mop_config_regs_t*>(MOP_CFG_BASE);
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 1u;
    regs->BANK0_LOOP1_LEN         = 4u;
    regs->BANK0_LOOP_START_INSTR0 = start_op;
    regs->BANK0_LOOP_END_INSTR0   = end_op;
    regs->BANK0_LOOP_END_INSTR1   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = loop_op;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = loop_op;
    regs->BANK0_LOOP1_LAST_INSTR  = loop_op;
}

//--- asserts.cpp
#include "common.h"

namespace rwc = hal::rwc;

// ASSERT-LABEL: <assert_valid_constants>:
// ASSERT-NOT: ebreak
// ASSERT-NOT: memset
// ASSERT: ret
extern "C" __attribute__((noinline, used)) void assert_valid_constants()
{
    rwc::set<rwc::Counters {.dest = rwc::Set(rwc::SETRWC_VAL_MAX)}>();
    rwc::set<rwc::Counters {.dest = rwc::Save(rwc::SETRWC_VAL_MAX)}>();
    rwc::set<rwc::Counters {.sfpu_sp = rwc::Set(rwc::SETRWC_VAL_MAX)}>();
    rwc::set<rwc::Counters {.src_a = rwc::Step(rwc::INCRWC_SRC_MAX), .src_b = rwc::AdvanceCr(rwc::INCRWC_SRC_MAX), .dest = rwc::Step(rwc::INCRWC_DEST_MAX)}>();
    // Layer 1 allows explicit Step(0) as a hardware no-op without trapping.
    rwc::set(rwc::IncRwc {.dest = rwc::Step(0u)});
}

// ASSERT-LABEL: <checked_runtime_setrwc>:
// ASSERT-NOT: addi sp,sp,
// ASSERT-NOT: memset
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_runtime_setrwc(const std::uint32_t value)
{
    rwc::set(rwc::SetRwc {.value = value, .dest = rwc::DestSetMode::Set});
}

// ASSERT-LABEL: <checked_runtime_incrwc>:
// ASSERT-NOT: addi sp,sp,
// ASSERT-NOT: memset
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_runtime_incrwc(const std::uint32_t dest)
{
    rwc::set(rwc::IncRwc {.dest = rwc::Step(dest)});
}

// ASSERT-LABEL: <checked_runtime_incrwc_cr>:
// ASSERT-NOT: addi sp,sp,
// ASSERT-NOT: memset
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_runtime_incrwc_cr(const std::uint32_t b)
{
    rwc::set(rwc::IncRwc {.src_a = rwc::Step(1u), .src_b = rwc::AdvanceCr(b)});
}
