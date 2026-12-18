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

// Compare each hal::tensix_registers clear function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

//--- common.h
#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "hal/mop.h"
#include "hal/rwc.h"
#include "hal/sync.h"
#include "hal/tensix_registers.h"

//--- codegen.cpp
#include "common.h"

namespace tr = hal::tensix_registers;

// -----------------------------------------------------------------------------
// ZEROSRC: zero-fill and -inf fill across Write / Read / All banks and formats
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void zero_src_ops()
{
    tr::SrcA.zero<tr::SrcBank::Read>();
    tr::SrcB.zero<tr::SrcBank::Write>();
    (tr::SrcA | tr::SrcB).zero<tr::SrcBank::Read>();
    (tr::SrcA | tr::SrcB).zero<tr::SrcBank::All>();
    tr::SrcA.fill_neginf<tr::SrcBank::Write, tr::NegInfFormat::Fp5Exp>();
    tr::SrcB.fill_neginf<tr::SrcBank::Read, tr::NegInfFormat::Fp8Exp>();
    (tr::SrcA | tr::SrcB).fill_neginf<tr::SrcBank::Write, tr::NegInfFormat::Int>();
    tr::SrcA.fill_neginf<tr::SrcBank::All, tr::NegInfFormat::PackedFp8Exp>();
    tr::SrcB.fill_neginf<tr::SrcBank::All, tr::NegInfFormat::PackedInt>();
}

extern "C" __attribute__((noinline, used)) void reference_zero_src_ops()
{
    TTI_ZEROSRC(0u, 0u, 0u, 0u, ckernel::p_zerosrc::READ_BANK, ckernel::p_zerosrc::CURR_BANK, ckernel::p_zerosrc::CLR_A);
    TTI_ZEROSRC(0u, 0u, 0u, 0u, ckernel::p_zerosrc::WRITE_BANK, ckernel::p_zerosrc::CURR_BANK, ckernel::p_zerosrc::CLR_B);
    TTI_ZEROSRC(0u, 0u, 0u, 0u, ckernel::p_zerosrc::READ_BANK, ckernel::p_zerosrc::CURR_BANK, ckernel::p_zerosrc::CLR_AB);
    TTI_ZEROSRC(0u, 0u, 0u, 0u, ckernel::p_zerosrc::WRITE_BANK, ckernel::p_zerosrc::ALL_BANKS, ckernel::p_zerosrc::CLR_AB);
    TTI_ZEROSRC(0u, 0u, 0u, 1u, ckernel::p_zerosrc::WRITE_BANK, ckernel::p_zerosrc::CURR_BANK, ckernel::p_zerosrc::CLR_A);
    TTI_ZEROSRC(0u, 0u, 1u, 1u, ckernel::p_zerosrc::READ_BANK, ckernel::p_zerosrc::CURR_BANK, ckernel::p_zerosrc::CLR_B);
    TTI_ZEROSRC(0u, 1u, 0u, 1u, ckernel::p_zerosrc::WRITE_BANK, ckernel::p_zerosrc::CURR_BANK, ckernel::p_zerosrc::CLR_AB);
    TTI_ZEROSRC(1u, 0u, 1u, 1u, ckernel::p_zerosrc::WRITE_BANK, ckernel::p_zerosrc::ALL_BANKS, ckernel::p_zerosrc::CLR_A);
    TTI_ZEROSRC(1u, 1u, 0u, 1u, ckernel::p_zerosrc::WRITE_BANK, ckernel::p_zerosrc::ALL_BANKS, ckernel::p_zerosrc::CLR_B);
}

// -----------------------------------------------------------------------------
// ZEROACC: compile-time constants must lower to immediate TTI_ZEROACC
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void zero_dest_constants()
{
    tr::Dest.zero_row<tr::DestMode::Bit16, hal::rwc::addr_mod<0>, 12u>();
    tr::Dest.zero_row<tr::DestMode::Bit32, hal::rwc::addr_mod<3>, 511u, tr::ZeroFlagAction::ClearZero>();
    tr::Dest.zero_face<tr::DestMode::Bit16, hal::rwc::addr_mod<2>, 63u>();
    tr::Dest.zero_face<tr::DestMode::Bit32, hal::rwc::addr_mod<7>, 31u, tr::ZeroFlagAction::ClearZero>();
    tr::Dest.zero_half(tr::DestHalf::Lower);
    tr::Dest.zero_half(tr::DestHalf::Upper);
    tr::Dest.zero_all();
    tr::Dest.zero_all<tr::ZeroFlagAction::ClearZero>();
}

extern "C" __attribute__((noinline, used)) void reference_zero_dest_constants()
{
    TTI_ZEROACC(ckernel::p_zeroacc::CLR_SPECIFIC, 0u, 0u, 0u, 12u);
    TTI_ZEROACC(ckernel::p_zeroacc::CLR_SPECIFIC, 1u, 1u, 3u, 511u);
    TTI_ZEROACC(ckernel::p_zeroacc::CLR_16, 0u, 0u, 2u, 63u);
    TTI_ZEROACC(ckernel::p_zeroacc::CLR_16, 1u, 1u, 7u, 31u);
    TTI_ZEROACC(ckernel::p_zeroacc::CLR_HALF, 0u, 0u, 0u, 0u);
    TTI_ZEROACC(ckernel::p_zeroacc::CLR_HALF, 0u, 0u, 0u, 1u);
    TTI_ZEROACC(ckernel::p_zeroacc::CLR_ALL, 0u, 0u, 0u, 0u);
    TTI_ZEROACC(ckernel::p_zeroacc::CLR_ALL, 0u, 1u, 0u, 0u);
}

// -----------------------------------------------------------------------------
// ZEROACC: immediate row and face clears alongside a runtime DestHalf
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void zero_dest_runtime(const tr::DestHalf half)
{
    tr::Dest.zero_row<tr::DestMode::Bit16, hal::rwc::addr_mod<1>, 0u>();
    tr::Dest.zero_face<tr::DestMode::Bit32, hal::rwc::addr_mod<4>, 0u>();
    tr::Dest.zero_half(half);
}

extern "C" __attribute__((noinline, used)) void reference_zero_dest_runtime(const std::uint32_t half)
{
    TTI_ZEROACC(ckernel::p_zeroacc::CLR_SPECIFIC, 0u, 0u, 1u, 0u);
    TTI_ZEROACC(ckernel::p_zeroacc::CLR_16, 1u, 0u, 4u, 0u);
    TT_ZEROACC(ckernel::p_zeroacc::CLR_HALF, 0u, 0u, 0u, half);
}

// SyncHalf pack completion in llk_pack_common.h clears the active half,
// releases the Pack client, then advances the bank for the next section.
extern "C" __attribute__((noinline, used)) std::uint32_t alternating_dest_halves(std::uint32_t half, std::uint32_t sections)
{
    for (std::uint32_t i = 0; i < sections; ++i)
    {
        hal::sync::wait::stall<hal::sync::StallTarget::Fpu, hal::sync::StallCondition::Packer0Idle, hal::sync::StallCondition::SfpuIdle>();
        tr::Dest.zero_half(static_cast<tr::DestHalf>(half));
        tr::Dest.pulse_dvalid<tr::DestClient::Pack>();
        half ^= 1u;
    }
    return half;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_alternating_dest_halves(std::uint32_t half, std::uint32_t sections)
{
    for (std::uint32_t i = 0; i < sections; ++i)
    {
        TTI_STALLWAIT(ckernel::p_stall::STALL_MATH, ckernel::p_stall::NOTHING, ckernel::p_stall::WAIT_SFPU, ckernel::p_stall::PACK);
        TT_ZEROACC(ckernel::p_zeroacc::CLR_HALF, 0u, 0u, 0u, half);
        TTI_CLEARDVALID(0u, 0u, 0u, 0u, ckernel::p_cleardvalid::PACK, 0u);
        half ^= 1u;
    }
    return half;
}

// -----------------------------------------------------------------------------
// MOP Template 1 composition with .operation() encoders
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void program_mop_with_clear()
{
    hal::mop::program(hal::mop::outer<1u>(
        (tr::SrcA | tr::SrcB).operation().zero<tr::SrcBank::All>(),
        hal::mop::inner<4u>(tr::Dest.operation().zero_face<tr::DestMode::Bit16, hal::rwc::addr_mod<1>, 0u>()),
        tr::Dest.operation().zero_all()));
}

extern "C" __attribute__((noinline, used)) void reference_program_mop_with_clear()
{
    constexpr std::uint32_t zerosrc_op = TT_OP_ZEROSRC(0u, 0u, 0u, 0u, 0u, ckernel::p_zerosrc::ALL_BANKS, ckernel::p_zerosrc::CLR_AB);
    constexpr std::uint32_t face_op    = TT_OP_ZEROACC(ckernel::p_zeroacc::CLR_16, 0u, 0u, 1u, 0u);
    constexpr std::uint32_t all_op     = TT_OP_ZEROACC(ckernel::p_zeroacc::CLR_ALL, 0u, 0u, 0u, 0u);

    hal::sync::wait::mop_expander_idle();
    auto* const regs              = reinterpret_cast<volatile mop_config_regs_t*>(MOP_CFG_BASE);
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 1u;
    regs->BANK0_LOOP1_LEN         = 4u;
    regs->BANK0_LOOP_START_INSTR0 = zerosrc_op;
    regs->BANK0_LOOP_END_INSTR0   = all_op;
    regs->BANK0_LOOP_END_INSTR1   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = face_op;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = face_op;
    regs->BANK0_LOOP1_LAST_INSTR  = face_op;
}

//--- asserts.cpp
#include "common.h"

namespace tr = hal::tensix_registers;

// ASSERT-LABEL: <assert_valid_constants>:
// ASSERT-NOT: ebreak
// ASSERT: ret
extern "C" __attribute__((noinline, used)) void assert_valid_constants()
{
    tr::SrcA.zero<tr::SrcBank::Read>();
    (tr::SrcA | tr::SrcB).zero<tr::SrcBank::All>();
    tr::Dest.zero_row<tr::DestMode::Bit16, hal::rwc::addr_mod<0>, 1023u>();
    tr::Dest.zero_row<tr::DestMode::Bit32, hal::rwc::addr_mod<0>, 511u>();
    tr::Dest.zero_face<tr::DestMode::Bit16, hal::rwc::addr_mod<0>, 63u>();
    tr::Dest.zero_face<tr::DestMode::Bit32, hal::rwc::addr_mod<0>, 31u>();
    tr::Dest.zero_half(tr::DestHalf::Upper);
    tr::Dest.zero_all();
}

// ASSERT-LABEL: <checked_zero_dest_half_enum>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_zero_dest_half_enum(const tr::DestHalf half)
{
    tr::Dest.zero_half(half);
}
