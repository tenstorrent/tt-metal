// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_objdump} -h %t/codegen.o | FileCheck %s --check-prefix=NO_RODATA
//
// NO_RODATA-NOT: .rodata
// clang-format on

// Compare each hal::tensix_registers dvalid function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

//--- common.h
#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "hal/mop.h"
#include "hal/tensix_registers.h"

//--- codegen.cpp
#include "common.h"

namespace tr = hal::tensix_registers;

// -----------------------------------------------------------------------------
// SETDVALID: all 5 composable source/metadata/SrcS handles
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void set_dvalid_ops()
{
    tr::SrcA.set_dvalid();
    tr::SrcB.set_dvalid();
    (tr::SrcA | tr::SrcB).set_dvalid();
    tr::SrcS::Unpacker.set_dvalid();
    (tr::SrcB | tr::SrcBMetadata).set_dvalid();
    tr::SrcS::Packer.set_dvalid();
    (tr::SrcA | tr::SrcB | tr::SrcS::Unpacker | tr::SrcBMetadata | tr::SrcS::Packer).set_dvalid();
}

extern "C" __attribute__((noinline, used)) void reference_set_dvalid_ops()
{
    TTI_SETDVALID(0x01u);
    TTI_SETDVALID(0x02u);
    TTI_SETDVALID(0x03u);
    TTI_SETDVALID(0x04u);
    TTI_SETDVALID(0x0au);
    TTI_SETDVALID(0x10u);
    TTI_SETDVALID(0x1fu);
}

// -----------------------------------------------------------------------------
// CLEARDVALID: composable SrcA/SrcB/SrcS clears, reset, and Dest handshakes
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void clear_dvalid_ops()
{
    tr::SrcA.clear_dvalid();
    tr::SrcB.clear_dvalid();
    (tr::SrcA | tr::SrcB).clear_dvalid<tr::BankSwitch::Keep>();
    tr::SrcS::Unpacker.clear_dvalid();
    tr::SrcS::Packer.clear_dvalid();
    (tr::SrcA | tr::SrcS::Unpacker | tr::SrcS::Packer).clear_dvalid();
    tr::reset_src_dvalid();
    tr::Dest.pulse_dvalid<tr::DestClient::Math>();
    tr::Dest.pulse_dvalid<tr::DestClient::Pack, tr::DestBankAction::ResetToBank0>();
    tr::Dest.pulse_dvalid<tr::DestClient::UnpackToDest | tr::DestClient::Sfpu>();
    tr::Dest.reset_dvalid<>();
    tr::Dest.reset_dvalid<0x5u, tr::DestClient::Math>();
    tr::SrcB.clear_dvalid_and_pulse_dest<tr::DestClient::Math>();
    (tr::SrcA | tr::SrcB).clear_dvalid_and_pulse_dest<tr::DestClient::Math, tr::DestBankAction::ResetToBank0, tr::BankSwitch::Keep>();
    tr::SrcS::Unpacker.clear_dvalid_and_pulse_dest<tr::DestClient::Sfpu>();
    tr::reset_all_dvalid<>();
    tr::reset_all_dvalid<0x3u, tr::DestClient::Math | tr::DestClient::Pack>();
}

extern "C" __attribute__((noinline, used)) void reference_clear_dvalid_ops()
{
    TTI_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCA_VLD, 0u, 0u, 0u, 0u, 0u);
    TTI_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCB_VLD, 0u, 0u, 0u, 0u, 0u);
    TTI_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCAB_VLD, 0u, 0u, 0u, 0u, 0x2u);
    TTI_CLEARDVALID(0u, 0x1u, 0u, 0u, 0u, 0u);
    TTI_CLEARDVALID(0u, 0x2u, 0u, 0u, 0u, 0u);
    TTI_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCA_VLD, 0x3u, 0u, 0u, 0u, 0u);
    TTI_CLEARDVALID(0u, 0u, 0u, 0u, 0u, 0x1u);
    TTI_CLEARDVALID(0u, 0u, 0u, 0u, ckernel::p_cleardvalid::FPU, 0u);
    TTI_CLEARDVALID(0u, 0u, 0u, ckernel::p_cleardvalid::PACK, ckernel::p_cleardvalid::PACK, 0u);
    TTI_CLEARDVALID(0u, 0u, 0u, 0u, ckernel::p_cleardvalid::UNPACK_TO_DEST | ckernel::p_cleardvalid::SFPU, 0u);
    TTI_CLEARDVALID(0u, 0u, 0xfu, 0xfu, 0u, 0u);
    TTI_CLEARDVALID(0u, 0u, 0x5u, ckernel::p_cleardvalid::FPU, 0u, 0u);
    TTI_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCB_VLD, 0u, 0u, 0u, ckernel::p_cleardvalid::FPU, 0u);
    TTI_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCAB_VLD, 0u, 0u, ckernel::p_cleardvalid::FPU, ckernel::p_cleardvalid::FPU, 0x2u);
    TTI_CLEARDVALID(0u, 0x1u, 0u, 0u, ckernel::p_cleardvalid::SFPU, 0u);
    TTI_CLEARDVALID(0u, 0u, 0xfu, 0xfu, 0u, 0x1u);
    TTI_CLEARDVALID(0u, 0u, 0x3u, ckernel::p_cleardvalid::FPU | ckernel::p_cleardvalid::PACK, 0u, 0x1u);
}

// -----------------------------------------------------------------------------
// MOP Template 1 composition with .operation() encoders (including fused end_op)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void program_mop_with_dvalid()
{
    hal::mop::program(hal::mop::loop(
        1u,
        (tr::SrcA | tr::SrcB).operation().set_dvalid(),
        hal::mop::loop(4u, tr::SrcB.operation().clear_dvalid()),
        tr::SrcB.operation().clear_dvalid_and_pulse_dest<tr::DestClient::Math>()));
}

extern "C" __attribute__((noinline, used)) void reference_program_mop_with_dvalid()
{
    constexpr std::uint32_t set_op   = TT_OP_SETDVALID(0x3u);
    constexpr std::uint32_t clr_op   = TT_OP_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCB_VLD, 0u, 0u, 0u, 0u, 0u);
    constexpr std::uint32_t fused_op = TT_OP_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCB_VLD, 0u, 0u, 0u, ckernel::p_cleardvalid::FPU, 0u);

    hal::sync::wait::mop_expander_idle();
    auto* const regs              = reinterpret_cast<volatile mop_config_regs_t*>(MOP_CFG_BASE);
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 1u;
    regs->BANK0_LOOP1_LEN         = 4u;
    regs->BANK0_LOOP_START_INSTR0 = set_op;
    regs->BANK0_LOOP_END_INSTR0   = fused_op;
    regs->BANK0_LOOP_END_INSTR1   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = clr_op;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = clr_op;
    regs->BANK0_LOOP1_LAST_INSTR  = clr_op;
}
