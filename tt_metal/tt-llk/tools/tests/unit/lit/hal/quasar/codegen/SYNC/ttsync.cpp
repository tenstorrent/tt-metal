// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump

//--- common.h
#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_instr_params.h"
#include "hal/sync.h"
#include "t6_debug_map.h"

namespace hs = hal::sync;

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void set_tracking_modes()
{
    hs::ttsync::set_tracking<hs::ttsync::Track::All>();
    hs::ttsync::set_tracking<hs::ttsync::Track::Cfg>();
    hs::ttsync::set_tracking<hs::ttsync::Track::None>();
}

extern "C" __attribute__((noinline, used)) void reference_set_tracking_modes()
{
    auto write_blocking = [](std::uint32_t value)
    {
        asm volatile("sw %[v], (%[p])\n\tlw %[v], (%[p])\n\tand x0, x0, %[v]" : [v] "+r"(value) : [p] "r"(&RISCV_DEBUG_REGS->TENSIX_TRISC_SYNC[1]) : "memory");
    };
    write_blocking(0x00u);
    write_blocking(T6_DEBUG_REGS__TENSIX_TRISC_SYNC__DISABLETRACKGPR_bm);
    write_blocking(T6_DEBUG_REGS__TENSIX_TRISC_SYNC__DISABLETRACKGLOBALCFG_bm | T6_DEBUG_REGS__TENSIX_TRISC_SYNC__DISABLETRACKGPR_bm);
}

extern "C" __attribute__((noinline, used)) void declare_default_none()
{
    hs::ttsync::declare<hs::ttsync::InstructionClass::Default, hs::ttsync::Resource::None>();
}

extern "C" __attribute__((noinline, used)) void reference_declare_default_none()
{
    TTI_RESOURCEDECL(0x1u, 0u, ckernel::p_ttsync::DEFAULT_CLASS);
}

extern "C" __attribute__((noinline, used)) void declare_mop_custom_linger()
{
    hs::ttsync::declare<hs::ttsync::InstructionClass::Mop, hs::ttsync::Resource::CfgRead | hs::ttsync::Resource::GprWrite, 2u>();
}

extern "C" __attribute__((noinline, used)) void reference_declare_mop_custom_linger()
{
    TTI_RESOURCEDECL(0x3u, ckernel::p_ttsync::CFG_RD | ckernel::p_ttsync::GPR_WR, ckernel::p_ttsync::MOP_CLASS);
}

extern "C" __attribute__((noinline, used)) void declare_replay_zero_linger()
{
    hs::ttsync::declare<hs::ttsync::InstructionClass::Replay, hs::ttsync::Resource::Cfg, 0u>();
}

extern "C" __attribute__((noinline, used)) void reference_declare_replay_zero_linger()
{
    TTI_RESOURCEDECL(0x0u, ckernel::p_ttsync::CFG_RD | ckernel::p_ttsync::CFG_WR, ckernel::p_ttsync::REPLAY_CLASS);
}

extern "C" __attribute__((noinline, used)) void fences_and_drains()
{
    hs::fence::memory();
    hs::wait::thread_idle();
    hs::wait::mop_expander_idle();
    hs::wait::unit_idle<hs::BusyUnit::Cfg | hs::BusyUnit::Unpack>();
}

extern "C" __attribute__((noinline, used)) void reference_fences_and_drains()
{
    asm volatile("fence" ::: "memory");
    std::uint32_t zero = 0u;
    asm volatile("sw %[v], (%[p])\n\tlw %[v], (%[p])\n\tand x0, x0, %[v]" : [v] "+r"(zero) : [p] "r"(&ckernel::pc_buf_base[1]) : "memory");
    zero = 0u;
    asm volatile("sw %[v], (%[p])\n\tlw %[v], (%[p])\n\tand x0, x0, %[v]" : [v] "+r"(zero) : [p] "r"(&ckernel::pc_buf_base[2]) : "memory");
    constexpr std::uint32_t mask = (1u << 6) | (1u << 4);
    std::uint32_t status         = 0u;
    do
    {
        asm volatile("fence" ::: "memory");
        asm volatile("csrr %[ret], 0xbc1" : [ret] "=r"(status));
    } while ((status & mask) != 0u);
}
