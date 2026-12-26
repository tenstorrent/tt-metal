// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread}
// RUN: %split-file %s %t
// RUN: %{diagnose} %t/parity.cpp
// RUN: %{quasar_tensix_diagnose} -DCOMPILE_FOR_TRISC=3 %t/parity.cpp
// RUN: not %{diagnose} %t/bad-class.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CLASS
// RUN: not %{diagnose} %t/bad-resource.cpp 2>&1 | FileCheck %s --check-prefix=BAD_RESOURCE
// RUN: not %{diagnose} %t/bad-linger.cpp 2>&1 | FileCheck %s --check-prefix=BAD_LINGER
// RUN: not %{diagnose} %t/bad-track.cpp 2>&1 | FileCheck %s --check-prefix=BAD_TRACK
// RUN: not %{diagnose} %t/bad-busy-none.cpp 2>&1 | FileCheck %s --check-prefix=BAD_BUSY
// RUN: not %{diagnose} %t/bad-busy-high.cpp 2>&1 | FileCheck %s --check-prefix=BAD_BUSY

// BAD_CLASS: error: static assertion failed: RESOURCEDECL instruction class must be in [0, 14]
// BAD_RESOURCE: error: static assertion failed: RESOURCEDECL resource mask must fit in 4 bits
// BAD_LINGER: error: static assertion failed: RESOURCEDECL linger cycles must be in [0, 4]
// BAD_TRACK: error: static assertion failed: TTSync Track must be All, Cfg, or None
// BAD_BUSY: error: static assertion failed: BusyUnit mask must be non-zero and fit in bits [21:0]
// clang-format on

//--- common.h
#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_instr_params.h"
#include "hal/sync.h"
#include "t6_debug_map.h"

namespace hs = hal::sync;

//--- parity.cpp
#include "common.h"

// InstructionClass parity against ckernel::p_ttsync::*_CLASS.
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::Default) == ckernel::p_ttsync::DEFAULT_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::Atomics) == ckernel::p_ttsync::ATOMICS_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::Cfg) == ckernel::p_ttsync::CFG_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::Gpr) == ckernel::p_ttsync::GPR_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::LdStInd) == ckernel::p_ttsync::LDSTIND_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::LoadReg) == ckernel::p_ttsync::LOADREG_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::Mop) == ckernel::p_ttsync::MOP_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::Pack) == ckernel::p_ttsync::PACK_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::RdCfg) == ckernel::p_ttsync::RDCFG_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::Replay) == ckernel::p_ttsync::REPLAY_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::RvWrCfg) == ckernel::p_ttsync::RV_WRCFG_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::Shadow) == ckernel::p_ttsync::SHADOW_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::StoreReg) == ckernel::p_ttsync::STOREREG_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::Unpack) == ckernel::p_ttsync::UNPACK_CLASS);
static_assert(hal::to_underlying(hs::ttsync::InstructionClass::WrCfg) == ckernel::p_ttsync::WRCFG_CLASS);

// Resource parity against ckernel::p_ttsync resource bits.
static_assert(hal::to_underlying(hs::ttsync::Resource::CfgRead) == ckernel::p_ttsync::CFG_RD);
static_assert(hal::to_underlying(hs::ttsync::Resource::CfgWrite) == ckernel::p_ttsync::CFG_WR);
static_assert(hal::to_underlying(hs::ttsync::Resource::GprRead) == ckernel::p_ttsync::GPR_RD);
static_assert(hal::to_underlying(hs::ttsync::Resource::GprWrite) == ckernel::p_ttsync::GPR_WR);

// Track hardware register encodings and hal::CurrentThread parity against ckernel::TRISC_ID.
static_assert(hal::to_underlying(hal::CurrentThread) == ckernel::TRISC_ID);
static_assert(hal::CurrentThread == static_cast<hal::Thread>(ckernel::TRISC_ID));
static_assert(hal::to_underlying(hs::ttsync::Track::All) == 0x00u);
static_assert(hal::to_underlying(hs::ttsync::Track::Cfg) == T6_DEBUG_REGS__TENSIX_TRISC_SYNC__DISABLETRACKGPR_bm);
static_assert(
    hal::to_underlying(hs::ttsync::Track::None) ==
    (T6_DEBUG_REGS__TENSIX_TRISC_SYNC__DISABLETRACKGLOBALCFG_bm | T6_DEBUG_REGS__TENSIX_TRISC_SYNC__DISABLETRACKGPR_bm));

// BusyUnit layout parity (11 local + 11 global bits matching ckernel::bstatus_u).
static_assert(sizeof(ckernel::bstatus_u) == sizeof(std::uint32_t));
static_assert(hal::to_underlying(hs::BusyUnit::AllLocal) == ((1u << 11) - 1u));
static_assert(hal::to_underlying(hs::BusyUnit::AllGlobal) == (((1u << 11) - 1u) << 11));
static_assert((hal::to_underlying(hs::BusyUnit::AllLocal) | hal::to_underlying(hs::BusyUnit::AllGlobal)) == hal::to_underlying(hs::BusyUnit::All));

//--- bad-class.cpp
#include "common.h"

void test()
{
    hs::ttsync::declare<static_cast<hs::ttsync::InstructionClass>(15), hs::ttsync::Resource::None>();
}

//--- bad-resource.cpp
#include "common.h"

void test()
{
    hs::ttsync::declare<hs::ttsync::InstructionClass::Default, static_cast<hs::ttsync::Resource>(0x10u)>();
}

//--- bad-linger.cpp
#include "common.h"

void test()
{
    hs::ttsync::declare<hs::ttsync::InstructionClass::Default, hs::ttsync::Resource::None, 5u>();
}

//--- bad-track.cpp
#include "common.h"

void test()
{
    // Deliberate GPR-only (DisableTrackGlobalCfg = 0x1) must be rejected.
    hs::ttsync::set_tracking<static_cast<hs::ttsync::Track>(T6_DEBUG_REGS__TENSIX_TRISC_SYNC__DISABLETRACKGLOBALCFG_bm)>();
}

//--- bad-busy-none.cpp
#include "common.h"

void test()
{
    hs::wait::unit_idle<hs::BusyUnit::None>();
}

//--- bad-busy-high.cpp
#include "common.h"

void test()
{
    hs::wait::unit_idle<static_cast<hs::BusyUnit>(1u << 22)>();
}
