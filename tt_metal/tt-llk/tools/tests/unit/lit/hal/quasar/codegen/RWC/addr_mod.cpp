// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_objdump} -h %t/codegen.o | FileCheck %s --check-prefix=NO_RODATA
// RUN: FileCheck %s --check-prefix=RV < %t/codegen.dump
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
//
// NO_RODATA-NOT: .rodata
// clang-format on

// Compare each hal::rwc AddrModSlot function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

//--- common.h
#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "hal/rwc.h"
#include "tensix.h"

namespace cfg = hal::cfg;
namespace rwc = hal::rwc;

//--- codegen.cpp
#include "common.h"

// Math thread (TRISC 1) owns sections 8..15 (8 * 1 + slot).
extern "C" __attribute__((noinline, used)) void write_mmio_constant()
{
    rwc::addr_mod<0>.write({
        .src_a    = rwc::Step(8u),
        .src_b    = rwc::AdvanceCr(72u), // bit 6 set -> AddrModAb2.SrcBIncr = 1
        .dest     = rwc::Save(16u),
        .fidelity = rwc::Step(2u),
    });
    rwc::addr_mod<7>.reset();
}

extern "C" __attribute__((noinline, used)) void reference_write_mmio_constant()
{
    auto* const regs                        = reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(TENSIX_CFG_BASE);
    regs[ADDR_MOD_AB_SEC8_SrcAIncr_ADDR32]  = 8u | ((72u & 0x3fu) << 8u) | (1u << 14u);
    regs[ADDR_MOD_AB2_SEC8_SrcAIncr_ADDR32] = 1u << 1u;
    regs[ADDR_MOD_DST_SEC8_DestIncr_ADDR32] = 16u | (1u << 12u) | (2u << 13u);

    regs[ADDR_MOD_AB_SEC15_SrcAIncr_ADDR32]  = 0u;
    regs[ADDR_MOD_AB2_SEC15_SrcAIncr_ADDR32] = 0u;
    regs[ADDR_MOD_DST_SEC15_DestIncr_ADDR32] = 0u;
}

extern "C" __attribute__((noinline, used)) void write_mmio_runtime_and_step_back(const std::uint32_t src_b_step, const std::uint32_t back)
{
    rwc::addr_mod<2>.write({
        .src_a    = rwc::Clear {},
        .src_b    = rwc::Step(src_b_step),
        .dest     = rwc::StepBack(back),
        .fidelity = rwc::Clear {},
    });
}

extern "C" __attribute__((noinline, used)) void reference_write_mmio_runtime_and_step_back(const std::uint32_t src_b_step, const std::uint32_t back)
{
    auto* const regs                         = reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(TENSIX_CFG_BASE);
    regs[ADDR_MOD_AB_SEC10_SrcAIncr_ADDR32]  = (1u << 7u) | ((src_b_step & 0x3fu) << 8u);
    regs[ADDR_MOD_AB2_SEC10_SrcAIncr_ADDR32] = ((src_b_step >> 6u) & 1u) << 1u;
    regs[ADDR_MOD_DST_SEC10_DestIncr_ADDR32] = ((0u - back) & 0x3ffu) | (1u << 15u);
}

// RV-LABEL: <write_rv_wrcfg_constant>:
// RV: ttrv_wrcfg {{.*}},3,0
// RV: ttrv_wrcfg {{.*}},1,0
// RV: ttrv_wrcfg {{.*}},3,0
extern "C" __attribute__((noinline, used)) void write_rv_wrcfg_constant()
{
    rwc::addr_mod<1>.write<cfg::Access::RvWrcfg>({
        .src_a    = rwc::Step(65u),
        .src_b    = rwc::Clear {},
        .dest     = rwc::AdvanceCr(64u),
        .fidelity = rwc::Clear {},
    });
}

extern "C" __attribute__((noinline, used)) void reference_write_rv_wrcfg_constant()
{
    constexpr auto ab_entry  = cfg::AddrModAb[hal::Thread::Math][1u];
    constexpr auto ab2_entry = cfg::AddrModAb2[hal::Thread::Math][1u];
    constexpr auto dst_entry = cfg::AddrModDst[hal::Thread::Math][1u];
    cfg::rv_write32<ab_entry, 0x3u>(1u | (1u << 15u));
    cfg::rv_write32<ab2_entry, 0x1u>(1u);
    cfg::rv_write32<dst_entry, 0x3u>(64u | (1u << 10u) | (1u << 15u));
}

extern "C" __attribute__((noinline, used)) void write_tensix_cfg_unit()
{
    rwc::addr_mod<4>.write<cfg::Access::TensixCfgUnit>({
        .src_a    = rwc::Clear {},
        .src_b    = rwc::Clear {},
        .dest     = rwc::Rewind {},
        .fidelity = rwc::Step(1u),
    });
}

extern "C" __attribute__((noinline, used)) void reference_write_tensix_cfg_unit()
{
    constexpr auto ab_entry  = cfg::AddrModAb[hal::Thread::Math][4u];
    constexpr auto ab2_entry = cfg::AddrModAb2[hal::Thread::Math][4u];
    constexpr auto dst_entry = cfg::AddrModDst[hal::Thread::Math][4u];
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<ab_entry.SrcAIncr>(0u),
        cfg::set<ab_entry.SrcACR>(0u),
        cfg::set<ab_entry.SrcAClear>(1u),
        cfg::set<ab_entry.SrcBIncr>(0u),
        cfg::set<ab_entry.SrcBCR>(0u),
        cfg::set<ab_entry.SrcBClear>(1u),
        cfg::set<ab2_entry.SrcAIncr>(0u),
        cfg::set<ab2_entry.SrcBIncr>(0u),
        cfg::set<dst_entry.DestIncr>(0u),
        cfg::set<dst_entry.DestCR>(1u),
        cfg::set<dst_entry.DestClear>(0u),
        cfg::set<dst_entry.DestCToCR>(0u),
        cfg::set<dst_entry.FidelityIncr>(1u),
        cfg::set<dst_entry.FidelityClear>(0u));
}

//--- asserts.cpp
#include "common.h"

namespace rwc = hal::rwc;

// ASSERT-LABEL: <assert_valid_constants>:
// ASSERT-NOT: ebreak
// ASSERT: ret
extern "C" __attribute__((noinline, used)) void assert_valid_constants()
{
    rwc::addr_mod<0>.write({
        .src_a    = rwc::Step(rwc::ADDR_MOD_SRC_INCR_MAX),
        .src_b    = rwc::AdvanceCr(rwc::ADDR_MOD_SRC_INCR_MAX),
        .dest     = rwc::Save(rwc::ADDR_MOD_DEST_INCR_MAX),
        .fidelity = rwc::Step(rwc::ADDR_MOD_FIDELITY_INCR_MAX),
    });
    rwc::addr_mod<1>.write({.dest = rwc::StepBack(rwc::ADDR_MOD_DEST_INCR_MAX)});
}

// ASSERT-LABEL: <checked_runtime_srca>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_runtime_srca(const std::uint32_t incr)
{
    rwc::addr_mod<0>.write({.src_a = rwc::Step(incr)});
}

// ASSERT-LABEL: <checked_runtime_dest>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_runtime_dest(const std::uint32_t incr)
{
    rwc::addr_mod<0>.write({.dest = rwc::StepBack(incr)});
}
