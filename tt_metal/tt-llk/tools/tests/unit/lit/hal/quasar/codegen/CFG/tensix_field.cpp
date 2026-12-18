// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump

// Verify transparent 9-bit RMWCIB0-3 selection:
//   words   0..255 -> TT{,I}_RMWCIB{0..3}
//   words 256..375 -> TT{,I}_RMWCIB{0..3}_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE

//--- common.h
#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "hal/cfg.h"

namespace cfg = hal::cfg;

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void write_constant_low_and_high()
{
    // Word 2 (< 256): byte 1
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::Fp32_enabled, 1u>();
    // Word 261 (>= 256, FidelityBase of the Math thread (TRISC1)): byte 0 via bit-8 alias
    cfg::write<cfg::Access::TensixCfgUnit, cfg::FidelityBase[hal::CurrentThread].Phase, 2u>();
    // Word 272 (>= 256, AddrModAb[T1][0]): grouped across bytes 0 and 1 via bit-8 alias
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::AddrModAb[hal::CurrentThread][0].SrcAIncr, 8u>(), cfg::set<cfg::AddrModAb[hal::CurrentThread][0].SrcBIncr, 16u>());
}

extern "C" __attribute__((noinline, used)) void reference_write_constant_low_and_high()
{
    TTI_RMWCIB1(ALU_ACC_CTRL_Fp32_enabled_ADDR32, 0x01, 0x01);
    TTI_RMWCIB0_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(FIDELITY_BASE_SEC1_Phase_ADDR32 & 0xffu, 0x03, 0x02);
    TTI_RMWCIB0_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(ADDR_MOD_AB_SEC8_SrcAIncr_ADDR32 & 0xffu, 0x3f, 8u);
    TTI_RMWCIB1_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(ADDR_MOD_AB_SEC8_SrcBIncr_ADDR32 & 0xffu, 0x3f, 16u);
}

extern "C" __attribute__((noinline, used)) void write_runtime_and_mixed_low_and_high(const std::uint32_t fmt, const std::uint32_t incr)
{
    // Word 12 (< 256): mixed runtime byte 0 + constant byte 1
    cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<cfg::Unpacker0.Reg0.OutDataFormat>(fmt), cfg::set<cfg::Unpacker0.Reg0.Transpose, 1u>());
    // Word 336 (>= 256, AddrModDst[T1][0]): runtime across bytes 0 and 1 via bit-8 alias
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AddrModDst[hal::CurrentThread][0].DestIncr>(incr);
}

extern "C" __attribute__((noinline, used)) void reference_write_runtime_and_mixed_low_and_high(const std::uint32_t fmt, const std::uint32_t incr)
{
    TT_RMWCIB0(THCON_UNPACKER0_REG0_OUT_DATA_FORMAT_ADDR32, 0xff, fmt & 0xffu);
    TTI_RMWCIB1(THCON_UNPACKER0_REG0_TRANSPOSE_ADDR32, 0x01, 0x01);
    TT_RMWCIB0_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(ADDR_MOD_DST_SEC8_DestIncr_ADDR32 & 0xffu, 0xff, incr & 0xffu);
    TT_RMWCIB1_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(ADDR_MOD_DST_SEC8_DestIncr_ADDR32 & 0xffu, 0x03, (incr >> 8) & 0xffu);
}
