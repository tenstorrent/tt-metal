// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: FileCheck %s < %t/codegen.dump
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/assert.o
// RUN: %{quasar_objdump} -d %t/assert.o | FileCheck %s --check-prefix=ASSERT

//--- common.h
#pragma once

#include <cstdint>
#include <type_traits>

#include "cfg_defines.h"
#include "hal/cfg.h"

namespace cfg = hal::cfg;

//--- codegen.cpp
#include "common.h"

// CHECK-LABEL: <rv_wrcfg_field_and_masked32>:
// CHECK: ttrv_wrcfg {{.*}},3,0
// CHECK: ttrv_wrcfg {{.*}},3,0
extern "C" __attribute__((noinline, used)) void rv_wrcfg_field_and_masked32(const std::uint32_t offset, const std::uint32_t word)
{
    cfg::write<cfg::Access::RvWrcfg, cfg::DestTargetRegCfgMath[0].Offset>(offset);
    cfg::rv_write32<cfg::BufferDescriptorTable[0], 0x3u /*ByteMask*/>(word);
}

extern "C" __attribute__((noinline, used)) void reference_rv_wrcfg_field_and_masked32(const std::uint32_t offset, const std::uint32_t word)
{
    const std::uint32_t addr0 = DEST_TARGET_REG_CFG_MATH_SEC0_Offset_ADDR32;
    asm volatile("ttrv_wrcfg %0, %1, %2, 3, 0" : : "r"(offset), "r"(offset), "r"(addr0));
    const std::uint32_t addr1 = BUFFER_DESCRIPTOR_TABLE_REG0_L1_BASE_ADDR_ADDR32;
    asm volatile("ttrv_wrcfg %0, %1, %2, 3, 0" : : "r"(word), "r"(word), "r"(addr1));
}

// CHECK-LABEL: <rv_wrcfg_masked64>:
// CHECK: ttrv_wrcfg {{.*}},63,1
// CHECK: ttrv_wrcfg {{.*}},15,1
extern "C" __attribute__((noinline, used)) void rv_wrcfg_masked64(const std::uint32_t lo, const std::uint32_t hi, const std::uint32_t w2)
{
    cfg::rv_write64<cfg::BufferDescriptorTable[2], 0x3fu /*ByteMask*/>(lo, hi);
    cfg::rv_write64<cfg::BufferDescriptorTable[2], 0x0fu /*ByteMask*/, 2u /*WordOffset*/>(w2, 0u);
}

extern "C" __attribute__((noinline, used)) void reference_rv_wrcfg_masked64(const std::uint32_t lo, const std::uint32_t hi, const std::uint32_t w2)
{
    const std::uint32_t addr0 = BUFFER_DESCRIPTOR_TABLE_REG2_L1_BASE_ADDR_ADDR32;
    asm volatile("ttrv_wrcfg %0, %1, %2, 63, 1" : : "r"(lo), "r"(hi), "r"(addr0));
    const std::uint32_t addr1 = BUFFER_DESCRIPTOR_TABLE_REG2_L1_BASE_ADDR_ADDR32 + 2u;
    asm volatile("ttrv_wrcfg %0, %1, %2, 15, 1" : : "r"(w2), "r"(0u), "r"(addr1));
}

// CHECK-LABEL: <rv_wrcfg_mixed_descriptor>:
// CHECK: ttrv_wrcfg {{.*}},255,1
extern "C" __attribute__((noinline, used)) void rv_wrcfg_mixed_descriptor(const std::uint32_t base, const std::uint32_t limit)
{
    constexpr auto bd = cfg::BufferDescriptorTable[0];
    static_assert(std::is_empty_v<decltype(cfg::set<bd.TileFormat, 1u>())>);
    cfg::write<cfg::Access::RvWrcfg>(
        cfg::set<bd.L1BaseAddr>(base), cfg::set<bd.TileFormat, 1u>(), cfg::set<bd.L1LimitAddr>(limit), cfg::set<bd.TileXDim, 32u>());
}

extern "C" __attribute__((noinline, used)) void reference_rv_wrcfg_mixed_descriptor(const std::uint32_t base, const std::uint32_t limit)
{
    const std::uint32_t lo   = (base & BUFFER_DESCRIPTOR_TABLE_REG0_L1_BASE_ADDR_MASK) | (1u << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_FORMAT_SHAMT);
    const std::uint32_t hi   = (limit & BUFFER_DESCRIPTOR_TABLE_REG0_L1_LIMIT_ADDR_MASK) | (32u << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_X_DIM_SHAMT);
    const std::uint32_t addr = BUFFER_DESCRIPTOR_TABLE_REG0_L1_BASE_ADDR_ADDR32;
    asm volatile("ttrv_wrcfg %0, %1, %2, 255, 1" : : "r"(lo), "r"(hi), "r"(addr));
}

// CHECK-LABEL: <rv_wrcfg_grouped_32b_and_coalesced_64b>:
// CHECK: ttrv_wrcfg {{.*}},3,0
// CHECK: ttrv_wrcfg {{.*}},255,1
extern "C" __attribute__((noinline, used)) void rv_wrcfg_grouped_32b_and_coalesced_64b(
    const std::uint32_t m0, const std::uint32_t m1, const std::uint32_t s0, const std::uint32_t s1)
{
    // Unpacker0.Reg1 word 16: two adjacent bytes combine into one 32-bit RV_WRCFG (mask 0x3).
    // Scratch[0] (word 100) + Scratch[1] (word 101): even/odd pair coalesces into one 64-bit RV_WRCFG (mask 0xff).
    cfg::write<cfg::Access::RvWrcfg>(
        cfg::set<cfg::Unpacker0.Reg1.UnpackStrideRowMask[0]>(m0),
        cfg::set<cfg::Scratch[hal::Thread::Unpack]>(s0),
        cfg::set<cfg::Unpacker0.Reg1.UnpackStrideRowMask[1]>(m1),
        cfg::set<cfg::Scratch[hal::Thread::Math]>(s1));
}

extern "C" __attribute__((noinline, used)) void reference_rv_wrcfg_grouped_32b_and_coalesced_64b(
    const std::uint32_t m0, const std::uint32_t m1, const std::uint32_t s0, const std::uint32_t s1)
{
    const std::uint32_t packed = (m0 & 0xffu) | (m1 << 8u);
    const std::uint32_t addr0  = THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK0_ADDR32;
    const std::uint32_t addr1  = SCRATCH_SEC0_val_ADDR32;
    asm volatile("ttrv_wrcfg %0, %1, %2, 3, 0" : : "r"(packed), "r"(packed), "r"(addr0));
    asm volatile("ttrv_wrcfg %0, %1, %2, 255, 1" : : "r"(s0), "r"(s1), "r"(addr1));
}

// CHECK-LABEL: <rv_wrcfg_defined_bits_with_reserved>:
// CHECK: ttrv_wrcfg {{.*}},3,0
extern "C" __attribute__((noinline, used)) void rv_wrcfg_defined_bits_with_reserved(
    const std::uint32_t dst_fmt, const std::uint32_t fp32, const std::uint32_t sfpu_fp32, const std::uint32_t int8_en)
{
    // ALU word 2 has defined bits 0..10 (bits 11..31 unused): byte 0 (Dstacc) + byte 1 (all 3 AluAccCtrl bits)
    // cover every defined bit in bytes 0..1, so Access::RvWrcfg emits one 32-bit write with byte_mask 0x3.
    cfg::write<cfg::Access::RvWrcfg>(
        cfg::set<cfg::AluFormatSpecReg2::Dstacc>(dst_fmt),
        cfg::set<cfg::AluAccCtrl::Fp32_enabled>(fp32),
        cfg::set<cfg::AluAccCtrl::SFPU_Fp32_enabled>(sfpu_fp32),
        cfg::set<cfg::AluAccCtrl::INT8_math_enabled>(int8_en));
}

extern "C" __attribute__((noinline, used)) void reference_rv_wrcfg_defined_bits_with_reserved(
    const std::uint32_t dst_fmt, const std::uint32_t fp32, const std::uint32_t sfpu_fp32, const std::uint32_t int8_en)
{
    const std::uint32_t packed = (dst_fmt & 0xffu) | ((fp32 << 8u) & 0x100u) | ((sfpu_fp32 << 9u) & 0x200u) | (int8_en << 10u);
    const std::uint32_t addr   = ALU_FORMAT_SPEC_REG2_Dstacc_ADDR32;
    asm volatile("ttrv_wrcfg %0, %1, %2, 3, 0" : : "r"(packed), "r"(packed), "r"(addr));
}

//--- asserts.cpp
#include "common.h"

extern "C" void reject_rv_mixed_base_width(const std::uint32_t base)
{
    constexpr auto bd = cfg::BufferDescriptorTable[0];
    cfg::write<cfg::Access::RvWrcfg>(cfg::set<bd.L1BaseAddr>(base), cfg::set<bd.TileFormat, 1u>());
}

// ASSERT-LABEL: <reject_rv_mixed_base_width>:
// ASSERT: ebreak
