// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/assert.o
// RUN: %{quasar_objdump} -d %t/assert.o | FileCheck %s --check-prefix=ASSERT

//--- common.h
#pragma once

#include <array>
#include <cstdint>

#include "cfg_defines.h"
#include "hal/cfg.h"
#include "internal/risc_attribs.h"
#include "tensix.h"

namespace cfg = hal::cfg;

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) std::uint32_t read_fields_mmio()
{
    const std::uint32_t a = cfg::read<cfg::Access::MMIO, cfg::AluFormatSpecReg::SrcB_val>();
    const std::uint32_t b = cfg::read<cfg::Access::MMIO, cfg::FidelityBase[cfg::CurrentThread].Phase>();
    const std::uint32_t c = cfg::read_word<cfg::Access::MMIO, cfg::BufferDescriptorTable[2], 1 /*WordOffset*/>();
    return a ^ b ^ c;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_read_fields_mmio()
{
    volatile std::uint32_t tt_reg_ptr* const regs = reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(TENSIX_CFG_BASE);
    const std::uint32_t a = (regs[ALU_FORMAT_SPEC_REG_SrcB_val_ADDR32] & ALU_FORMAT_SPEC_REG_SrcB_val_MASK) >> ALU_FORMAT_SPEC_REG_SrcB_val_SHAMT;
    const std::uint32_t b = (regs[FIDELITY_BASE_SEC1_Phase_ADDR32] & FIDELITY_BASE_SEC1_Phase_MASK) >> FIDELITY_BASE_SEC1_Phase_SHAMT;
    const std::uint32_t c = regs[BUFFER_DESCRIPTOR_TABLE_REG2_L1_LIMIT_ADDR_ADDR32];
    return a ^ b ^ c;
}

extern "C" __attribute__((noinline, used)) void write_single_and_grouped_mmio(const std::uint32_t base, const std::uint32_t fmt)
{
    // Full 32-bit word: direct store.
    cfg::write<cfg::Access::MMIO, cfg::Scratch[cfg::CurrentThread]>(base);
    // All defined fields of BufferDescriptorTable[0] word 0 (bits 0..27, bits 28..31 unused): direct store (no RMW).
    cfg::write<cfg::Access::MMIO>(cfg::set<cfg::BufferDescriptorTable[0].L1BaseAddr>(base), cfg::set<cfg::BufferDescriptorTable[0].TileFormat>(fmt));
    // Partial update of unshadowed BufferDescriptorTable[1] word 0: RMW preserves TileFormat.
    cfg::write<cfg::Access::MMIO, cfg::BufferDescriptorTable[1].L1BaseAddr>(base);
}

extern "C" __attribute__((noinline, used)) void reference_write_single_and_grouped_mmio(const std::uint32_t base, const std::uint32_t fmt)
{
    volatile std::uint32_t tt_reg_ptr* const regs = reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(TENSIX_CFG_BASE);
    regs[SCRATCH_SEC1_val_ADDR32]                 = base;
    constexpr std::uint32_t bd0_mask              = BUFFER_DESCRIPTOR_TABLE_REG0_L1_BASE_ADDR_MASK | BUFFER_DESCRIPTOR_TABLE_REG0_TILE_FORMAT_MASK;
    const std::uint32_t bd0_packed = (base & BUFFER_DESCRIPTOR_TABLE_REG0_L1_BASE_ADDR_MASK) | (fmt << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_FORMAT_SHAMT);
    regs[BUFFER_DESCRIPTOR_TABLE_REG0_L1_BASE_ADDR_ADDR32] = bd0_packed & bd0_mask;
    const std::uint32_t old_val                            = regs[BUFFER_DESCRIPTOR_TABLE_REG1_L1_BASE_ADDR_ADDR32];
    regs[BUFFER_DESCRIPTOR_TABLE_REG1_L1_BASE_ADDR_ADDR32] =
        (old_val & ~BUFFER_DESCRIPTOR_TABLE_REG1_L1_BASE_ADDR_MASK) | (base & BUFFER_DESCRIPTOR_TABLE_REG1_L1_BASE_ADDR_MASK);
}

extern "C" __attribute__((noinline, used)) void write_shadowed_full_defined_mmio(
    const std::uint32_t src_z, const std::uint32_t dst_z, const std::uint32_t val_src, const std::uint32_t no_write)
{
    // Shadowed word 18 (Unpacker0.Reg1 word 2) has bits 26..31 unused; writing all 4 defined fields emits a direct store.
    cfg::write<cfg::Access::MMIO>(
        cfg::set<cfg::Unpacker0.Reg1.UnpackTilizeSrcZStride>(src_z),
        cfg::set<cfg::Unpacker0.Reg1.UnpackTilizeDstZStride>(dst_z),
        cfg::set<cfg::Unpacker0.Reg1.UnpackStrideValSource>(val_src),
        cfg::set<cfg::Unpacker0.Reg1.UnpackStrideNoWrite>(no_write));
}

extern "C" __attribute__((noinline, used)) void reference_write_shadowed_full_defined_mmio(
    const std::uint32_t src_z, const std::uint32_t dst_z, const std::uint32_t val_src, const std::uint32_t no_write)
{
    volatile std::uint32_t tt_reg_ptr* const regs = reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(TENSIX_CFG_BASE);
    constexpr std::uint32_t full_mask             = 0x03ffffffu;
    const std::uint32_t packed                    = (src_z & 0xffffu) | ((dst_z << 16u) & 0x00ff0000u) | ((val_src << 24u) & 0x01000000u) | (no_write << 25u);
    regs[THCON_UNPACKER0_REG1_UNPACK_TILIZE_SRC_Z_STRIDE_ADDR32] = packed & full_mask;
}

extern "C" __attribute__((noinline, used)) void write_array_mmio(const std::array<std::uint32_t, 4>& bd_words)
{
    cfg::write<cfg::Access::MMIO, cfg::BufferDescriptorTable[3], 4>(bd_words);
}

extern "C" __attribute__((noinline, used)) void reference_write_array_mmio(const std::array<std::uint32_t, 4>& bd_words)
{
    volatile std::uint32_t tt_reg_ptr* const regs = reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(TENSIX_CFG_BASE);
    for (std::uint32_t i = 0; i < 4; ++i)
    {
        regs[BUFFER_DESCRIPTOR_TABLE_REG3_L1_BASE_ADDR_ADDR32 + i] = bd_words[i];
    }
}

extern "C" __attribute__((noinline, used)) void write_indexed_mmio(const std::uint32_t idx, const std::uint32_t val)
{
    cfg::write_indexed<cfg::Access::MMIO, cfg::AddrModAb[0][0].Raw, cfg::AddrModAb[0][1].Raw, cfg::AddrModAb[0][2].Raw, cfg::AddrModAb[0][3].Raw>(idx, val);
}

extern "C" __attribute__((noinline, used)) void reference_write_indexed_mmio(const std::uint32_t idx, const std::uint32_t val)
{
    volatile std::uint32_t tt_reg_ptr* const regs  = reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(TENSIX_CFG_BASE);
    (regs + idx)[ADDR_MOD_AB_SEC0_SrcAIncr_ADDR32] = val;
}

extern "C" __attribute__((noinline, used)) void write_indexed_shadowed_full_defined(const std::uint32_t idx, const std::uint32_t offset)
{
    // Shadowed words 8..11: Offset (bits 0..11) is the sole defined field, so write_indexed emits a direct store.
    cfg::write_indexed<
        cfg::Access::MMIO,
        cfg::DestTargetRegCfgMath[0].Offset,
        cfg::DestTargetRegCfgMath[1].Offset,
        cfg::DestTargetRegCfgMath[2].Offset,
        cfg::DestTargetRegCfgMath[3].Offset>(idx, offset);
}

extern "C" __attribute__((noinline, used)) void reference_write_indexed_shadowed_full_defined(const std::uint32_t idx, const std::uint32_t offset)
{
    volatile std::uint32_t tt_reg_ptr* const regs             = reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(TENSIX_CFG_BASE);
    (regs + idx)[DEST_TARGET_REG_CFG_MATH_SEC0_Offset_ADDR32] = offset & DEST_TARGET_REG_CFG_MATH_SEC0_Offset_MASK;
}

//--- asserts.cpp
#include "common.h"

extern "C" void reject_mmio_width(const std::uint32_t val)
{
    cfg::write<cfg::Access::MMIO, cfg::FidelityBase[cfg::CurrentThread].Phase>(val);
}

// ASSERT-LABEL: <reject_mmio_width>:
// ASSERT: ebreak

extern "C" void reject_write_indexed_oob(const std::uint32_t idx, const std::uint32_t val)
{
    cfg::write_indexed<cfg::Access::MMIO, cfg::AddrModAb[0][0].Raw, cfg::AddrModAb[0][1].Raw>(idx, val);
}

// ASSERT-LABEL: <reject_write_indexed_oob>:
// ASSERT: ebreak
