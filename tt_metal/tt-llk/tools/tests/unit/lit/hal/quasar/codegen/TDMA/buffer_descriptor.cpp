// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_objdump} -h %t/codegen.o | FileCheck %s --check-prefix=NO_RODATA
// RUN: FileCheck %s --check-prefix=RV < %t/codegen.dump
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
//
// NO_RODATA-NOT: .rodata
// clang-format on

// Compare each hal::tdma function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

//--- common.h
#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "hal/tdma.h"
#include "tensix.h"

namespace cfg  = hal::cfg;
namespace tdma = hal::tdma;

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void write_mmio_constant_tile32x32()
{
    tdma::buffer_descriptor<0>.write({
        .l1_base_addr_16b  = 0x1234u,
        .format            = DataFormat::Float16_b,
        .tile_size         = tdma::TileSize::Tile32x32,
        .l1_limit_addr_16b = 0u,
    });
}

extern "C" __attribute__((noinline, used)) void reference_write_mmio_constant_tile32x32()
{
    auto *const regs = reinterpret_cast<volatile std::uint32_t tt_reg_ptr *>(TENSIX_CFG_BASE);
    regs[BUFFER_DESCRIPTOR_TABLE_REG0_L1_BASE_ADDR_ADDR32 + 0u] =
        (0x1234u << BUFFER_DESCRIPTOR_TABLE_REG0_L1_BASE_ADDR_SHAMT) |
        (static_cast<std::uint32_t>(DataFormat::Float16_b) << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_FORMAT_SHAMT);
    regs[BUFFER_DESCRIPTOR_TABLE_REG0_L1_BASE_ADDR_ADDR32 + 1u] = 16u << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_X_DIM_SHAMT;
    regs[BUFFER_DESCRIPTOR_TABLE_REG0_L1_BASE_ADDR_ADDR32 + 2u] =
        (16u << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_Y_DIM_SHAMT) | (4u << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_Z_DIM_SHAMT);
}

extern "C" __attribute__((noinline, used)) void write_mmio_runtime_base_and_limit(const std::uint32_t base, const std::uint32_t limit)
{
    tdma::buffer_descriptor<16>.write({
        .l1_base_addr_16b  = base,
        .format            = DataFormat::Fp8R,
        .tile_size         = tdma::TileSize::Face1x16,
        .l1_limit_addr_16b = limit,
    });
}

extern "C" __attribute__((noinline, used)) void reference_write_mmio_runtime_base_and_limit(const std::uint32_t base, const std::uint32_t limit)
{
    auto *const regs = reinterpret_cast<volatile std::uint32_t tt_reg_ptr *>(TENSIX_CFG_BASE);
    regs[BUFFER_DESCRIPTOR_TABLE_REG16_L1_BASE_ADDR_ADDR32 + 0u] =
        base | (static_cast<std::uint32_t>(DataFormat::Fp8R) << BUFFER_DESCRIPTOR_TABLE_REG16_TILE_FORMAT_SHAMT);
    regs[BUFFER_DESCRIPTOR_TABLE_REG16_L1_BASE_ADDR_ADDR32 + 1u] = limit | (16u << BUFFER_DESCRIPTOR_TABLE_REG16_TILE_X_DIM_SHAMT);
    regs[BUFFER_DESCRIPTOR_TABLE_REG16_L1_BASE_ADDR_ADDR32 + 2u] =
        (1u << BUFFER_DESCRIPTOR_TABLE_REG16_TILE_Y_DIM_SHAMT) | (1u << BUFFER_DESCRIPTOR_TABLE_REG16_TILE_Z_DIM_SHAMT);
}

// RV-LABEL: <write_rv_wrcfg_constant>:
// RV: ttrv_wrcfg {{.*}},255,1
// RV: ttrv_wrcfg {{.*}},3,0
extern "C" __attribute__((noinline, used)) void write_rv_wrcfg_constant()
{
    tdma::buffer_descriptor<2>.write<cfg::Access::RvWrcfg>({
        .l1_base_addr_16b  = 0x0400u,
        .format            = DataFormat::MxFp8P,
        .tile_size         = tdma::TileSize::Face8x16,
        .l1_limit_addr_16b = 0x07ffu,
    });
}

extern "C" __attribute__((noinline, used)) void reference_write_rv_wrcfg_constant()
{
    const std::uint32_t w0 = (0x0400u << BUFFER_DESCRIPTOR_TABLE_REG2_L1_BASE_ADDR_SHAMT) |
                             (static_cast<std::uint32_t>(DataFormat::MxFp8P) << BUFFER_DESCRIPTOR_TABLE_REG2_TILE_FORMAT_SHAMT);
    const std::uint32_t w1 = (0x07ffu << BUFFER_DESCRIPTOR_TABLE_REG2_L1_LIMIT_ADDR_SHAMT) | (16u << BUFFER_DESCRIPTOR_TABLE_REG2_TILE_X_DIM_SHAMT);
    const std::uint32_t w2 = (8u << BUFFER_DESCRIPTOR_TABLE_REG2_TILE_Y_DIM_SHAMT) | (1u << BUFFER_DESCRIPTOR_TABLE_REG2_TILE_Z_DIM_SHAMT);
    const std::uint32_t a0 = BUFFER_DESCRIPTOR_TABLE_REG2_L1_BASE_ADDR_ADDR32;
    const std::uint32_t a2 = BUFFER_DESCRIPTOR_TABLE_REG2_TILE_Y_DIM_ADDR32;
    asm volatile("ttrv_wrcfg %0, %1, %2, 255, 1" : : "r"(w0), "r"(w1), "r"(a0));
    asm volatile("ttrv_wrcfg %0, %1, %2, 3, 0" : : "r"(w2), "r"(w2), "r"(a2));
}

// RV-LABEL: <write_rv_wrcfg_runtime>:
// RV: ttrv_wrcfg {{.*}},255,1
// RV: ttrv_wrcfg {{.*}},3,0
extern "C" __attribute__((noinline, used)) void write_rv_wrcfg_runtime(const std::uint32_t base, const std::uint32_t limit)
{
    tdma::buffer_descriptor<24>.write<cfg::Access::RvWrcfg>({
        .l1_base_addr_16b  = base,
        .format            = DataFormat::Float32,
        .tile_size         = tdma::TileSize::Tile32x32,
        .l1_limit_addr_16b = limit,
    });
}

extern "C" __attribute__((noinline, used)) void reference_write_rv_wrcfg_runtime(const std::uint32_t base, const std::uint32_t limit)
{
    const std::uint32_t w0 = base;
    const std::uint32_t w1 = limit | (16u << BUFFER_DESCRIPTOR_TABLE_REG24_TILE_X_DIM_SHAMT);
    const std::uint32_t w2 = (16u << BUFFER_DESCRIPTOR_TABLE_REG24_TILE_Y_DIM_SHAMT) | (4u << BUFFER_DESCRIPTOR_TABLE_REG24_TILE_Z_DIM_SHAMT);
    const std::uint32_t a0 = BUFFER_DESCRIPTOR_TABLE_REG24_L1_BASE_ADDR_ADDR32;
    const std::uint32_t a2 = BUFFER_DESCRIPTOR_TABLE_REG24_TILE_Y_DIM_ADDR32;
    asm volatile("ttrv_wrcfg %0, %1, %2, 255, 1" : : "r"(w0), "r"(w1), "r"(a0));
    asm volatile("ttrv_wrcfg %0, %1, %2, 3, 0" : : "r"(w2), "r"(w2), "r"(a2));
}

extern "C" __attribute__((noinline, used)) void write_rmwcib_constant()
{
    tdma::buffer_descriptor<6>.write<cfg::Access::TensixCfgUnit>({
        .l1_base_addr_16b  = 0x01234u,
        .format            = DataFormat::Float16_b,
        .tile_size         = tdma::TileSize::Tile32x32,
        .l1_limit_addr_16b = 0x05678u,
    });
}

extern "C" __attribute__((noinline, used)) void reference_write_rmwcib_constant()
{
    constexpr auto bd = cfg::BufferDescriptorTable[6];
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<bd.L1BaseAddr>(0x01234u),
        cfg::set<bd.TileFormat>(static_cast<std::uint32_t>(DataFormat::Float16_b)),
        cfg::set<bd.L1LimitAddr>(0x05678u),
        cfg::set<bd.TileXDim>(16u),
        cfg::set<bd.TileYDim>(16u),
        cfg::set<bd.TileZDim>(4u));
}

extern "C" __attribute__((noinline, used)) void write_base_addr_mmio(const std::uint32_t base)
{
    tdma::buffer_descriptor<1>.write_base_addr(base);
}

extern "C" __attribute__((noinline, used)) void reference_write_base_addr_mmio(const std::uint32_t base)
{
    cfg::write<cfg::Access::MMIO, cfg::BufferDescriptorTable[1].L1BaseAddr>(base);
}

extern "C" __attribute__((noinline, used)) void write_base_addr_rmwcib()
{
    tdma::buffer_descriptor<16>.write_base_addr<cfg::Access::TensixCfgUnit>(0x12345u);
}

extern "C" __attribute__((noinline, used)) void reference_write_base_addr_rmwcib()
{
    TTI_RMWCIB0(BUFFER_DESCRIPTOR_TABLE_REG16_L1_BASE_ADDR_ADDR32, 0xff, 0x45);
    TTI_RMWCIB1(BUFFER_DESCRIPTOR_TABLE_REG16_L1_BASE_ADDR_ADDR32, 0xff, 0x23);
    TTI_RMWCIB2(BUFFER_DESCRIPTOR_TABLE_REG16_L1_BASE_ADDR_ADDR32, 0x0f, 0x01);
}

extern "C" __attribute__((noinline, used)) void write_limit_addr_mmio(const std::uint32_t limit)
{
    tdma::buffer_descriptor<3>.write_limit_addr(limit);
}

extern "C" __attribute__((noinline, used)) void reference_write_limit_addr_mmio(const std::uint32_t limit)
{
    cfg::write<cfg::Access::MMIO, cfg::BufferDescriptorTable[3].L1LimitAddr>(limit);
}

extern "C" __attribute__((noinline, used)) void write_format_mmio(const DataFormat format)
{
    tdma::buffer_descriptor<4>.write_format(format);
}

extern "C" __attribute__((noinline, used)) void reference_write_format_mmio(const DataFormat format)
{
    cfg::write<cfg::Access::MMIO, cfg::BufferDescriptorTable[4].TileFormat>(static_cast<std::uint32_t>(format));
}

extern "C" __attribute__((noinline, used)) void write_tile_size_mmio()
{
    tdma::buffer_descriptor<5>.write_tile_size(tdma::TileSize::Face1x16);
}

extern "C" __attribute__((noinline, used)) void reference_write_tile_size_mmio()
{
    constexpr auto bd = cfg::BufferDescriptorTable[5];
    cfg::write<cfg::Access::MMIO>(cfg::set<bd.TileXDim>(16u), cfg::set<bd.TileYDim>(1u), cfg::set<bd.TileZDim>(1u));
}

//--- asserts.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void assert_valid_constant_write()
{
    tdma::buffer_descriptor<0>.write({
        .l1_base_addr_16b  = 0x100u,
        .format            = DataFormat::Float16_b,
        .tile_size         = tdma::TileSize::Tile32x32,
        .l1_limit_addr_16b = 0x200u,
    });
}

// ASSERT-LABEL: <assert_valid_constant_write>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void assert_valid_constant_fields()
{
    tdma::buffer_descriptor<0>.write_base_addr(0x100u);
    tdma::buffer_descriptor<0>.write_limit_addr(0x200u);
    tdma::buffer_descriptor<0>.write_format(DataFormat::Float16_b);
    tdma::buffer_descriptor<0>.write_tile_size(tdma::TileSize::Face4x16);
}

// ASSERT-LABEL: <assert_valid_constant_fields>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void assert_runtime_base(const std::uint32_t base)
{
    tdma::buffer_descriptor<0>.write({.l1_base_addr_16b = base, .format = DataFormat::Float16_b, .tile_size = tdma::TileSize::Tile32x32});
}

// ASSERT-LABEL: <assert_runtime_base>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_limit(const std::uint32_t limit)
{
    tdma::buffer_descriptor<0>.write(
        {.l1_base_addr_16b = 0x100u, .format = DataFormat::Float16_b, .tile_size = tdma::TileSize::Tile32x32, .l1_limit_addr_16b = limit});
}

// ASSERT-LABEL: <assert_runtime_limit>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_format(const DataFormat format)
{
    tdma::buffer_descriptor<0>.write({.l1_base_addr_16b = 0x100u, .format = format, .tile_size = tdma::TileSize::Tile32x32});
}

// ASSERT-LABEL: <assert_runtime_format>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_tile_size(const tdma::TileSize size)
{
    tdma::buffer_descriptor<0>.write({.l1_base_addr_16b = 0x100u, .format = DataFormat::Float16_b, .tile_size = size});
}

// ASSERT-LABEL: <assert_runtime_tile_size>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_base_addr_only(const std::uint32_t base)
{
    tdma::buffer_descriptor<1>.write_base_addr(base);
}

// ASSERT-LABEL: <assert_runtime_base_addr_only>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_format_only(const DataFormat format)
{
    tdma::buffer_descriptor<1>.write_format(format);
}

// ASSERT-LABEL: <assert_runtime_format_only>:
// ASSERT: ebreak
