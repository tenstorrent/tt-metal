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

constexpr tdma::BufferLayout bf16 {DataFormat::Float16_b, tdma::TileSize::Tile32x32};
constexpr tdma::BufferLayout fp8_row {DataFormat::Fp8R, tdma::TileSize::Face1x16};

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void write_mmio_constant_tile32x32()
{
    tdma::buffer_descriptor<0>.write<bf16>({0x1234u});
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
    tdma::buffer_descriptor<16>.write<fp8_row>({base, limit});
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
    constexpr tdma::BufferLayout layout {DataFormat::MxFp8P, tdma::TileSize::Face8x16};
    tdma::buffer_descriptor<2>.write<layout, cfg::Access::RvWrcfg>({0x0400u, 0x07ffu});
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
    constexpr tdma::BufferLayout layout {DataFormat::Float32, tdma::TileSize::Tile32x32};
    tdma::buffer_descriptor<24>.write<layout, cfg::Access::RvWrcfg>({base, limit});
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
    tdma::buffer_descriptor<6>.write<bf16, cfg::Access::TensixCfgUnit>({0x01234u, 0x05678u});
}

extern "C" __attribute__((noinline, used)) void reference_write_rmwcib_constant()
{
    constexpr auto w0 = BUFFER_DESCRIPTOR_TABLE_REG6_L1_BASE_ADDR_ADDR32;
    constexpr auto w1 = BUFFER_DESCRIPTOR_TABLE_REG6_L1_LIMIT_ADDR_ADDR32;
    constexpr auto w2 = BUFFER_DESCRIPTOR_TABLE_REG6_TILE_Y_DIM_ADDR32;
    TTI_RMWCIB0(w0, 0xff, 0x34);
    TTI_RMWCIB1(w0, 0xff, 0x12);
    TTI_RMWCIB2(w0, 0xff, static_cast<std::uint32_t>(DataFormat::Float16_b) << 4u);
    TTI_RMWCIB3(w0, 0x0f, 0x00);
    TTI_RMWCIB0(w1, 0xff, 0x78);
    TTI_RMWCIB1(w1, 0xff, 0x56);
    TTI_RMWCIB2(w1, 0xff, 0x00);
    TTI_RMWCIB3(w1, 0x0f, 0x01);
    TTI_RMWCIB0(w2, 0xff, 16u);
    TTI_RMWCIB1(w2, 0xff, 4u);
}

extern "C" __attribute__((noinline, used)) void write_rmwcib_runtime(const std::uint32_t base, const std::uint32_t limit)
{
    tdma::buffer_descriptor<6>.write<bf16, cfg::Access::TensixCfgUnit>({base, limit});
}

extern "C" __attribute__((noinline, used)) void reference_write_rmwcib_runtime(const std::uint32_t base, const std::uint32_t limit)
{
    constexpr auto w0 = BUFFER_DESCRIPTOR_TABLE_REG6_L1_BASE_ADDR_ADDR32;
    constexpr auto w1 = BUFFER_DESCRIPTOR_TABLE_REG6_L1_LIMIT_ADDR_ADDR32;
    constexpr auto w2 = BUFFER_DESCRIPTOR_TABLE_REG6_TILE_Y_DIM_ADDR32;
    // CFG groups the fields by word before extracting the RMWCIB byte lanes.
    const auto base_word = (base & BUFFER_DESCRIPTOR_TABLE_REG6_L1_BASE_ADDR_MASK) |
                           (static_cast<std::uint32_t>(DataFormat::Float16_b) << BUFFER_DESCRIPTOR_TABLE_REG6_TILE_FORMAT_SHAMT);
    const auto limit_word = (limit & BUFFER_DESCRIPTOR_TABLE_REG6_L1_LIMIT_ADDR_MASK) | (16u << BUFFER_DESCRIPTOR_TABLE_REG6_TILE_X_DIM_SHAMT);
    TT_RMWCIB0(w0, 0xff, base_word & 0xffu);
    TT_RMWCIB1(w0, 0xff, (base_word >> 8u) & 0xffu);
    TT_RMWCIB2(w0, 0xff, (base_word >> 16u) & 0xffu);
    TTI_RMWCIB3(w0, 0x0f, 0x00);
    TT_RMWCIB0(w1, 0xff, limit_word & 0xffu);
    TT_RMWCIB1(w1, 0xff, (limit_word >> 8u) & 0xffu);
    TT_RMWCIB2(w1, 0xff, (limit_word >> 16u) & 0xffu);
    TTI_RMWCIB3(w1, 0x0f, 0x01);
    TTI_RMWCIB0(w2, 0xff, 16u);
    TTI_RMWCIB1(w2, 0xff, 4u);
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

extern "C" __attribute__((noinline, used)) void write_layout_mmio()
{
    tdma::buffer_descriptor<4>.write_layout<fp8_row>();
}

extern "C" __attribute__((noinline, used)) void reference_write_layout_mmio()
{
    auto *const regs  = reinterpret_cast<volatile std::uint32_t tt_reg_ptr *>(TENSIX_CFG_BASE);
    constexpr auto w0 = BUFFER_DESCRIPTOR_TABLE_REG4_TILE_FORMAT_ADDR32;
    constexpr auto w1 = BUFFER_DESCRIPTOR_TABLE_REG4_TILE_X_DIM_ADDR32;
    constexpr auto w2 = BUFFER_DESCRIPTOR_TABLE_REG4_TILE_Y_DIM_ADDR32;
    regs[w0]          = (regs[w0] & ~BUFFER_DESCRIPTOR_TABLE_REG4_TILE_FORMAT_MASK) |
               (static_cast<std::uint32_t>(DataFormat::Fp8R) << BUFFER_DESCRIPTOR_TABLE_REG4_TILE_FORMAT_SHAMT);
    regs[w1] = (regs[w1] & ~BUFFER_DESCRIPTOR_TABLE_REG4_TILE_X_DIM_MASK) | (16u << BUFFER_DESCRIPTOR_TABLE_REG4_TILE_X_DIM_SHAMT);
    regs[w2] = (1u << BUFFER_DESCRIPTOR_TABLE_REG4_TILE_Y_DIM_SHAMT) | (1u << BUFFER_DESCRIPTOR_TABLE_REG4_TILE_Z_DIM_SHAMT);
}

extern "C" __attribute__((noinline, used)) void write_layout_rmwcib()
{
    tdma::buffer_descriptor<5>.write_layout<bf16, cfg::Access::TensixCfgUnit>();
}

extern "C" __attribute__((noinline, used)) void reference_write_layout_rmwcib()
{
    TTI_RMWCIB2(BUFFER_DESCRIPTOR_TABLE_REG5_TILE_FORMAT_ADDR32, 0xf0, static_cast<std::uint32_t>(DataFormat::Float16_b) << 4u);
    TTI_RMWCIB3(BUFFER_DESCRIPTOR_TABLE_REG5_TILE_FORMAT_ADDR32, 0x0f, 0u);
    TTI_RMWCIB2(BUFFER_DESCRIPTOR_TABLE_REG5_TILE_X_DIM_ADDR32, 0xf0, 0u);
    TTI_RMWCIB3(BUFFER_DESCRIPTOR_TABLE_REG5_TILE_X_DIM_ADDR32, 0x0f, 1u);
    TTI_RMWCIB0(BUFFER_DESCRIPTOR_TABLE_REG5_TILE_Y_DIM_ADDR32, 0xff, 16u);
    TTI_RMWCIB1(BUFFER_DESCRIPTOR_TABLE_REG5_TILE_Z_DIM_ADDR32, 0xff, 4u);
}

//--- asserts.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void assert_valid_constant_write()
{
    tdma::buffer_descriptor<0>.write<bf16>({0x100u, 0x200u});
}

// ASSERT-LABEL: <assert_valid_constant_write>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void assert_valid_constant_fields()
{
    tdma::buffer_descriptor<0>.write_base_addr(0x100u);
    tdma::buffer_descriptor<0>.write_limit_addr(0x200u);
    tdma::buffer_descriptor<0>.write_layout<fp8_row>();
}

// ASSERT-LABEL: <assert_valid_constant_fields>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void assert_runtime_base(const std::uint32_t base)
{
    tdma::buffer_descriptor<0>.write<bf16>({base});
}

// ASSERT-LABEL: <assert_runtime_base>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_limit(const std::uint32_t limit)
{
    tdma::buffer_descriptor<0>.write<bf16>({0x100u, limit});
}

// ASSERT-LABEL: <assert_runtime_limit>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_range_rmwcib(const std::uint32_t base, const std::uint32_t limit)
{
    tdma::buffer_descriptor<0>.write<bf16, cfg::Access::TensixCfgUnit>({base, limit});
}

// ASSERT-LABEL: <assert_runtime_range_rmwcib>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_base_addr_only(const std::uint32_t base)
{
    tdma::buffer_descriptor<1>.write_base_addr(base);
}

// ASSERT-LABEL: <assert_runtime_base_addr_only>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_limit_addr_only(const std::uint32_t limit)
{
    tdma::buffer_descriptor<1>.write_limit_addr(limit);
}

// ASSERT-LABEL: <assert_runtime_limit_addr_only>:
// ASSERT: ebreak
