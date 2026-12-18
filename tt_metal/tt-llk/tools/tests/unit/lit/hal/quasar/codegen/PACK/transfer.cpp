// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_objdump} -h %t/codegen.o | FileCheck %s --check-prefix=NO_RODATA
// RUN: %{quasar_tensix_compile} %{quasar_pack_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
//
// NO_RODATA-NOT: .rodata
// clang-format on

// Compare each hal::pack transfer function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

//--- common.h
#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "hal/mop.h"
#include "hal/pack.h"
#include "hal/tdma.h"

//--- codegen.cpp
#include "common.h"

namespace pack = hal::pack;
namespace tdma = hal::tdma;

// -----------------------------------------------------------------------------
// Compile-time constants: Packer0 (Dest -> L1) and Packer1 (SrcS -> L1)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void pack_constants_packer0()
{
    pack::Packer0.tile<pack::DataValid::Clear>(tdma::buffer_descriptor<0>, {.src_tile = 12u, .dst_tile = 5u});
    pack::Packer0.tile_inc<pack::DataValid::Keep, pack::Tile {.src_tile = 2u, .dst_tile = 1u}>(tdma::buffer_descriptor<1>);
    constexpr pack::FaceConfig packer0_face {
        .dvalid   = pack::DataValid::Keep,
        .src_face = 2u,
        .dst_face = 1u,
        .src_step = tdma::RegTileStep::Step2,
        .dst_step = tdma::L1TileStep::Step4,
    };
    pack::Packer0.face<packer0_face>(tdma::buffer_descriptor<2>);
    constexpr pack::FaceConfig packer0_face_inc {.dvalid = pack::DataValid::Clear, .src_face = 1u, .dst_face = 0u, .dst_step = tdma::L1TileStep::Step1};
    pack::Packer0.face_inc<packer0_face_inc>(tdma::buffer_descriptor<3>);
    constexpr pack::RowConfig packer0_row {
        .dvalid   = pack::DataValid::Keep,
        .src_row  = 7u,
        .dst_row  = 3u,
        .src_face = 1u,
        .dst_face = 2u,
        .src_step = tdma::RegTileStep::Step1,
        .dst_step = tdma::L1TileStep::Step8,
    };
    pack::Packer0.row<packer0_row>(tdma::buffer_descriptor<4>);
    constexpr pack::RowConfig packer0_row_inc {
        .dvalid   = pack::DataValid::Clear,
        .src_row  = 1u,
        .dst_row  = 1u,
        .src_face = 0u,
        .dst_face = 0u,
        .src_step = tdma::RegTileStep::Step4,
        .dst_step = tdma::L1TileStep::Step64,
    };
    pack::Packer0.row_inc<packer0_row_inc>(tdma::buffer_descriptor<5>);
    pack::Packer0.stride<pack::StrideConfig {.dvalid = pack::DataValid::Keep}>(tdma::buffer_descriptor<6>, {.l1_row = 16u, .l1_tile = 5u, .src_row_mul4 = 8u});
    constexpr pack::StrideIncConfig packer0_stride_inc {
        .dvalid       = pack::DataValid::Clear,
        .src_row_mode = pack::StrideSrcRowMode::Increment,
        .tile_step    = tdma::StrideTileStep::Step16,
    };
    pack::Packer0.stride_inc<packer0_stride_inc>(tdma::buffer_descriptor<7>, {.l1_row = 0u});
}

extern "C" __attribute__((noinline, used)) void reference_pack_constants_packer0()
{
    TTI_PACR0_TILE(5u, 12u, 0u, 1u);
    TTI_PACR0_TILE_INC(1u, 2u, 1u, 0u);
    TTI_PACR0_FACE(1u, 2u, 3u, 2u, 2u, 0u);
    TTI_PACR0_FACE_INC(0u, 1u, 1u, 0u, 3u, 1u);
    TTI_PACR0_ROW(3u, 7u, 2u, 1u, 4u, 1u, 4u, 0u);
    TTI_PACR0_ROW_INC(1u, 1u, 0u, 0u, 7u, 3u, 5u, 1u);
    TTI_PACR_STRIDE(8u, 0u, 5u, 0u, 16u, 6u, 0u, 0u);
    TTI_PACR_STRIDE(0u, 1u, 4u, 1u, 0u, 7u, 0u, 1u);
}

extern "C" __attribute__((noinline, used)) void pack_constants_packer1()
{
    pack::Packer1.tile<pack::DataValid::Keep>(tdma::buffer_descriptor<8>, {.src_tile = 511u, .dst_tile = 255u});
    pack::Packer1.tile_inc<pack::DataValid::Clear, pack::Tile {.src_tile = 0u, .dst_tile = 4u}>(tdma::buffer_descriptor<9>);
    pack::Packer1.face<pack::FaceConfig {.dvalid = pack::DataValid::Clear, .src_face = 3u, .dst_face = 2u}>(tdma::buffer_descriptor<10>);
    constexpr pack::FaceConfig packer1_face_inc {.dvalid = pack::DataValid::Keep, .src_face = 1u, .dst_face = 1u, .dst_step = tdma::L1TileStep::Step32};
    pack::Packer1.face_inc<packer1_face_inc>(tdma::buffer_descriptor<11>);
    constexpr pack::RowConfig packer1_row {.dvalid = pack::DataValid::Clear, .src_row = 15u, .dst_row = 0u, .src_face = 3u, .dst_face = 0u};
    pack::Packer1.row<packer1_row>(tdma::buffer_descriptor<12>);
    constexpr pack::RowConfig packer1_row_inc {.dvalid = pack::DataValid::Keep, .src_row = 2u, .dst_row = 4u, .src_face = 1u, .dst_face = 1u};
    pack::Packer1.row_inc<packer1_row_inc>(tdma::buffer_descriptor<13>);
    constexpr pack::StrideConfig packer1_stride {.dvalid = pack::DataValid::Clear, .src_row_mode = pack::StrideSrcRowMode::Increment, .src_row_inc = 63u};
    pack::Packer1.stride<packer1_stride>(tdma::buffer_descriptor<14>, {.l1_row = 63u, .l1_tile = 7u});
    pack::Packer1.stride_inc<pack::StrideIncConfig {.dvalid = pack::DataValid::Keep, .tile_step = tdma::StrideTileStep::Step128}>(
        tdma::buffer_descriptor<15>, {.l1_row = 4u, .src_row_mul4 = 4u});
}

extern "C" __attribute__((noinline, used)) void reference_pack_constants_packer1()
{
    TTI_PACR1_TILE(255u, 511u, 8u, 0u);
    TTI_PACR1_TILE_INC(4u, 0u, 9u, 1u);
    TTI_PACR1_FACE(2u, 3u, 0u, 0u, 10u, 1u);
    TTI_PACR1_FACE_INC(1u, 1u, 6u, 0u, 11u, 0u);
    TTI_PACR1_ROW(0u, 15u, 0u, 3u, 0u, 0u, 12u, 1u);
    TTI_PACR1_ROW_INC(4u, 2u, 1u, 1u, 0u, 0u, 13u, 0u);
    TTI_PACR_STRIDE(63u, 1u, 7u, 0u, 63u, 14u, 1u, 1u);
    TTI_PACR_STRIDE(4u, 0u, 7u, 1u, 4u, 15u, 1u, 0u);
}

// -----------------------------------------------------------------------------
// PACR_UNTILIZE & engine-scoped .counters()
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void pack_untilize_and_counters()
{
    pack::Packer0.counters().reset_src();
    pack::Packer0.counters().set_dst(3u);
    pack::Packer0.untilize<pack::UntilizeConfig {.dvalid = pack::DataValid::Clear, .src_z_inc = 1u}>(tdma::buffer_descriptor<0>);
    constexpr pack::UntilizeConfig packer0_untilize_reset {
        .dvalid = pack::DataValid::Keep, .reset = tdma::ZCounterReset::Both, .src_z_inc = 2u, .dst_z_inc = 3u};
    pack::Packer0.untilize<packer0_untilize_reset>(tdma::buffer_descriptor<16>);
    pack::Packer1.counters().increment_dst(1u);
}

extern "C" __attribute__((noinline, used)) void reference_pack_untilize_and_counters()
{
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, 3u, 0u);
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 3u, 3u);
    TTI_PACR_UNTILIZE(0u, 0u, 0u, 1u, 0u, 0u, 1u);
    TTI_PACR_UNTILIZE(0u, 3u, 3u, 2u, 0u, 16u, 0u);
    TTI_INC_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 4u, 1u);
}

// -----------------------------------------------------------------------------
// Live tile offsets alongside immediate face and row transfers.
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void pack_runtime_offsets(const std::uint32_t tile)
{
    constexpr auto bd = tdma::buffer_descriptor<13>;
    pack::Packer0.tile<pack::DataValid::Clear>(bd, {.src_tile = tile, .dst_tile = 1u});
    constexpr pack::FaceConfig packer1_face {.dvalid = pack::DataValid::Keep, .dst_face = 1u, .src_step = tdma::RegTileStep::Step2};
    pack::Packer1.face<packer1_face>(bd);
    constexpr pack::RowConfig packer0_row {.dvalid = pack::DataValid::Clear, .src_row = 9u, .dst_step = tdma::L1TileStep::Step4};
    pack::Packer0.row<packer0_row>(bd);
    pack::Packer0.face<pack::FaceConfig {.dvalid = pack::DataValid::Keep}>(bd);
    pack::Packer1.row<pack::RowConfig {.dvalid = pack::DataValid::Clear}>(bd);
}

extern "C" __attribute__((noinline, used)) void reference_pack_runtime_offsets(const std::uint32_t tile)
{
    TT_PACR0_TILE(1u, tile, 13u, 1u);
    TTI_PACR1_FACE(1u, 0u, 0u, 2u, 13u, 0u);
    TTI_PACR0_ROW(0u, 9u, 0u, 0u, 3u, 0u, 13u, 1u);
    TTI_PACR0_FACE(0u, 0u, 0u, 0u, 13u, 0u);
    TTI_PACR1_ROW(0u, 0u, 0u, 0u, 0u, 0u, 13u, 1u);
}

extern "C" __attribute__((noinline, used)) void pack_runtime_stride(const std::uint32_t l1_row, const std::uint32_t tile, const std::uint32_t src_row_mul4)
{
    constexpr auto bd = tdma::buffer_descriptor<5>;
    constexpr pack::StrideIncConfig packer0_stride_inc {
        .dvalid       = pack::DataValid::Clear,
        .src_row_mode = pack::StrideSrcRowMode::Increment,
        .tile_step    = tdma::StrideTileStep::Step1,
        .src_row_inc  = 2u,
    };
    pack::Packer0.stride_inc<packer0_stride_inc>(bd, {.l1_row = l1_row});
    pack::Packer1.stride_inc<pack::StrideIncConfig {.dvalid = pack::DataValid::Keep}>(bd, {.src_row_mul4 = src_row_mul4});
    constexpr pack::StrideConfig packer0_stride {.dvalid = pack::DataValid::Keep, .src_row_mode = pack::StrideSrcRowMode::Increment, .src_row_inc = 4u};
    pack::Packer0.stride<packer0_stride>(bd, {.l1_tile = tile});
}

extern "C" __attribute__((noinline, used)) void reference_pack_runtime_stride(
    const std::uint32_t l1_row, const std::uint32_t tile, const std::uint32_t src_row_mul4)
{
    TT_PACR_STRIDE(2u, 1u, 0u, 1u, l1_row, 5u, 0u, 1u);
    TT_PACR_STRIDE(src_row_mul4, 0u, 0u, 1u, 0u, 5u, 1u, 0u);
    TT_PACR_STRIDE(4u, 1u, tile, 0u, 0u, 5u, 0u, 0u);
}

// -----------------------------------------------------------------------------
// RV_PACR: direct whole-tile, counter-indexed whole-tile, and untilize transfers
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void rv_pack_tile(const std::uint32_t tile_addr, const std::uint32_t src_row)
{
    constexpr auto config = tdma::RvConfig {.src_format = DataFormat::Float32, .dst_format = DataFormat::Float16_b, .tile_size = tdma::TileSize::Tile32x32};
    pack::Packer0.rv_pack<pack::DataValid::Clear, config>({.l1_addr_16b = tile_addr, .src_row = src_row});
}

extern "C" __attribute__((noinline, used)) void reference_rv_pack_tile(const std::uint32_t tile_addr, const std::uint32_t src_row)
{
    const std::uint32_t word0 = (tile_addr << 11u) | (src_row << 1u) | 1u;
    const std::uint32_t word1 = (static_cast<std::uint32_t>(DataFormat::Float32) << 8u) | static_cast<std::uint32_t>(DataFormat::Float16_b);
    const std::uint32_t word2 = 0u;
    asm volatile("ttrv_pacr %0, %1, %2" : : "r"(word0), "r"(word1), "r"(word2));
}

extern "C" __attribute__((noinline, used)) void rv_pack_inc_mode(const std::uint32_t base_addr)
{
    constexpr tdma::RvConfig config {
        .src_format = DataFormat::Float32,
        .dst_format = DataFormat::Tf32,
        .tile_size  = tdma::TileSize::Face16x16,
        .inc_dst    = true,
    };
    pack::Packer1.rv_pack_inc<pack::DataValid::Clear, config>({.l1_addr_16b = base_addr});
}

extern "C" __attribute__((noinline, used)) void reference_rv_pack_inc_mode(const std::uint32_t base_addr)
{
    const std::uint32_t word0 = 1u;
    const std::uint32_t word1 = (static_cast<std::uint32_t>(DataFormat::Float32) << 8u) | static_cast<std::uint32_t>(DataFormat::Tf32);
    const std::uint32_t word2 = (1u << 26u) | (1u << 24u) | (1u << 20u) | (base_addr << 2u) | 1u;
    asm volatile("ttrv_pacr %0, %1, %2" : : "r"(word0), "r"(word1), "r"(word2));
}

extern "C" __attribute__((noinline, used)) void rv_pack_untilize(const std::uint32_t base_addr, const std::uint32_t offset, const std::uint32_t stride)
{
    constexpr tdma::RvConfig config {.inc_src = true, .inc_dst = true};
    pack::Packer0.rv_untilize_inc<pack::DataValid::Keep, config>({.l1_base_addr_16b = base_addr, .l1_row_offset = offset, .untilize_stride = stride});
}

extern "C" __attribute__((noinline, used)) void reference_rv_pack_untilize(
    const std::uint32_t base_addr, const std::uint32_t offset, const std::uint32_t stride)
{
    const std::uint32_t word0 = offset << 11u;
    const std::uint32_t word1 = (stride << 16u) | (static_cast<std::uint32_t>(DataFormat::Float16_b) << 8u) | static_cast<std::uint32_t>(DataFormat::Float16_b);
    const std::uint32_t word2 = (1u << 26u) | (1u << 25u) | (1u << 24u) | (1u << 23u) | (base_addr << 2u) | 0u;
    asm volatile("ttrv_pacr %0, %1, %2" : : "r"(word0), "r"(word1), "r"(word2));
}

// -----------------------------------------------------------------------------
// MOP Template 1 composition with .operation() and .counters().operation()
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void program_mop_with_pack()
{
    hal::mop::program(hal::mop::outer<1u>(
        pack::Packer0.counters().operation().reset_src(),
        hal::mop::inner<4u>(
            pack::Packer0.operation().tile_inc<pack::DataValid::Clear, pack::Tile {.src_tile = 1u, .dst_tile = 1u}>(tdma::buffer_descriptor<0>),
            pack::Packer1.operation().face_inc<pack::FaceConfig {.dvalid = pack::DataValid::Clear, .dst_face = 1u}>(tdma::buffer_descriptor<1>)),
        pack::Packer0.operation().untilize<pack::UntilizeConfig {.dvalid = pack::DataValid::Clear, .reset = tdma::ZCounterReset::DstZ}>(
            tdma::buffer_descriptor<0>)));
}

extern "C" __attribute__((noinline, used)) void reference_program_mop_with_pack()
{
    constexpr std::uint32_t start_op = TT_OP_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, 3u, 0u);
    constexpr std::uint32_t op0      = TT_OP_PACR0_TILE_INC(1u, 1u, 0u, 1u);
    constexpr std::uint32_t op1      = TT_OP_PACR1_FACE_INC(1u, 0u, 0u, 0u, 1u, 1u);
    constexpr std::uint32_t end      = TT_OP_PACR_UNTILIZE(0u, 2u, 0u, 0u, 0u, 0u, 1u);

    hal::sync::wait::mop_expander_idle();
    auto* const regs              = reinterpret_cast<volatile mop_config_regs_t*>(MOP_CFG_BASE);
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 1u;
    regs->BANK0_LOOP1_LEN         = 4u;
    regs->BANK0_LOOP_START_INSTR0 = start_op;
    regs->BANK0_LOOP_END_INSTR0   = end;
    regs->BANK0_LOOP_END_INSTR1   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = op0;
    regs->BANK0_LOOP_INSTR1       = op1;
    regs->BANK0_LOOP0_LAST_INSTR  = op1;
    regs->BANK0_LOOP1_LAST_INSTR  = op1;
}

//--- asserts.cpp
#include "common.h"

namespace pack = hal::pack;
namespace tdma = hal::tdma;

// ASSERT-LABEL: <assert_valid_constants>:
// ASSERT-NOT: ebreak
// ASSERT: ret
extern "C" __attribute__((noinline, used)) void assert_valid_constants()
{
    pack::Packer0.tile<pack::DataValid::Clear>(tdma::buffer_descriptor<31>, {.src_tile = 511u, .dst_tile = 255u});
    constexpr pack::FaceConfig packer1_face_inc {
        .dvalid   = pack::DataValid::Keep,
        .src_face = 3u,
        .dst_face = 3u,
        .src_step = tdma::RegTileStep::Step4,
        .dst_step = tdma::L1TileStep::Step64,
    };
    pack::Packer1.face_inc<packer1_face_inc>(tdma::buffer_descriptor<0>);
    constexpr pack::RowConfig packer0_row {.dvalid = pack::DataValid::Clear, .src_row = 15u, .dst_row = 15u, .src_face = 3u, .dst_face = 3u};
    pack::Packer0.row<packer0_row>(tdma::buffer_descriptor<1>);
    constexpr pack::StrideConfig packer1_stride {.dvalid = pack::DataValid::Keep, .src_row_mode = pack::StrideSrcRowMode::Increment, .src_row_inc = 63u};
    pack::Packer1.stride<packer1_stride>(tdma::buffer_descriptor<2>, {.l1_row = 63u, .l1_tile = 7u});
    constexpr auto config = tdma::RvConfig {.src_format = DataFormat::Float32, .dst_format = DataFormat::MxFp4};
    pack::Packer0.rv_untilize<pack::DataValid::Clear, config>({
        .l1_base_addr_16b = tdma::L1_ADDR_16B_MAX,
        .l1_row_offset    = tdma::RV_L1_ROW_OFFSET_MAX,
        .src_row          = tdma::RV_REG_ROW_MAX,
        .untilize_stride  = tdma::RV_STRIDE_MAX,
    });
}

// ASSERT-LABEL: <checked_runtime_tile>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_runtime_tile(const std::uint32_t dst_tile)
{
    pack::Packer0.tile<pack::DataValid::Clear>(tdma::buffer_descriptor<0>, {.dst_tile = dst_tile});
}

// ASSERT-LABEL: <checked_runtime_rv_pack>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_runtime_rv_pack(const std::uint32_t src_row)
{
    pack::Packer0.rv_pack<pack::DataValid::Keep, tdma::RvConfig {}>({.src_row = src_row});
}
