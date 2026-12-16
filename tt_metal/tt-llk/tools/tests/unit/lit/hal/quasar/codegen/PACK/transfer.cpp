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
    pack::Packer0.tile_inc<pack::DataValid::Keep>(tdma::buffer_descriptor<1>, {.src_tile = 2u, .dst_tile = 1u});
    pack::Packer0.face<pack::DataValid::Keep>(
        tdma::buffer_descriptor<2>, {.src_face = 2u, .dst_face = 1u, .src_tile_inc = tdma::RegTileStep::Step2, .dst_tile_inc = tdma::L1TileStep::Step4});
    pack::Packer0.face_inc<pack::DataValid::Clear>(
        tdma::buffer_descriptor<3>, {.src_face = 1u, .dst_face = 0u, .src_tile_inc = tdma::RegTileStep::Step0, .dst_tile_inc = tdma::L1TileStep::Step1});
    pack::Packer0.row<pack::DataValid::Keep>(
        tdma::buffer_descriptor<4>,
        {.src_row = 7u, .dst_row = 3u, .src_face = 1u, .dst_face = 2u, .src_tile_inc = tdma::RegTileStep::Step1, .dst_tile_inc = tdma::L1TileStep::Step8});
    pack::Packer0.row_inc<pack::DataValid::Clear>(
        tdma::buffer_descriptor<5>,
        {.src_row = 1u, .dst_row = 1u, .src_face = 0u, .dst_face = 0u, .src_tile_inc = tdma::RegTileStep::Step4, .dst_tile_inc = tdma::L1TileStep::Step64});
    pack::Packer0.stride<pack::DataValid::Keep, pack::StrideSrcRowMode::Offset>(tdma::buffer_descriptor<6>, {.l1_row = 16u, .l1_tile = 5u, .src_row_mul4 = 8u});
    pack::Packer0.stride_inc<pack::DataValid::Clear, pack::StrideSrcRowMode::Increment>(
        tdma::buffer_descriptor<7>, {.l1_row = 0u, .l1_tile_inc = tdma::StrideTileStep::Step16, .src_row_mul4 = 0u});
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
    pack::Packer1.tile_inc<pack::DataValid::Clear>(tdma::buffer_descriptor<9>, {.src_tile = 0u, .dst_tile = 4u});
    pack::Packer1.face<pack::DataValid::Clear>(tdma::buffer_descriptor<10>, {.src_face = 3u, .dst_face = 2u});
    pack::Packer1.face_inc<pack::DataValid::Keep>(tdma::buffer_descriptor<11>, {.src_face = 1u, .dst_face = 1u, .dst_tile_inc = tdma::L1TileStep::Step32});
    pack::Packer1.row<pack::DataValid::Clear>(tdma::buffer_descriptor<12>, {.src_row = 15u, .dst_row = 0u, .src_face = 3u, .dst_face = 0u});
    pack::Packer1.row_inc<pack::DataValid::Keep>(tdma::buffer_descriptor<13>, {.src_row = 2u, .dst_row = 4u, .src_face = 1u, .dst_face = 1u});
    pack::Packer1.stride<pack::DataValid::Clear, pack::StrideSrcRowMode::Increment>(
        tdma::buffer_descriptor<14>, {.l1_row = 63u, .l1_tile = 7u, .src_row_mul4 = 63u});
    pack::Packer1.stride_inc<pack::DataValid::Keep, pack::StrideSrcRowMode::Offset>(
        tdma::buffer_descriptor<15>, {.l1_row = 4u, .l1_tile_inc = tdma::StrideTileStep::Step128, .src_row_mul4 = 4u});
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
    pack::Packer0.untilize<pack::DataValid::Clear, tdma::ZCounterReset::None, 1u, 0u>(tdma::buffer_descriptor<0>);
    pack::Packer0.untilize<pack::DataValid::Keep, tdma::ZCounterReset::Both, 2u, 3u>(tdma::buffer_descriptor<16>);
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
// Runtime BufferDescriptorId, indices, and step enums must match TT_PACR* cleanly
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void pack_runtime_tile_inc(
    const tdma::BufferDescriptorId bd, const std::uint32_t src_tile, const std::uint32_t dst_tile)
{
    pack::Packer0.tile_inc<pack::DataValid::Clear>(bd, {.src_tile = src_tile, .dst_tile = 1u});
    pack::Packer1.tile_inc<pack::DataValid::Clear>(bd, {.src_tile = 0u, .dst_tile = dst_tile});
}

extern "C" __attribute__((noinline, used)) void reference_pack_runtime_tile_inc(
    const std::uint32_t bd, const std::uint32_t src_tile, const std::uint32_t dst_tile)
{
    TT_PACR0_TILE_INC(1u, src_tile, bd, 1u);
    TT_PACR1_TILE_INC(dst_tile, 0u, bd, 1u);
}

extern "C" __attribute__((noinline, used)) void pack_runtime_stride_and_untilize(
    const tdma::BufferDescriptorId bd, const std::uint32_t src_row_mul4, const tdma::StrideTileStep step)
{
    pack::Packer0.stride_inc<pack::DataValid::Clear, pack::StrideSrcRowMode::Increment>(
        bd, {.l1_row = 0u, .l1_tile_inc = tdma::StrideTileStep::Step1, .src_row_mul4 = src_row_mul4});
    pack::Packer1.stride_inc<pack::DataValid::Keep, pack::StrideSrcRowMode::Offset>(bd, {.l1_row = 0u, .l1_tile_inc = step, .src_row_mul4 = 0u});
    pack::Packer0.untilize<pack::DataValid::Keep, tdma::ZCounterReset::SrcZ, 1u, 1u>(bd);
}

extern "C" __attribute__((noinline, used)) void reference_pack_runtime_stride_and_untilize(
    const std::uint32_t bd, const std::uint32_t src_row_mul4, const std::uint32_t step)
{
    TT_PACR_STRIDE(src_row_mul4, 1u, 0u, 1u, 0u, bd, 0u, 1u);
    TT_PACR_STRIDE(0u, 0u, step, 1u, 0u, bd, 1u, 0u);
    TT_PACR_UNTILIZE(0u, 1u, 1u, 1u, 0u, bd, 0u);
}

// -----------------------------------------------------------------------------
// RV_PACR: direct whole-tile, counter-indexed whole-tile, and untilize transfers
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void rv_pack_tile(const std::uint32_t tile_addr, const std::uint32_t src_row)
{
    pack::Packer0.rv_pack<pack::DataValid::Clear>(pack::RvTile {
        .l1_addr_16b = tile_addr,
        .src_row     = src_row,
        .src_format  = DataFormat::Float32,
        .dst_format  = DataFormat::Float16_b,
        .tile_size   = tdma::TileSize::Tile32x32,
    });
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
    pack::Packer1.rv_pack_inc<pack::DataValid::Clear>(pack::RvTile {
        .l1_addr_16b = base_addr,
        .src_format  = DataFormat::Float32,
        .dst_format  = DataFormat::Tf32,
        .tile_size   = tdma::TileSize::Face16x16,
        .inc_src     = false,
        .inc_dst     = true,
    });
}

extern "C" __attribute__((noinline, used)) void reference_rv_pack_inc_mode(const std::uint32_t base_addr)
{
    const std::uint32_t word0 = 1u;
    const std::uint32_t word1 = (static_cast<std::uint32_t>(DataFormat::Float32) << 8u) | static_cast<std::uint32_t>(DataFormat::Tf32);
    const std::uint32_t word2 = (1u << 26u) | (1u << 24u) | (1u << 20u) | (base_addr << 2u) | 1u;
    asm volatile("ttrv_pacr %0, %1, %2" : : "r"(word0), "r"(word1), "r"(word2));
}

extern "C" __attribute__((noinline, used)) void rv_pack_untilize(const std::uint32_t base_addr, const std::uint32_t stride)
{
    pack::Packer0.rv_untilize_inc<pack::DataValid::Keep>(pack::RvUntilize {
        .l1_base_addr_16b = base_addr,
        .l1_row_offset    = 0u,
        .src_format       = DataFormat::Float16_b,
        .dst_format       = DataFormat::Float16_b,
        .untilize_stride  = stride,
        .inc_src          = true,
        .inc_dst          = true,
    });
}

extern "C" __attribute__((noinline, used)) void reference_rv_pack_untilize(const std::uint32_t base_addr, const std::uint32_t stride)
{
    const std::uint32_t word0 = 0u;
    const std::uint32_t word1 = (stride << 16u) | (static_cast<std::uint32_t>(DataFormat::Float16_b) << 8u) | static_cast<std::uint32_t>(DataFormat::Float16_b);
    const std::uint32_t word2 = (1u << 26u) | (1u << 25u) | (1u << 24u) | (1u << 23u) | (base_addr << 2u) | 0u;
    asm volatile("ttrv_pacr %0, %1, %2" : : "r"(word0), "r"(word1), "r"(word2));
}

// -----------------------------------------------------------------------------
// MOP Template 1 composition with .operation() and .counters().operation()
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void program_mop_with_pack()
{
    hal::mop::program(hal::mop::loop(
        1u,
        pack::Packer0.counters().operation().reset_src(),
        hal::mop::loop(
            4u,
            pack::Packer0.operation().tile_inc<pack::DataValid::Clear>(tdma::buffer_descriptor<0>, {.src_tile = 1u, .dst_tile = 1u}),
            pack::Packer1.operation().face_inc<pack::DataValid::Clear>(tdma::buffer_descriptor<1>, {.dst_face = 1u})),
        pack::Packer0.operation().untilize<pack::DataValid::Clear, tdma::ZCounterReset::DstZ>(tdma::buffer_descriptor<0>)));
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
    pack::Packer1.face_inc<pack::DataValid::Keep>(
        tdma::buffer_descriptor<0>, {.src_face = 3u, .dst_face = 3u, .src_tile_inc = tdma::RegTileStep::Step4, .dst_tile_inc = tdma::L1TileStep::Step64});
    pack::Packer0.row<pack::DataValid::Clear>(tdma::buffer_descriptor<1>, {.src_row = 15u, .dst_row = 15u, .src_face = 3u, .dst_face = 3u});
    pack::Packer1.stride<pack::DataValid::Keep, pack::StrideSrcRowMode::Increment>(
        tdma::buffer_descriptor<2>, {.l1_row = 63u, .l1_tile = 7u, .src_row_mul4 = 63u});
    pack::Packer0.rv_untilize<pack::DataValid::Clear>(pack::RvUntilize {
        .l1_base_addr_16b = tdma::L1_ADDR_16B_MAX,
        .l1_row_offset    = tdma::RV_L1_ROW_OFFSET_MAX,
        .src_row          = tdma::RV_REG_ROW_MAX,
        .src_format       = DataFormat::Float32,
        .dst_format       = DataFormat::MxFp4,
        .untilize_stride  = tdma::RV_STRIDE_MAX,
    });
}

// ASSERT-LABEL: <checked_runtime_tile>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_runtime_tile(const tdma::BufferDescriptorId bd, const std::uint32_t dst_tile)
{
    pack::Packer0.tile<pack::DataValid::Clear>(bd, {.dst_tile = dst_tile});
}

// ASSERT-LABEL: <checked_runtime_rv_pack>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_runtime_rv_pack(const std::uint32_t src_row)
{
    pack::Packer0.rv_pack<pack::DataValid::Keep>(pack::RvTile {.src_row = src_row});
}
