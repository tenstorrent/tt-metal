// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_objdump} -h %t/codegen.o | FileCheck %s --check-prefix=NO_RODATA
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
//
// NO_RODATA-NOT: .rodata
// clang-format on

// Compare each hal::unpack transfer function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

//--- common.h
#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "hal/mop.h"
#include "hal/tdma.h"
#include "hal/unpack.h"

//--- codegen.cpp
#include "common.h"

namespace tdma = hal::tdma;
namespace unp  = hal::unpack;

// -----------------------------------------------------------------------------
// Compile-time constants: all 4 routes x (tile, tile_inc, face, face_inc, row, row_inc, stride, stride_inc)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void unpack_constants_srca_srcb()
{
    unp::SrcA.tile<unp::DataValid::Set>(tdma::buffer_descriptor<0>, {.src_tile = 5u, .dst_tile = 12u});
    unp::SrcA.tile_inc<unp::DataValid::Keep>(tdma::buffer_descriptor<1>, {.src_tile = 1u, .dst_tile = 2u});
    unp::SrcA.face<unp::DataValid::Keep>(
        tdma::buffer_descriptor<2>, {.src_face = 2u, .dst_face = 1u, .src_tile_inc = unp::SrcTileStep::Step4, .dst_tile_inc = unp::DstTileStep::Step2});
    unp::SrcA.face_inc<unp::DataValid::Set>(
        tdma::buffer_descriptor<3>, {.src_face = 1u, .dst_face = 0u, .src_tile_inc = unp::SrcTileStep::Step1, .dst_tile_inc = unp::DstTileStep::Step0});
    unp::SrcA.row<unp::DataValid::Keep>(
        tdma::buffer_descriptor<4>,
        {.src_row = 7u, .dst_row = 3u, .src_face = 1u, .dst_face = 2u, .src_tile_inc = unp::SrcTileStep::Step8, .dst_tile_inc = unp::DstTileStep::Step1});
    unp::SrcA.row_inc<unp::DataValid::Set>(
        tdma::buffer_descriptor<5>,
        {.src_row = 1u, .dst_row = 1u, .src_face = 0u, .dst_face = 0u, .src_tile_inc = unp::SrcTileStep::Step64, .dst_tile_inc = unp::DstTileStep::Step4});
    unp::SrcA.stride<unp::DataValid::Keep, 3u>(tdma::buffer_descriptor<6>, {.l1_row = 16u, .l1_tile = 5u, .dst_row_inc = 8u});
    unp::SrcA.stride_inc<unp::DataValid::Set, 1u>(tdma::buffer_descriptor<7>, {.l1_row = 0u, .l1_tile_inc = unp::StrideTileStep::Step16, .dst_row_inc = 0u});

    unp::SrcB.tile<unp::DataValid::Keep>(tdma::buffer_descriptor<8>, {.src_tile = 255u, .dst_tile = 511u});
    unp::SrcB.tile_inc<unp::DataValid::Set>(tdma::buffer_descriptor<9>, {.src_tile = 4u, .dst_tile = 0u});
    unp::SrcB.face<unp::DataValid::Set>(tdma::buffer_descriptor<10>, {.src_face = 3u, .dst_face = 2u});
    unp::SrcB.face_inc<unp::DataValid::Keep>(tdma::buffer_descriptor<11>, {.src_face = 1u, .dst_face = 1u, .src_tile_inc = unp::SrcTileStep::Step32});
    unp::SrcB.row<unp::DataValid::Set>(tdma::buffer_descriptor<12>, {.src_row = 15u, .dst_row = 0u, .src_face = 3u, .dst_face = 0u});
    unp::SrcB.row_inc<unp::DataValid::Keep>(tdma::buffer_descriptor<13>, {.src_row = 2u, .dst_row = 4u, .src_face = 1u, .dst_face = 1u});
    unp::SrcB.stride<unp::DataValid::Set, 7u>(tdma::buffer_descriptor<14>, {.l1_row = 63u, .l1_tile = 7u, .dst_row_inc = 15u});
    unp::SrcB.stride_inc<unp::DataValid::Keep, 0u>(tdma::buffer_descriptor<15>, {.l1_row = 4u, .l1_tile_inc = unp::StrideTileStep::Step128, .dst_row_inc = 4u});
}

extern "C" __attribute__((noinline, used)) void reference_unpack_constants_srca_srcb()
{
    TTI_UNPACR0_TILE(12u, 5u, 0u, 1u);
    TTI_UNPACR0_TILE_INC(2u, 1u, 1u, 0u);
    TTI_UNPACR0_FACE(1u, 2u, 2u, 3u, 2u, 0u);
    TTI_UNPACR0_FACE_INC(0u, 1u, 0u, 1u, 3u, 1u);
    TTI_UNPACR0_ROW(3u, 7u, 2u, 1u, 1u, 4u, 4u, 0u);
    TTI_UNPACR0_ROW_INC(1u, 1u, 0u, 0u, 3u, 7u, 5u, 1u);
    TTI_UNPACR0_STRIDE(8u, 5u, 0u, 3u, 16u, 6u, 0u);
    TTI_UNPACR0_STRIDE(0u, 4u, 1u, 1u, 0u, 7u, 1u);

    TTI_UNPACR1_TILE(511u, 255u, 8u, 0u);
    TTI_UNPACR1_TILE_INC(0u, 4u, 9u, 1u);
    TTI_UNPACR1_FACE(2u, 3u, 0u, 0u, 10u, 1u);
    TTI_UNPACR1_FACE_INC(1u, 1u, 0u, 6u, 11u, 0u);
    TTI_UNPACR1_ROW(0u, 15u, 0u, 3u, 0u, 0u, 12u, 1u);
    TTI_UNPACR1_ROW_INC(4u, 2u, 1u, 1u, 0u, 0u, 13u, 0u);
    TTI_UNPACR1_STRIDE(15u, 7u, 0u, 7u, 63u, 14u, 1u);
    TTI_UNPACR1_STRIDE(4u, 7u, 1u, 0u, 4u, 15u, 0u);
}

extern "C" __attribute__((noinline, used)) void unpack_constants_srcs_dest()
{
    unp::SrcS.tile<unp::DataValid::Set>(tdma::buffer_descriptor<16>, {.src_tile = 2u, .dst_tile = 1u});
    unp::SrcS.tile_inc<unp::DataValid::Set>(tdma::buffer_descriptor<17>, {.src_tile = 1u, .dst_tile = 0u});
    unp::SrcS.face<unp::DataValid::Keep>(tdma::buffer_descriptor<18>, {.src_face = 1u, .dst_face = 0u});
    unp::SrcS.face_inc<unp::DataValid::Set>(tdma::buffer_descriptor<19>, {.src_face = 2u, .dst_face = 3u, .src_tile_inc = unp::SrcTileStep::Step2});
    unp::SrcS.row<unp::DataValid::Keep>(tdma::buffer_descriptor<20>, {.src_row = 3u, .dst_row = 2u, .src_face = 0u, .dst_face = 1u});
    unp::SrcS.row_inc<unp::DataValid::Set>(tdma::buffer_descriptor<21>, {.src_row = 4u, .dst_row = 5u, .src_face = 2u, .dst_face = 3u});
    unp::SrcS.stride<unp::DataValid::Keep, 2u>(tdma::buffer_descriptor<22>, {.l1_row = 8u, .l1_tile = 1u, .dst_row_inc = 2u});
    unp::SrcS.stride_inc<unp::DataValid::Set, 4u>(tdma::buffer_descriptor<23>, {.l1_row = 0u, .l1_tile_inc = unp::StrideTileStep::Step2, .dst_row_inc = 0u});

    unp::Dest.tile<unp::DataValid::Keep>(tdma::buffer_descriptor<24>, {.src_tile = 3u, .dst_tile = 7u});
    unp::Dest.tile_inc<unp::DataValid::Keep>(tdma::buffer_descriptor<25>, {.src_tile = 1u, .dst_tile = 1u});
    unp::Dest.face<unp::DataValid::Keep>(tdma::buffer_descriptor<26>, {.src_face = 2u, .dst_face = 2u});
    unp::Dest.face_inc<unp::DataValid::Set>(tdma::buffer_descriptor<27>, {.src_face = 1u, .dst_face = 1u, .dst_tile_inc = unp::DstTileStep::Step1});
    unp::Dest.row<unp::DataValid::Keep>(tdma::buffer_descriptor<28>, {.src_row = 0u, .dst_row = 0u, .src_face = 1u, .dst_face = 1u});
    unp::Dest.row_inc<unp::DataValid::Set>(tdma::buffer_descriptor<29>, {.src_row = 8u, .dst_row = 8u, .src_face = 0u, .dst_face = 0u});
    unp::Dest.stride<unp::DataValid::Keep, 5u>(tdma::buffer_descriptor<30>, {.l1_row = 32u, .l1_tile = 3u, .dst_row_inc = 8u});
    unp::Dest.stride_inc<unp::DataValid::Set, 6u>(tdma::buffer_descriptor<31>, {.l1_row = 1u, .l1_tile_inc = unp::StrideTileStep::Step4, .dst_row_inc = 0u});
}

extern "C" __attribute__((noinline, used)) void reference_unpack_constants_srcs_dest()
{
    TTI_UNPACR2_TILE(1u, 2u, 16u, 1u);
    TTI_UNPACR2_TILE_INC(0u, 1u, 17u, 1u);
    TTI_UNPACR2_FACE(0u, 1u, 0u, 0u, 18u, 0u);
    TTI_UNPACR2_FACE_INC(3u, 2u, 0u, 2u, 19u, 1u);
    TTI_UNPACR2_ROW(2u, 3u, 1u, 0u, 0u, 0u, 20u, 0u);
    TTI_UNPACR2_ROW_INC(5u, 4u, 3u, 2u, 0u, 0u, 21u, 1u);
    TTI_UNPACR2_STRIDE(2u, 1u, 0u, 2u, 8u, 22u, 0u);
    TTI_UNPACR2_STRIDE(0u, 1u, 1u, 4u, 0u, 23u, 1u);

    TTI_UNPACR_DEST_TILE(7u, 3u, 24u, 0u);
    TTI_UNPACR_DEST_TILE_INC(1u, 1u, 25u, 0u);
    TTI_UNPACR_DEST_FACE(2u, 2u, 0u, 0u, 26u, 0u);
    TTI_UNPACR_DEST_FACE_INC(1u, 1u, 1u, 0u, 27u, 1u);
    TTI_UNPACR_DEST_ROW(0u, 0u, 1u, 1u, 0u, 0u, 28u, 0u);
    TTI_UNPACR_DEST_ROW_INC(8u, 8u, 0u, 0u, 0u, 0u, 29u, 1u);
    TTI_UNPACR_DEST_STRIDE(8u, 3u, 0u, 5u, 32u, 30u, 0u);
    TTI_UNPACR_DEST_STRIDE(0u, 2u, 1u, 6u, 1u, 31u, 1u);
}

// -----------------------------------------------------------------------------
// Special ops: UNPACR_TILIZE, UNPACR_TILE_MISC (metadata + row broadcast), UNPACR_NOP
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void unpack_special_ops()
{
    unp::SrcA.tilize<unp::DataValid::Set, unp::TilizeReset::None, 1u, 0u>(tdma::buffer_descriptor<0>);
    unp::SrcB.tilize<unp::DataValid::Set, unp::TilizeReset::SrcZ, 0u, 0u>(tdma::buffer_descriptor<1>);
    unp::Dest.tilize<unp::DataValid::Keep, unp::TilizeReset::Both, 2u, 3u>(tdma::buffer_descriptor<2>);

    unp::SrcBMetadata.tile<unp::DataValid::Keep>(tdma::buffer_descriptor<3>, {.src_tile = 9u, .dst_tile = 2u});
    unp::SrcBMetadata.tile_inc<unp::DataValid::Set>(tdma::buffer_descriptor<4>, {.src_tile = 1u, .dst_tile = 1u});

    unp::SrcA.row_broadcast<unp::DataValid::Set>(tdma::buffer_descriptor<5>, {.src_tile = 4u, .dst_tile = 1u, .src_face = 2u, .src_row = 9u});
    unp::SrcB.row_broadcast_inc<unp::DataValid::Set>(tdma::buffer_descriptor<6>, {.src_tile = 1u, .dst_tile = 0u, .src_face = 3u, .src_row = 15u});
    unp::SrcS.row_broadcast<unp::DataValid::Keep>(tdma::buffer_descriptor<7>, {.src_tile = 31u, .dst_tile = 3u, .src_face = 0u, .src_row = 5u});
    unp::Dest.row_broadcast_inc<unp::DataValid::Keep>(tdma::buffer_descriptor<8>, {.src_tile = 2u, .dst_tile = 1u, .src_face = 1u, .src_row = 12u});

    unp::SrcA.clear<unp::DataValid::Keep, unp::ClearValue::NegativeInfinity, unp::BankScope::Current, unp::BankWait::UnpackerBank>();
    unp::SrcB.clear<unp::DataValid::Set>();
    unp::SrcB.clear<unp::DataValid::Keep, unp::ClearValue::Zero, unp::BankScope::All, unp::BankWait::FpuBank>();
    unp::SrcA.set_dvalid();
    unp::SrcB.set_dvalid<unp::BankWait::UnpackerBank>();
}

extern "C" __attribute__((noinline, used)) void reference_unpack_special_ops()
{
    TTI_UNPACR_TILIZE(0u, 0u, 0u, 1u, ckernel::p_unpacr::UNP_A, 0u, 1u);
    TTI_UNPACR_TILIZE(0u, 1u, 0u, 0u, ckernel::p_unpacr::UNP_B, 1u, 1u);
    TTI_UNPACR_TILIZE(0u, 3u, 3u, 2u, ckernel::p_unpacr::UNP_DEST, 2u, 0u);

    TTI_UNPACR_TILE_MISC(0u, 0u, 0u, 2u, 9u, 3u, 0u);
    TTI_UNPACR_TILE_MISC(0u, 0u, 1u, 1u, 1u, 4u, 1u);

    TTI_UNPACR_TILE_MISC(3u, (9u << 2u) | 2u, 0u, 1u, 4u, 5u, 1u);
    TTI_UNPACR_TILE_MISC(4u, (15u << 2u) | 3u, 1u, 0u, 1u, 6u, 1u);
    TTI_UNPACR_TILE_MISC(5u, (5u << 2u) | 0u, 0u, 3u, 31u, 7u, 0u);
    TTI_UNPACR_TILE_MISC(6u, (12u << 2u) | 1u, 1u, 1u, 2u, 8u, 0u);

    TTI_UNPACR_NOP(ckernel::p_unpacr::UNP_A, 0u, ckernel::p_unpacr::UNP_STALL_UNP_WR, 0u, ckernel::p_unpacr::UNP_CLRSRC_NEGINF, ckernel::p_unpacr::UNP_CLRSRC);
    TTI_UNPACR_NOP(ckernel::p_unpacr::UNP_B, 1u, 0u, 0u, ckernel::p_unpacr::UNP_CLRSRC_ZERO, ckernel::p_unpacr::UNP_CLRSRC);
    TTI_UNPACR_NOP(ckernel::p_unpacr::UNP_B, 0u, 0u, 1u, ckernel::p_unpacr::UNP_CLRSRC_ZERO, ckernel::p_unpacr::UNP_CLRSRC);
    TTI_UNPACR_NOP(ckernel::p_unpacr::UNP_A, 0u, 0u, 0u, 0u, ckernel::p_unpacr::UNP_SET_DVALID);
    TTI_UNPACR_NOP(ckernel::p_unpacr::UNP_B, 0u, ckernel::p_unpacr::UNP_STALL_UNP_WR, 0u, 0u, ckernel::p_unpacr::UNP_SET_DVALID);
}

// -----------------------------------------------------------------------------
// Runtime BufferDescriptorId, indices, and step enums must match TT_UNPACR* cleanly
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void unpack_runtime_tile_inc(
    const tdma::BufferDescriptorId bd, const std::uint32_t dst_tile, const std::uint32_t src_tile)
{
    unp::SrcA.tile_inc<unp::DataValid::Set>(bd, {.src_tile = 1u, .dst_tile = dst_tile});
    unp::SrcB.tile_inc<unp::DataValid::Set>(bd, {.src_tile = src_tile, .dst_tile = 0u});
}

extern "C" __attribute__((noinline, used)) void reference_unpack_runtime_tile_inc(
    const std::uint32_t bd, const std::uint32_t dst_tile, const std::uint32_t src_tile)
{
    TT_UNPACR0_TILE_INC(dst_tile, 1u, bd, 1u);
    TT_UNPACR1_TILE_INC(0u, src_tile, bd, 1u);
}

extern "C" __attribute__((noinline, used)) void unpack_runtime_stride_inc(
    const tdma::BufferDescriptorId bd, const std::uint32_t row_inc, const unp::StrideTileStep step)
{
    unp::SrcA.stride_inc<unp::DataValid::Set, 1u>(bd, {.l1_row = 0u, .l1_tile_inc = unp::StrideTileStep::Step1, .dst_row_inc = row_inc});
    unp::SrcB.stride_inc<unp::DataValid::Set, 0u>(bd, {.l1_row = 0u, .l1_tile_inc = step, .dst_row_inc = 0u});
}

extern "C" __attribute__((noinline, used)) void reference_unpack_runtime_stride_inc(
    const std::uint32_t bd, const std::uint32_t row_inc, const std::uint32_t step)
{
    TT_UNPACR0_STRIDE(row_inc, 0u, 1u, 1u, 0u, bd, 1u);
    TT_UNPACR1_STRIDE(0u, step, 1u, 0u, 0u, bd, 1u);
}

extern "C" __attribute__((noinline, used)) void unpack_runtime_tilize(const tdma::BufferDescriptorId bd)
{
    unp::Dest.tilize<unp::DataValid::Keep, unp::TilizeReset::None, 1u, 1u>(bd);
}

extern "C" __attribute__((noinline, used)) void reference_unpack_runtime_tilize(const std::uint32_t bd)
{
    TT_UNPACR_TILIZE(0u, 0u, 1u, 1u, ckernel::p_unpacr::UNP_DEST, bd, 0u);
}

// -----------------------------------------------------------------------------
// MOP Template 1 composition with .operation() encoders
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void program_mop_with_unpack()
{
    hal::mop::program(hal::mop::loop(
        1u,
        unp::SrcB.operation().clear<unp::DataValid::Set>(),
        hal::mop::loop(
            4u,
            unp::SrcA.operation().tile_inc<unp::DataValid::Set>(tdma::buffer_descriptor<0>, {.src_tile = 1u}),
            unp::SrcB.operation().face_inc<unp::DataValid::Set>(tdma::buffer_descriptor<1>, {.src_face = 1u})),
        unp::SrcA.operation().tilize<unp::DataValid::Set, unp::TilizeReset::SrcZ>(tdma::buffer_descriptor<0>)));
}

extern "C" __attribute__((noinline, used)) void reference_program_mop_with_unpack()
{
    constexpr std::uint32_t start_op =
        TT_OP_UNPACR_NOP(ckernel::p_unpacr::UNP_B, 1u, 0u, 0u, ckernel::p_unpacr::UNP_CLRSRC_ZERO, ckernel::p_unpacr::UNP_CLRSRC);
    constexpr std::uint32_t op0 = TT_OP_UNPACR0_TILE_INC(0u, 1u, 0u, 1u);
    constexpr std::uint32_t op1 = TT_OP_UNPACR1_FACE_INC(0u, 1u, 0u, 0u, 1u, 1u);
    constexpr std::uint32_t end = TT_OP_UNPACR_TILIZE(0u, 1u, 0u, 0u, ckernel::p_unpacr::UNP_A, 0u, 1u);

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

namespace tdma = hal::tdma;
namespace unp  = hal::unpack;

// ASSERT-LABEL: <assert_valid_constants>:
// ASSERT-NOT: ebreak
// ASSERT: ret
extern "C" __attribute__((noinline, used)) void assert_valid_constants()
{
    unp::SrcA.tile<unp::DataValid::Set>(tdma::buffer_descriptor<31>, {.src_tile = 255u, .dst_tile = 511u});
    unp::SrcB.face_inc<unp::DataValid::Keep>(
        tdma::buffer_descriptor<0>, {.src_face = 3u, .dst_face = 3u, .src_tile_inc = unp::SrcTileStep::Step64, .dst_tile_inc = unp::DstTileStep::Step4});
    unp::SrcS.row<unp::DataValid::Set>(tdma::buffer_descriptor<1>, {.src_row = 15u, .dst_row = 15u, .src_face = 3u, .dst_face = 3u});
    unp::Dest.stride<unp::DataValid::Keep, 7u>(tdma::buffer_descriptor<2>, {.l1_row = 63u, .l1_tile = 7u, .dst_row_inc = 15u});
    unp::SrcA.row_broadcast<unp::DataValid::Set>(tdma::buffer_descriptor<3>, {.src_tile = 31u, .dst_tile = 3u, .src_face = 3u, .src_row = 15u});
    unp::SrcBMetadata.tile<unp::DataValid::Keep>(tdma::buffer_descriptor<4>, {.src_tile = 31u, .dst_tile = 3u});
}

// ASSERT-LABEL: <checked_runtime_tile>:
// ASSERT: {{ebreak|unimp|0000}}
extern "C" __attribute__((noinline, used)) void checked_runtime_tile(const tdma::BufferDescriptorId bd, const std::uint32_t src_tile)
{
    unp::SrcA.tile<unp::DataValid::Set>(bd, {.src_tile = src_tile});
}

// ASSERT-LABEL: <checked_runtime_bcast>:
// ASSERT: {{ebreak|unimp|0000}}
extern "C" __attribute__((noinline, used)) void checked_runtime_bcast(const std::uint32_t src_tile)
{
    unp::SrcB.row_broadcast<unp::DataValid::Set>(tdma::buffer_descriptor<0>, {.src_tile = src_tile});
}
