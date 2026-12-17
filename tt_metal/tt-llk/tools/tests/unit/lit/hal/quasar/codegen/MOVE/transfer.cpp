// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_objdump} -h %t/codegen.o | FileCheck %s --check-prefix=NO_RODATA
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
//
// NO_RODATA-NOT: .rodata
// clang-format on

// Compare each hal::move function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

//--- common.h
#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "hal/mop.h"
#include "hal/move.h"
#include "hal/replay.h"
#include "hal/rwc.h"

//--- codegen.cpp
#include "common.h"

namespace mv  = hal::move;
namespace rwc = hal::rwc;

// -----------------------------------------------------------------------------
// Layer 1: Compile-time NTTP transfers across all 5 normal routes + 2 debug routes
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void single_transfers()
{
    mv::transfer<mv::Transfer<mv::SrcA, mv::Dest> {.from = {3u}, .to = {12u}, .rows = mv::rows::One, .address_modifier = rwc::addr_mod<0>}>();
    mv::transfer<mv::Transfer<mv::SrcA, mv::Dest> {
        .from             = {4u},
        .to               = {mv::face(2u), mv::DestAccess::Low32},
        .rows             = mv::rows::Four,
        .address_modifier = rwc::addr_mod<1>,
    }>();
    mv::transfer<mv::Transfer<mv::SrcA, mv::Dest> {
        .from             = {mv::face(1u)},
        .to               = {64u, mv::DestAccess::Normal32},
        .rows             = mv::rows::Eight,
        .address_modifier = rwc::addr_mod<2>,
    }>();

    mv::transfer<mv::Transfer<mv::SrcB, mv::Dest> {
        .from = {5u}, .to = {7u}, .rows = mv::rows::One, .address_modifier = rwc::addr_mod<3>, .options = {.broadcast = mv::Broadcast::Column0}}>();
    mv::transfer<mv::Transfer<mv::SrcB, mv::Dest> {
        .from             = {3u},
        .to               = {12u, mv::DestAccess::Low32},
        .rows             = mv::rows::Four,
        .address_modifier = rwc::addr_mod<4>,
        .options          = {.broadcast = mv::Broadcast::Row},
    }>();
    mv::transfer<mv::Transfer<mv::SrcB, mv::Dest> {
        .from             = {17u},
        .to               = {mv::face(1u)},
        .rows             = mv::rows::Eight,
        .address_modifier = rwc::addr_mod<5>,
        .options          = {.broadcast = mv::Broadcast::Scalar},
    }>();

    mv::transfer<mv::Transfer<mv::Dest, mv::SrcA> {
        .from             = {24u, mv::DestAccess::Low32},
        .to               = {8u},
        .rows             = mv::rows::Eight,
        .address_modifier = rwc::addr_mod<6>,
    }>();

    mv::transfer<mv::Transfer<mv::Dest, mv::SrcB> {
        .from = {0u}, .to = {0u}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<1>, .options = {.transpose = true}}>();
    mv::transfer<mv::Transfer<mv::Dest, mv::SrcB> {
        .from             = {8u, mv::DestAccess::Low32},
        .to               = {8u},
        .rows             = mv::rows::Eight,
        .address_modifier = rwc::addr_mod<0>,
        .options          = {.transpose = true},
    }>();

    mv::transfer<mv::Transfer<mv::SrcB, mv::SrcA> {
        .from = {mv::face(2u)}, .to = {mv::face(1u)}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<7>}>();

    mv::debug::transfer<mv::Transfer<mv::SrcA, mv::Dest> {.from = {0u}, .to = {0u}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<0>}>();
    mv::debug::transfer<mv::Transfer<mv::SrcB, mv::Dest> {
        .from             = {1u},
        .to               = {8u, mv::DestAccess::Low32},
        .rows             = mv::rows::Eight,
        .address_modifier = rwc::addr_mod<2>,
        .options          = {.broadcast = mv::Broadcast::Scalar},
    }>();
}

extern "C" __attribute__((noinline, used)) void reference_single_transfers()
{
    TTI_MOVA2D(0u, 3u, 0u, ckernel::p_mov_src_to_dest::MOV_1_ROW, 12u);
    TTI_MOVA2D(1u, 4u, 1u, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 32u);
    TTI_MOVA2D(0u, 16u, 2u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 64u);

    TTI_MOVB2D(0u, 5u, 3u, ckernel::p_mov_src_to_dest::MOV_1_ROW, ckernel::p_movb2d::BCAST_ON, 7u);
    TTI_MOVB2D(1u, 3u, 4u, ckernel::p_mov_src_to_dest::MOV_4_ROWS, ckernel::p_movb2d::BCAST_OFF, 12u | 1u);
    TTI_MOVB2D(0u, 17u, 5u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_ON, 16u | 1u);

    TTI_MOVD2A(1u, 8u, 6u, ckernel::p_movd2a::MOV_8_ROWS, 24u);

    TTI_MOVD2B(0u, 0u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 0u);
    TTI_MOVD2B(1u, 8u, 0u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 8u);

    TTI_MOVB2A(16u, 7u, ckernel::p_movb2a::MOV_8_ROWS, 32u);

    TTI_MOVDBGA2D(0u, 0u, 0u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 0u);
    TTI_MOVDBGB2D(1u, 1u, 2u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_ON, 8u | 1u);
}

// -----------------------------------------------------------------------------
// Layer 1: Runtime transfers across all routes (exact TT_* parity, zero branches)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void runtime_mova2d(const std::uint32_t src_row, const std::uint32_t dst_row)
{
    mv::transfer(mv::Transfer<mv::SrcA, mv::Dest> {.from = {src_row}, .to = {16u}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<0>});
    mv::transfer(mv::Transfer<mv::SrcA, mv::Dest> {.from = {8u}, .to = {dst_row}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<0>});
}

extern "C" __attribute__((noinline, used)) void reference_runtime_mova2d(const std::uint32_t src_row, const std::uint32_t dst_row)
{
    TT_MOVA2D(0u, src_row, 0u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 16u);
    TT_MOVA2D(0u, 8u, 0u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, dst_row);
}

extern "C" __attribute__((noinline, used)) void runtime_movb2d(const std::uint32_t src_row, const std::uint32_t dst_row)
{
    mv::transfer(mv::Transfer<mv::SrcB, mv::Dest> {
        .from = {src_row}, .to = {dst_row}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<1>, .options = {.broadcast = mv::Broadcast::Row}});
}

extern "C" __attribute__((noinline, used)) void reference_runtime_movb2d(const std::uint32_t src_row, const std::uint32_t dst_row)
{
    TT_MOVB2D(0u, src_row, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_OFF, dst_row | 1u);
}

extern "C" __attribute__((noinline, used)) void runtime_movd2a(const std::uint32_t from_dest, const std::uint32_t to_srca)
{
    mv::transfer(mv::Transfer<mv::Dest, mv::SrcA> {.from = {from_dest}, .to = {8u}, .rows = mv::rows::Four, .address_modifier = rwc::addr_mod<2>});
    mv::transfer(mv::Transfer<mv::Dest, mv::SrcA> {.from = {16u}, .to = {to_srca}, .rows = mv::rows::Four, .address_modifier = rwc::addr_mod<2>});
}

extern "C" __attribute__((noinline, used)) void reference_runtime_movd2a(const std::uint32_t from_dest, const std::uint32_t to_srca)
{
    TT_MOVD2A(0u, 8u, 2u, ckernel::p_movd2a::MOV_4_ROWS, from_dest);
    TT_MOVD2A(0u, to_srca, 2u, ckernel::p_movd2a::MOV_4_ROWS, 16u);
}

extern "C" __attribute__((noinline, used)) void runtime_movd2b(const std::uint32_t from_dest, const std::uint32_t to_srcb)
{
    mv::transfer(mv::Transfer<mv::Dest, mv::SrcB> {
        .from = {from_dest}, .to = {0u}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<3>, .options = {.transpose = true}});
    mv::transfer(mv::Transfer<mv::Dest, mv::SrcB> {
        .from = {16u}, .to = {to_srcb}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<3>, .options = {.transpose = true}});
}

extern "C" __attribute__((noinline, used)) void reference_runtime_movd2b(const std::uint32_t from_dest, const std::uint32_t to_srcb)
{
    TT_MOVD2B(0u, 0u, 3u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, from_dest);
    TT_MOVD2B(0u, to_srcb, 3u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 16u);
}

extern "C" __attribute__((noinline, used)) void runtime_movb2a(const std::uint32_t from_srcb, const std::uint32_t to_srca)
{
    mv::transfer(mv::Transfer<mv::SrcB, mv::SrcA> {.from = {from_srcb}, .to = {0u}, .rows = mv::rows::One, .address_modifier = rwc::addr_mod<4>});
    mv::transfer(mv::Transfer<mv::SrcB, mv::SrcA> {.from = {16u}, .to = {to_srca}, .rows = mv::rows::One, .address_modifier = rwc::addr_mod<4>});
}

extern "C" __attribute__((noinline, used)) void reference_runtime_movb2a(const std::uint32_t from_srcb, const std::uint32_t to_srca)
{
    TT_MOVB2A(0u, 4u, ckernel::p_movb2a::MOV_1_ROW, from_srcb);
    TT_MOVB2A(to_srca, 4u, ckernel::p_movb2a::MOV_1_ROW, 16u);
}

extern "C" __attribute__((noinline, used)) void runtime_debug_mova2d(const std::uint32_t src_row, const std::uint32_t dst_row)
{
    mv::debug::transfer(mv::Transfer<mv::SrcA, mv::Dest> {.from = {src_row}, .to = {0u}, .rows = mv::rows::Four, .address_modifier = rwc::addr_mod<5>});
    mv::debug::transfer(mv::Transfer<mv::SrcA, mv::Dest> {.from = {0u}, .to = {dst_row}, .rows = mv::rows::Four, .address_modifier = rwc::addr_mod<5>});
}

extern "C" __attribute__((noinline, used)) void reference_runtime_debug_mova2d(const std::uint32_t src_row, const std::uint32_t dst_row)
{
    TT_MOVDBGA2D(0u, src_row, 5u, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0u);
    TT_MOVDBGA2D(0u, 0u, 5u, ckernel::p_mov_src_to_dest::MOV_4_ROWS, dst_row);
}

// -----------------------------------------------------------------------------
// Layer 2: Greedy Span decomposition (12, 13, 17, misaligned-17, relative_row)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void greedy_spans()
{
    // 12 rows -> 8 + 4
    mv::transfer<mv::Span<mv::SrcA, mv::Dest> {
        .from = {0u}, .to = {0u}, .rows = mv::RowCount {12u}, .address_modifier = rwc::addr_mod<1>, .final_address_modifier = rwc::addr_mod<0>}>();

    // 13 rows -> 8 + 4 + 1
    mv::transfer<mv::Span<mv::SrcA, mv::Dest> {
        .from = {0u}, .to = {16u}, .rows = mv::RowCount {13u}, .address_modifier = rwc::addr_mod<1>, .final_address_modifier = rwc::addr_mod<2>}>();

    // 17 rows -> 8 + 8 + 1
    mv::transfer<mv::Span<mv::SrcA, mv::Dest> {
        .from = {0u}, .to = {32u}, .rows = mv::RowCount {17u}, .address_modifier = rwc::addr_mod<1>, .final_address_modifier = rwc::addr_mod<3>}>();

    // 16 rows starting at row 4 -> 4 + 8 + 4
    mv::transfer<mv::Span<mv::SrcA, mv::Dest> {
        .from = {4u}, .to = {4u}, .rows = mv::rows::Face, .address_modifier = rwc::addr_mod<1>, .final_address_modifier = rwc::addr_mod<0>}>();

    // 17-row misaligned phase (from=1, to=0) -> 17 single-row moves (no artificial 16-op cap)
    mv::transfer<mv::Span<mv::SrcA, mv::Dest> {
        .from = {1u}, .to = {0u}, .rows = mv::RowCount {17u}, .address_modifier = rwc::addr_mod<1>, .final_address_modifier = rwc::addr_mod<4>}>();

    // Single-instruction span uses final_address_modifier (not address_modifier).
    mv::transfer<mv::Span<mv::SrcA, mv::Dest> {
        .from = {0u}, .to = {0u}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<1>, .final_address_modifier = rwc::addr_mod<7>}>();

    // Relative-row span crossing Dest row 0 (1016 -> 0).
    mv::transfer<mv::Span<mv::SrcA, mv::Dest> {
        .from                   = {0u},
        .to                     = {mv::relative_row<-8>()},
        .rows                   = mv::rows::Face,
        .address_modifier       = rwc::addr_mod<1>,
        .final_address_modifier = rwc::addr_mod<0>,
    }>();

    // Mutating address_modifier after initialization propagates to unset final_address_modifier.
    constexpr auto mutated = []
    {
        mv::Span<mv::SrcA, mv::Dest> s {.from = {0u}, .to = {0u}, .rows = mv::rows::Face, .address_modifier = rwc::addr_mod<1>};
        s.address_modifier = rwc::addr_mod<6>;
        return s;
    }();
    mv::transfer<mutated>();
}

extern "C" __attribute__((noinline, used)) void reference_greedy_spans()
{
    // 12 -> 8 + 4
    TTI_MOVA2D(0u, 0u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 0u);
    TTI_MOVA2D(0u, 8u, 0u, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 8u);

    // 13 -> 8 + 4 + 1
    TTI_MOVA2D(0u, 0u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 16u);
    TTI_MOVA2D(0u, 8u, 1u, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 24u);
    TTI_MOVA2D(0u, 12u, 2u, ckernel::p_mov_src_to_dest::MOV_1_ROW, 28u);

    // 17 -> 8 + 8 + 1
    TTI_MOVA2D(0u, 0u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 32u);
    TTI_MOVA2D(0u, 8u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 40u);
    TTI_MOVA2D(0u, 16u, 3u, ckernel::p_mov_src_to_dest::MOV_1_ROW, 48u);

    // 16 @ row 4 -> 4 + 8 + 4
    TTI_MOVA2D(0u, 4u, 1u, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 4u);
    TTI_MOVA2D(0u, 8u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 8u);
    TTI_MOVA2D(0u, 16u, 0u, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 16u);

    // 17 misaligned (from=1, to=0) -> 17x 1-row
    for (std::uint32_t i = 0u; i < 16u; ++i)
    {
        TTI_MOVA2D(0u, 1u + i, 1u, ckernel::p_mov_src_to_dest::MOV_1_ROW, i);
    }
    TTI_MOVA2D(0u, 17u, 4u, ckernel::p_mov_src_to_dest::MOV_1_ROW, 16u);

    // 1-op span uses final_address_modifier (7)
    TTI_MOVA2D(0u, 0u, 7u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 0u);

    // relative_row<-8>() -> 1016, 0
    TTI_MOVA2D(0u, 0u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 1016u);
    TTI_MOVA2D(0u, 8u, 0u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 0u);

    // mutated address_modifier (6) applies to both intermediate and final
    TTI_MOVA2D(0u, 0u, 6u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 0u);
    TTI_MOVA2D(0u, 8u, 6u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 8u);
}

// -----------------------------------------------------------------------------
// Layer 2: Transpose (full 16x16, partial) and Row/Scalar broadcast spans (incl. 1-row heads/tails)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void transpose_and_broadcast_spans()
{
    // 32-bit Dest 16x16 face transpose (Normal32 + Low32).
    mv::transfer<mv::Span<mv::Dest, mv::SrcB> {
        .from             = {0u, mv::DestAccess::Normal32},
        .to               = {0u},
        .rows             = mv::rows::Face,
        .address_modifier = rwc::addr_mod<1>,
        .options          = {.transpose = true},
    }>();
    mv::transfer<mv::Span<mv::Dest, mv::SrcB> {
        .from                   = {0u, mv::DestAccess::Low32},
        .to                     = {mv::face(1u)},
        .rows                   = mv::rows::Face,
        .address_modifier       = rwc::addr_mod<1>,
        .final_address_modifier = rwc::addr_mod<0>,
        .options                = {.transpose = true},
    }>();

    // Partial transpose within one 16-column box (to=4, rows=8 -> 4 + 4).
    mv::transfer<mv::Span<mv::Dest, mv::SrcB> {
        .from = {4u}, .to = {4u}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<1>, .options = {.transpose = true}}>();

    // Row broadcast 6 rows (4-row Row broadcast + 2x 1-row None tail).
    mv::transfer<mv::Span<mv::SrcB, mv::Dest> {
        .from                   = {3u},
        .to                     = {0u},
        .rows                   = mv::RowCount {6u},
        .address_modifier       = rwc::addr_mod<1>,
        .final_address_modifier = rwc::addr_mod<0>,
        .options                = {.broadcast = mv::Broadcast::Row},
    }>();

    // Scalar broadcast 6 rows starting at Dest row 3 (1-row Column0 head + 4-row Scalar + 1-row Column0 tail).
    mv::transfer<mv::Span<mv::SrcB, mv::Dest> {
        .from                   = {5u},
        .to                     = {3u},
        .rows                   = mv::RowCount {6u},
        .address_modifier       = rwc::addr_mod<1>,
        .final_address_modifier = rwc::addr_mod<2>,
        .options                = {.broadcast = mv::Broadcast::Scalar},
    }>();
}

extern "C" __attribute__((noinline, used)) void reference_transpose_and_broadcast_spans()
{
    TTI_MOVD2B(0u, 0u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 0u);
    TTI_MOVD2B(0u, 8u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 8u);
    TTI_MOVD2B(1u, 16u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 0u);
    TTI_MOVD2B(1u, 24u, 0u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 8u);

    TTI_MOVD2B(0u, 4u, 1u, ckernel::p_movd2b::MOV_4_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 4u);
    TTI_MOVD2B(0u, 8u, 1u, ckernel::p_movd2b::MOV_4_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 8u);

    // Row broadcast 6 rows: 4-row Row + 1-row None + 1-row None
    TTI_MOVB2D(0u, 3u, 1u, ckernel::p_mov_src_to_dest::MOV_4_ROWS, ckernel::p_movb2d::BCAST_OFF, 0u | 1u);
    TTI_MOVB2D(0u, 3u, 1u, ckernel::p_mov_src_to_dest::MOV_1_ROW, ckernel::p_movb2d::BCAST_OFF, 4u);
    TTI_MOVB2D(0u, 3u, 0u, ckernel::p_mov_src_to_dest::MOV_1_ROW, ckernel::p_movb2d::BCAST_OFF, 5u);

    // Scalar broadcast 6 rows @ Dest 3: 1-row Column0 + 4-row Scalar + 1-row Column0
    TTI_MOVB2D(0u, 5u, 1u, ckernel::p_mov_src_to_dest::MOV_1_ROW, ckernel::p_movb2d::BCAST_ON, 3u);
    TTI_MOVB2D(0u, 5u, 1u, ckernel::p_mov_src_to_dest::MOV_4_ROWS, ckernel::p_movb2d::BCAST_ON, 4u | 1u);
    TTI_MOVB2D(0u, 5u, 2u, ckernel::p_mov_src_to_dest::MOV_1_ROW, ckernel::p_movb2d::BCAST_ON, 8u);
}

// -----------------------------------------------------------------------------
// Replay composition via instruction_count<Span>() & MOP composition via .operation()
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void replay_and_mop_composition()
{
    constexpr auto copy = mv::Span<mv::SrcA, mv::Dest> {
        .from                   = {0u},
        .to                     = {mv::face(2u)},
        .rows                   = mv::rows::Face,
        .address_modifier       = rwc::addr_mod<1>,
        .final_address_modifier = rwc::addr_mod<0>,
    };
    hal::replay::record({0u, mv::instruction_count<copy>()}, [] { mv::transfer<copy>(); });

    hal::mop::program(hal::mop::loop(
        1u,
        mv::Transfer<mv::SrcA, mv::Dest> {.from = {0u}, .to = {0u}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<0>}.operation(),
        hal::mop::loop(
            4u,
            mv::Transfer<mv::SrcB, mv::Dest> {
                .from = {0u}, .to = {0u}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<1>, .options = {.broadcast = mv::Broadcast::Row}}
                .operation()),
        rwc::operation<rwc::reset_all_math(rwc::ClearDvalid::Both)>()));
}

extern "C" __attribute__((noinline, used)) void reference_replay_and_mop_composition()
{
    TTI_REPLAY(0u, 2u, 0u, 0u, 0u, 1u);
    TTI_MOVA2D(0u, 0u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 32u);
    TTI_MOVA2D(0u, 8u, 0u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 40u);

    constexpr std::uint32_t start_op = TT_OP_MOVA2D(0u, 0u, 0u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 0u);
    constexpr std::uint32_t loop_op  = TT_OP_MOVB2D(0u, 0u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 0u, 1u);
    constexpr std::uint32_t end_op   = TT_OP_SETRWC(ckernel::p_setrwc::CLR_AB, 0u, 0u, ckernel::p_setrwc::SET_ABD_F);

    hal::sync::wait::mop_expander_idle();
    auto* const regs              = reinterpret_cast<volatile mop_config_regs_t*>(MOP_CFG_BASE);
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 1u;
    regs->BANK0_LOOP1_LEN         = 4u;
    regs->BANK0_LOOP_START_INSTR0 = start_op;
    regs->BANK0_LOOP_END_INSTR0   = end_op;
    regs->BANK0_LOOP_END_INSTR1   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = loop_op;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = loop_op;
    regs->BANK0_LOOP1_LAST_INSTR  = loop_op;
}

// -----------------------------------------------------------------------------
// Semantic factories: copy_rows, copy_face, broadcast_*, transpose_*
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void semantic_factories()
{
    constexpr auto hold    = rwc::addr_mod<1>;
    constexpr auto advance = mv::Modifiers {.intermediate = rwc::addr_mod<1>, .final = rwc::addr_mod<0>};

    constexpr auto c_a2d  = mv::copy_rows(mv::SrcA {0}, mv::Dest {32}, mv::rows::Eight, hold);
    constexpr auto c_d2a  = mv::copy_rows(mv::Dest {16, mv::DestAccess::Low32}, mv::SrcA {8}, mv::rows::Face, advance);
    constexpr auto c_b2a  = mv::copy_face(mv::SrcB {16}, mv::SrcA {0}, hold);
    constexpr auto b_row  = mv::broadcast_row(mv::SrcB {3}, mv::Dest {mv::relative_row<-8>()}, mv::rows::Face, {rwc::addr_mod<1>, rwc::addr_mod<0>});
    constexpr auto b_col0 = mv::broadcast_column0(mv::SrcB {0}, mv::Dest {0, mv::DestAccess::Normal32}, mv::rows::Face, hold);
    constexpr auto b_scal = mv::broadcast_scalar(mv::SrcB {5}, mv::Dest {mv::face(2u), mv::DestAccess::Low32}, mv::rows::Face, hold);
    constexpr auto t_norm = mv::transpose_face(mv::Dest {0, mv::DestAccess::Normal32}, mv::SrcB {0}, hold);
    constexpr auto t_low  = mv::transpose_face(mv::Dest {0, mv::DestAccess::Low32}, mv::SrcB {16}, advance);
    constexpr auto t_part = mv::transpose_rows(mv::Dest {4}, mv::SrcB {4}, mv::rows::Eight, hold);

    mv::transfer<c_a2d, c_d2a, c_b2a, b_row, b_col0, b_scal, t_norm, t_low, t_part>();
}

extern "C" __attribute__((noinline, used)) void reference_semantic_factories()
{
    // copy_rows SrcA -> Dest (8)
    TTI_MOVA2D(0u, 0u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, 32u);

    // copy_rows Dest(Low32) -> SrcA (16)
    TTI_MOVD2A(1u, 8u, 1u, ckernel::p_movd2a::MOV_8_ROWS, 16u);
    TTI_MOVD2A(1u, 16u, 0u, ckernel::p_movd2a::MOV_8_ROWS, 24u);

    // copy_face SrcB -> SrcA
    TTI_MOVB2A(0u, 1u, ckernel::p_movb2a::MOV_8_ROWS, 16u);
    TTI_MOVB2A(8u, 1u, ckernel::p_movb2a::MOV_8_ROWS, 24u);

    // broadcast_row relative_row<-8>() -> 1016, 0
    TTI_MOVB2D(0u, 3u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_OFF, 1016u | 1u);
    TTI_MOVB2D(0u, 3u, 0u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_OFF, 0u | 1u);

    // broadcast_column0 Normal32
    TTI_MOVB2D(0u, 0u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_ON, 0u);
    TTI_MOVB2D(0u, 8u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_ON, 8u);

    // broadcast_scalar Low32
    TTI_MOVB2D(1u, 5u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_ON, 32u | 1u);
    TTI_MOVB2D(1u, 5u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_ON, 40u | 1u);

    // transpose_face Normal32 + Low32
    TTI_MOVD2B(0u, 0u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 0u);
    TTI_MOVD2B(0u, 8u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 8u);
    TTI_MOVD2B(1u, 16u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 0u);
    TTI_MOVD2B(1u, 24u, 0u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 8u);

    // transpose_rows partial (4 + 4)
    TTI_MOVD2B(0u, 4u, 1u, ckernel::p_movd2b::MOV_4_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 4u);
    TTI_MOVD2B(0u, 8u, 1u, ckernel::p_movd2b::MOV_4_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 8u);
}

// -----------------------------------------------------------------------------
// Variadic composition: 4-face transpose-dest in replay + heterogeneous Transfer/Span
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void variadic_composition()
{
    constexpr auto hold = rwc::addr_mod<1>;

    constexpr auto read_faces = mv::transpose_rows(mv::Dest {0}, mv::SrcB {0}, mv::rows::faces(4u), hold);
    constexpr auto write_f0   = mv::copy_face(mv::SrcB {0}, mv::Dest {0}, hold);
    constexpr auto write_f1   = mv::copy_face(mv::SrcB {16}, mv::Dest {32}, hold);
    constexpr auto write_f2   = mv::copy_face(mv::SrcB {32}, mv::Dest {16}, hold);
    constexpr auto write_f3   = mv::copy_face(mv::SrcB {48}, mv::Dest {48}, hold);

    hal::replay::record(
        {0u, mv::instruction_count<read_faces, write_f0, write_f1, write_f2, write_f3>()},
        [] { mv::transfer<read_faces, write_f0, write_f1, write_f2, write_f3>(); });

    constexpr mv::Transfer<mv::SrcA, mv::Dest> op0 {.from = {0u}, .to = {0u}, .rows = mv::rows::One, .address_modifier = rwc::addr_mod<0>};
    constexpr auto op1 = mv::copy_rows(mv::SrcB {0}, mv::SrcA {0}, mv::rows::Eight, rwc::addr_mod<2>);
    constexpr mv::Transfer<mv::Dest, mv::SrcA> op2 {.from = {16u}, .to = {8u}, .rows = mv::rows::Four, .address_modifier = rwc::addr_mod<3>};
    mv::transfer<op0, op1, op2>();
}

extern "C" __attribute__((noinline, used)) void reference_variadic_composition()
{
    TTI_REPLAY(0u, 16u, 0u, 0u, 0u, 1u);
    TTI_MOVD2B(0u, 0u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 0u);
    TTI_MOVD2B(0u, 8u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 8u);
    TTI_MOVD2B(0u, 16u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 16u);
    TTI_MOVD2B(0u, 24u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 24u);
    TTI_MOVD2B(0u, 32u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 32u);
    TTI_MOVD2B(0u, 40u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 40u);
    TTI_MOVD2B(0u, 48u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 48u);
    TTI_MOVD2B(0u, 56u, 1u, ckernel::p_movd2b::MOV_8_ROWS, ckernel::p_movd2b::TRANSPOSE_ON, 56u);

    TTI_MOVB2D(0u, 0u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_OFF, 0u);
    TTI_MOVB2D(0u, 8u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_OFF, 8u);
    TTI_MOVB2D(0u, 16u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_OFF, 32u);
    TTI_MOVB2D(0u, 24u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_OFF, 40u);
    TTI_MOVB2D(0u, 32u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_OFF, 16u);
    TTI_MOVB2D(0u, 40u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_OFF, 24u);
    TTI_MOVB2D(0u, 48u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_OFF, 48u);
    TTI_MOVB2D(0u, 56u, 1u, ckernel::p_mov_src_to_dest::MOV_8_ROWS, ckernel::p_movb2d::BCAST_OFF, 56u);

    TTI_MOVA2D(0u, 0u, 0u, ckernel::p_mov_src_to_dest::MOV_1_ROW, 0u);
    TTI_MOVB2A(0u, 2u, ckernel::p_movb2a::MOV_8_ROWS, 0u);
    TTI_MOVD2A(0u, 8u, 3u, ckernel::p_movd2a::MOV_4_ROWS, 16u);
}

//--- asserts.cpp
#include "common.h"

namespace mv  = hal::move;
namespace rwc = hal::rwc;

// ASSERT-LABEL: <assert_valid_constants>:
// ASSERT-NOT: ebreak
// ASSERT-NOT: memset
// ASSERT: ret
extern "C" __attribute__((noinline, used)) void assert_valid_constants()
{
    mv::transfer<mv::Transfer<mv::SrcA, mv::Dest> {.from = {56u}, .to = {1016u}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<0>}>();
    mv::transfer<mv::Transfer<mv::SrcA, mv::Dest> {
        .from             = {56u},
        .to               = {504u, mv::DestAccess::Low32},
        .rows             = mv::rows::Eight,
        .address_modifier = rwc::addr_mod<0>,
    }>();
    mv::transfer<mv::Transfer<mv::SrcB, mv::Dest> {
        .from = {63u}, .to = {1016u}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<7>, .options = {.broadcast = mv::Broadcast::Scalar}}>();
    mv::transfer<mv::Transfer<mv::SrcB, mv::SrcA> {.from = {63u}, .to = {63u}, .rows = mv::rows::One, .address_modifier = rwc::addr_mod<0>}>();
}

// ASSERT-LABEL: <checked_runtime_mova2d>:
// ASSERT-NOT: addi sp,sp,
// ASSERT-NOT: memset
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_runtime_mova2d(const std::uint32_t src_row)
{
    mv::transfer(mv::Transfer<mv::SrcA, mv::Dest> {.from = {src_row}, .to = {0u}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<0>});
}

// ASSERT-LABEL: <checked_runtime_movb2d_dst>:
// ASSERT-NOT: addi sp,sp,
// ASSERT-NOT: memset
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_runtime_movb2d_dst(const std::uint32_t dst_row)
{
    mv::transfer(mv::Transfer<mv::SrcB, mv::Dest> {.from = {0u}, .to = {dst_row}, .rows = mv::rows::Four, .address_modifier = rwc::addr_mod<0>});
}
