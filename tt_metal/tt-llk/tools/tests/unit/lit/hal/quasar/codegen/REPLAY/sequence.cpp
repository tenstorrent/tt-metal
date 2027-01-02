// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DEXPECTED_SLOTS=16 -UENABLE_LLK_ASSERT -fno-ipa-icf -c %s -o %t.o
// RUN: %{quasar_objdump} -drz %t.o > %t.dump
// RUN: %{quasar_compare_codegen} %t.dump
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DEXPECTED_SLOTS=32 -UENABLE_LLK_ASSERT -iquote %{tt_llk_root}/tt_llk_quasar/arch/trinity -I %{tt_llk_root}/tt_llk_quasar -fno-ipa-icf -c %s -o %t.four.o
// RUN: %{quasar_objdump} -drz %t.four.o > %t.four.dump
// RUN: %{quasar_compare_codegen} %t.four.dump
// clang-format on

#include "hal/utils/sequence.h"

#include "hal/move/factories.h"
#include "hal/replay.h"
#include "hal/rwc/addr_mod.h"
#include "hal/rwc/planner.h"
#include "hal/tensix_registers.h"

namespace mv     = hal::move;
namespace rwc    = hal::rwc;
namespace replay = hal::replay;

// llk_math_gather_compress: release SrcB only after the final gather.
template <unsigned Mod>
constexpr auto gather =
    mv::operation::transfer<mv::Transfer<mv::SrcB, mv::Dest> {.from = {0u}, .to = {0u}, .rows = mv::rows::Four, .address_modifier = rwc::addr_mod<Mod>}>();
constexpr auto release_b = hal::tensix_registers::SrcB.operation().clear_dvalid();

// Direct issue accepts the same encoder results as replay, without wrappers.
constexpr auto gather_pair = hal::sequence<gather<0>, gather<2>>;
static_assert(std::is_same_v<decltype(hal::sequence<gather_pair, release_b>), decltype(hal::sequence<gather<0>, gather<2>, release_b>)>);

extern "C" __attribute__((noinline, used)) void gather_direct()
{
    hal::run(hal::sequence<gather_pair, release_b>);
}

extern "C" __attribute__((noinline, used)) void reference_gather_direct()
{
    TTI_MOVB2D(0, 0, 0, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0, 0);
    TTI_MOVB2D(0, 0, 2, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0, 0);
    TTI_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
}

extern "C" __attribute__((noinline, used)) void gather_short()
{
    const auto image = replay::record<0>(hal::sequence<gather<0>, gather<2>, release_b>);
    static_assert(image.count == 3 && std::is_empty_v<decltype(image)>);
    image.run();
}

extern "C" __attribute__((noinline, used)) void reference_gather_short()
{
    TTI_REPLAY(0, 3, 0, 0, 0, 1);
    TTI_MOVB2D(0, 0, 0, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0, 0);
    TTI_MOVB2D(0, 0, 2, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0, 0);
    TTI_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
    TTI_REPLAY(0, 3, 0, 0, 0, 0);
}

extern "C" __attribute__((noinline, used)) void gather_long()
{
    constexpr auto body = hal::sequence<gather<0>, gather<1>, gather<0>, gather<1>, gather<0>, gather<1>, gather<0>, gather<2>, release_b>;
    const auto image    = replay::record<0>(body);
    static_assert(image.count == 9);
    hal::run(image.operation());
}

extern "C" __attribute__((noinline, used)) void reference_gather_long()
{
    TTI_REPLAY(0, 9, 0, 0, 0, 1);
    TTI_MOVB2D(0, 0, 0, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0, 0);
    TTI_MOVB2D(0, 0, 1, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0, 0);
    TTI_MOVB2D(0, 0, 0, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0, 0);
    TTI_MOVB2D(0, 0, 1, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0, 0);
    TTI_MOVB2D(0, 0, 0, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0, 0);
    TTI_MOVB2D(0, 0, 1, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0, 0);
    TTI_MOVB2D(0, 0, 0, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0, 0);
    TTI_MOVB2D(0, 0, 2, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0, 0);
    TTI_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
    TTI_REPLAY(0, 9, 0, 0, 0, 0);
}

extern "C" __attribute__((noinline, used)) void mixed_counters()
{
    constexpr rwc::Counters setup {.src_a = rwc::Step(4u), .src_b = rwc::Set(16u), .dest = rwc::Set(64u)};
    constexpr auto tail = hal::sequence<gather<2>, release_b>;
    const auto image    = replay::record<27>(hal::sequence<rwc::operation::set<setup>(), tail>);
    static_assert(image.count == 5);
    image.subrange<3, 2>().run();
}

extern "C" __attribute__((noinline, used)) void reference_mixed_counters()
{
    TTI_REPLAY(27, 5, 0, 0, 0, 1);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 16, ckernel::p_setrwc::SET_B);
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 64, ckernel::p_setrwc::SET_D);
    TTI_INCRWC(0, 4, 0, 0);
    TTI_MOVB2D(0, 0, 2, ckernel::p_mov_src_to_dest::MOV_4_ROWS, 0, 0);
    TTI_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
    TTI_REPLAY(30, 2, 0, 0, 0, 0);
}

// llk_math_transpose_dest: the same program fills half or all of a Math bank.
constexpr auto hold       = rwc::addr_mod<1>;
constexpr auto read_faces = mv::operation::transpose_rows<mv::Dest {0}, mv::SrcB {0}, mv::rows::faces<4>(), hold>();
constexpr auto write_f0   = mv::operation::copy_face<mv::SrcB {0}, mv::Dest {0}, hold>();
constexpr auto write_f1   = mv::operation::copy_face<mv::SrcB {16}, mv::Dest {32}, hold>();
constexpr auto write_f2   = mv::operation::copy_face<mv::SrcB {32}, mv::Dest {16}, hold>();
constexpr auto write_f3   = mv::operation::copy_face<mv::SrcB {48}, mv::Dest {48}, hold>();
constexpr auto transpose  = hal::sequence<read_faces, write_f0, write_f1, write_f2, write_f3>;
constexpr auto writes     = hal::sequence<write_f0, write_f1, write_f2, write_f3>;
static_assert(std::is_same_v<decltype(transpose), decltype(hal::sequence<read_faces, writes>)>);
static_assert(transpose.count == EXPECTED_SLOTS);
static_assert(hal::sequence<read_faces, read_faces, read_faces, read_faces, release_b>.count > 32);

extern "C" __attribute__((noinline, used)) void transpose_dest()
{
    replay::record<0>(transpose).run();
}

extern "C" __attribute__((noinline, used)) void reference_transpose_dest()
{
    constexpr auto len   = 128 / MATH_ROWS;
    constexpr auto read  = MATH_ROWS == 8 ? ckernel::p_movd2b::MOV_8_ROWS : ckernel::p_movd2b::MOV_4_ROWS;
    constexpr auto write = MATH_ROWS == 8 ? ckernel::p_mov_src_to_dest::MOV_8_ROWS : ckernel::p_mov_src_to_dest::MOV_4_ROWS;
    TTI_REPLAY(0, len, 0, 0, 0, 1);
#pragma GCC unroll 16
    for (unsigned i = 0; i < 64; i += MATH_ROWS)
    {
        TTI_MOVD2B(0, i, 1, read, ckernel::p_movd2b::TRANSPOSE_ON, i);
    }
#pragma GCC unroll 16
    for (unsigned i = 0; i < 64; i += MATH_ROWS)
    {
        const auto dst = i < 16 || i >= 48 ? i : i ^ 48;
        TTI_MOVB2D(0, i, 1, write, 0, dst);
    }
    TTI_REPLAY(0, len, 0, 0, 0, 0);
}
