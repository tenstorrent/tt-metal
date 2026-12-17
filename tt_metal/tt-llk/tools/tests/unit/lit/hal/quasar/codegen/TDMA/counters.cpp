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

// Compare each hal::tdma::counters function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

//--- common.h
#pragma once

#include <cstdint>

#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "hal/mop.h"
#include "hal/tdma.h"
#include "t6_mop_config_map.h"
#include "tt_t6_trisc_map.h"

namespace counters = hal::tdma::counters;
namespace mop      = hal::mop;

using Tgt = counters::Target;
using Fld = counters::Field;

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void set_src_dst_constants()
{
    counters::handle<Tgt::Unpacker0>.set_src(0x3ffffu);
    counters::handle<Tgt::Unpacker1>.set_dst<Fld::Face>(0x7ffu);
    counters::handle<Tgt::Packer0>.set_src<Fld::Row>(15u);
    counters::AllPackers.set_dst<Fld::All>(0u);
    counters::All.reset_src();
    counters::AllUnpackers.reset();
}

extern "C" __attribute__((noinline, used)) void reference_set_src_dst_constants()
{
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 0 /*Unpacker0*/, 0x3ffffu);
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::FACE_SEL, 1 /*Unpacker1*/, 0x7ffu);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::ROW_SEL, 3 /*Packer0*/, 15u);
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, 6 /*AllPackers*/, 0u);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, 7 /*All*/, 0u);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, 5 /*AllUnpackers*/, 0u);
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, 5 /*AllUnpackers*/, 0u);
}

extern "C" __attribute__((noinline, used)) void set_runtime_values(const std::uint32_t tile, const std::uint32_t face, const std::uint32_t row)
{
    counters::handle<Tgt::Unpacker2>.set_src(tile);
    counters::handle<Tgt::Packer1>.set_dst<Fld::Face>(face);
    counters::AllUnpackers.set_src<Fld::Row>(row);
}

extern "C" __attribute__((noinline, used)) void reference_set_runtime_values(const std::uint32_t tile, const std::uint32_t face, const std::uint32_t row)
{
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 2 /*Unpacker2*/, tile);
    TT_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::FACE_SEL, 4 /*Packer1*/, face);
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::ROW_SEL, 5 /*AllUnpackers*/, row);
}

extern "C" __attribute__((noinline, used)) void inc_dec_constants()
{
    counters::handle<Tgt::Unpacker0>.increment_src(4u);
    counters::handle<Tgt::Packer0>.increment_dst(0x3ffffu);
    counters::handle<Tgt::Unpacker0>.decrement_src(12u);
    counters::handle<Tgt::Packer1>.decrement_dst(0u);
}

extern "C" __attribute__((noinline, used)) void reference_inc_dec_constants()
{
    TTI_INC_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 0 /*Unpacker0*/, 4u);
    TTI_INC_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 3 /*Packer0*/, 0x3ffffu);
    TTI_INC_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 0 /*Unpacker0*/, (0u - 12u) & 0x3ffffu);
    TTI_INC_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 4 /*Packer1*/, 0u);
}

extern "C" __attribute__((noinline, used)) void inc_dec_runtime(const std::uint32_t step, const std::uint32_t rewind)
{
    counters::handle<Tgt::Unpacker1>.increment_src(step);
    counters::handle<Tgt::Packer0>.decrement_dst(rewind);
}

extern "C" __attribute__((noinline, used)) void reference_inc_dec_runtime(const std::uint32_t step, const std::uint32_t rewind)
{
    TT_INC_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 1 /*Unpacker1*/, step);
    TT_INC_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 3 /*Packer0*/, (0u - rewind) & 0x3ffffu);
}

extern "C" __attribute__((noinline, used)) void loop_tile_indices(const std::uint32_t start, const std::uint32_t count)
{
    for (std::uint32_t i = 0; i < count; ++i)
    {
        counters::handle<Tgt::Packer0>.set_src(i);
        hal::run(counters::handle<Tgt::Packer0>.operation().set_dst(start + i));
    }
}

extern "C" __attribute__((noinline, used)) void reference_loop_tile_indices(const std::uint32_t start, const std::uint32_t count)
{
    for (std::uint32_t i = 0; i < count; ++i)
    {
        TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 3 /*Packer0*/, i);
        TT_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 3 /*Packer0*/, start + i);
    }
}

// Encoded counter operations compose directly into MOP Template 1 bodies.
extern "C" __attribute__((noinline, used)) void program_mop_with_counters()
{
    mop::program(mop::loop(
        1u,
        counters::handle<Tgt::Unpacker0>.operation().reset_dst(),
        mop::loop(4u, counters::handle<Tgt::Unpacker0>.operation().increment_src(1u)),
        counters::handle<Tgt::Unpacker0>.operation().decrement_src(4u)));
}

extern "C" __attribute__((noinline, used)) void reference_program_mop_with_counters()
{
    constexpr std::uint32_t inc_op   = TT_OP_INC_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 0 /*Unpacker0*/, 1u);
    constexpr std::uint32_t reset_op = TT_OP_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, 0 /*Unpacker0*/, 0u);
    constexpr std::uint32_t dec_op   = TT_OP_INC_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 0 /*Unpacker0*/, (0u - 4u) & 0x3ffffu);

    hal::sync::wait::mop_expander_idle();
    auto *const regs              = reinterpret_cast<volatile mop_config_regs_t *>(MOP_CFG_BASE);
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 1u;
    regs->BANK0_LOOP1_LEN         = 4u;
    regs->BANK0_LOOP_START_INSTR0 = reset_op;
    regs->BANK0_LOOP_END_INSTR0   = dec_op;
    regs->BANK0_LOOP_END_INSTR1   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = inc_op;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = inc_op;
    regs->BANK0_LOOP1_LAST_INSTR  = inc_op;
}

//--- asserts.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void assert_valid_constants()
{
    counters::handle<Tgt::Unpacker0>.set_src(0x3ffffu);
    counters::handle<Tgt::Packer0>.set_dst<Fld::Face>(0x7ffu);
    counters::handle<Tgt::Packer0>.set_src<Fld::Row>(0x7ffu);
    counters::All.reset();
    counters::handle<Tgt::Unpacker0>.increment_src(0x3ffffu);
    counters::handle<Tgt::Packer0>.decrement_dst(0x3ffffu);
}

// ASSERT-LABEL: <assert_valid_constants>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void assert_runtime_set_tile(const std::uint32_t value)
{
    counters::handle<Tgt::Unpacker0>.set_src(value);
}

// ASSERT-LABEL: <assert_runtime_set_tile>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_set_face(const std::uint32_t value)
{
    counters::handle<Tgt::Packer0>.set_dst<Fld::Face>(value);
}

// ASSERT-LABEL: <assert_runtime_set_face>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_set_all(const std::uint32_t value)
{
    counters::handle<Tgt::Unpacker0>.set_src<Fld::All>(value);
}

// ASSERT-LABEL: <assert_runtime_set_all>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_increment(const std::uint32_t delta)
{
    counters::handle<Tgt::Unpacker0>.increment_src(delta);
}

// ASSERT-LABEL: <assert_runtime_increment>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_decrement(const std::uint32_t amount)
{
    counters::handle<Tgt::Packer0>.decrement_dst(amount);
}

// ASSERT-LABEL: <assert_runtime_decrement>:
// ASSERT: ebreak
