// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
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
using Unp = hal::unpack::Engine;
using Fld = counters::Field;

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void set_src_dst_constants()
{
    counters::set_src<Unp::Unpacker0>(0x3ffffu);
    counters::set_dst<Unp::Unpacker1, Fld::Face>(0x7ffu);
    counters::set_src<Tgt::Packer0, Fld::Row>(15u);
    counters::set_dst<Tgt::AllPackers, Fld::All>(0u);
    counters::reset_src<Tgt::All>();
}

extern "C" __attribute__((noinline, used)) void reference_set_src_dst_constants()
{
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 0 /*Unpacker0*/, 0x3ffffu);
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::FACE_SEL, 1 /*Unpacker1*/, 0x7ffu);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::ROW_SEL, 3 /*Packer0*/, 15u);
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, 6 /*AllPackers*/, 0u);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, 7 /*All*/, 0u);
}

extern "C" __attribute__((noinline, used)) void set_runtime_values(const std::uint32_t tile, const std::uint32_t face, const std::uint32_t row)
{
    counters::set_src<Unp::Unpacker2>(tile);
    counters::set_dst<Tgt::Packer1, Fld::Face>(face);
    counters::set_src<Tgt::AllUnpackers, Fld::Row>(row);
}

extern "C" __attribute__((noinline, used)) void reference_set_runtime_values(const std::uint32_t tile, const std::uint32_t face, const std::uint32_t row)
{
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 2 /*Unpacker2*/, tile);
    TT_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::FACE_SEL, 4 /*Packer1*/, face);
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::ROW_SEL, 5 /*AllUnpackers*/, row);
}

extern "C" __attribute__((noinline, used)) void inc_dec_constants()
{
    counters::increment_src<Unp::Unpacker0>(4u);
    counters::increment_dst<Tgt::Packer0>(0x3ffffu);
    counters::decrement_src<Tgt::Unpacker0>(12u);
    counters::decrement_dst<Tgt::Packer1>(0u);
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
    counters::increment_src<Unp::Unpacker1>(step);
    counters::decrement_dst<Tgt::Packer0>(rewind);
}

extern "C" __attribute__((noinline, used)) void reference_inc_dec_runtime(const std::uint32_t step, const std::uint32_t rewind)
{
    TT_INC_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 1 /*Unpacker1*/, step);
    TT_INC_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, 3 /*Packer0*/, (0u - rewind) & 0x3ffffu);
}

// Encoded counter operations compose directly into MOP Template 1 bodies.
extern "C" __attribute__((noinline, used)) void program_mop_with_counters()
{
    mop::program(mop::loop(
        1u,
        counters::reset_dst_operation<Unp::Unpacker0>(),
        mop::loop(4u, counters::increment_src_operation<Unp::Unpacker0>(1u)),
        counters::decrement_src_operation<Tgt::Unpacker0>(4u)));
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
    counters::set_src<Unp::Unpacker0>(0x3ffffu);
    counters::set_dst<Tgt::Packer0, Fld::Face>(0x7ffu);
    counters::set_src<Tgt::Packer0, Fld::Row>(0x7ffu);
    counters::reset_dst<Tgt::All>();
    counters::increment_src<Unp::Unpacker0>(0x3ffffu);
    counters::decrement_dst<Tgt::Packer0>(0x3ffffu);
}

// ASSERT-LABEL: <assert_valid_constants>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void assert_runtime_set_tile(const std::uint32_t value)
{
    counters::set_src<Tgt::Unpacker0>(value);
}

// ASSERT-LABEL: <assert_runtime_set_tile>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_set_face(const std::uint32_t value)
{
    counters::set_dst<Tgt::Packer0, Fld::Face>(value);
}

// ASSERT-LABEL: <assert_runtime_set_face>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_set_all(const std::uint32_t value)
{
    counters::set_src<Tgt::Unpacker0, Fld::All>(value);
}

// ASSERT-LABEL: <assert_runtime_set_all>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_increment(const std::uint32_t delta)
{
    counters::increment_src<Tgt::Unpacker0>(delta);
}

// ASSERT-LABEL: <assert_runtime_increment>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void assert_runtime_decrement(const std::uint32_t amount)
{
    counters::decrement_dst<Tgt::Packer0>(amount);
}

// ASSERT-LABEL: <assert_runtime_decrement>:
// ASSERT: ebreak
