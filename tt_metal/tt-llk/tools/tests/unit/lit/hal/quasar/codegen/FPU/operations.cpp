// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// Base Quasar (MATH_ROWS == 8) codegen parity + zero .rodata:
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %s -o %t.o
// RUN: %{quasar_objdump} -drz %t.o > %t.dump
// RUN: %{quasar_compare_codegen} %t.dump
// RUN: %{quasar_objdump} -h %t.o | FileCheck %s --check-prefix=NO_RODATA
//
// Trinity 4-row FPU variant (MATH_ROWS == 4) codegen parity + zero .rodata:
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -iquote %{tt_llk_root}/tt_llk_quasar/arch/trinity -I %{tt_llk_root}/tt_llk_quasar -UENABLE_LLK_ASSERT -fno-ipa-icf -c %s -o %t.trinity.o
// RUN: %{quasar_objdump} -drz %t.trinity.o > %t.trinity.dump
// RUN: %{quasar_compare_codegen} %t.trinity.dump
// RUN: %{quasar_objdump} -h %t.trinity.o | FileCheck %s --check-prefix=NO_RODATA
//
// NO_RODATA-NOT: .rodata
// clang-format on

// Compare each hal::fpu function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

#include <cstddef>
#include <cstdint>
#include <utility>

#include "ckernel.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/move.h"
#include "hal/replay.h"
#include "hal/rwc.h"
#include "hal/sequence.h"

namespace fpu = hal::fpu;
namespace mop = hal::mop;
namespace mv  = hal::move;
namespace rwc = hal::rwc;

// -----------------------------------------------------------------------------
// Counter-addressed eltwise (ELWADD, ELWSUB, ELWMUL)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void eltwise_direct()
{
    fpu::eltwise<fpu::Eltwise {.operation = fpu::EltwiseOperation::Add, .address_modifier = rwc::addr_mod<0>}>();
    fpu::eltwise<fpu::Eltwise {
        .operation        = fpu::EltwiseOperation::Add,
        .broadcast        = fpu::Broadcast::Column0,
        .dest_write       = fpu::DestWriteMode::Accumulate,
        .address_modifier = rwc::addr_mod<1>,
        .dest_row_offset  = 8u,
        .clear_dvalid     = rwc::ClearDvalid::SrcA,
    }>();
    fpu::eltwise<fpu::Eltwise {
        .operation        = fpu::EltwiseOperation::Subtract,
        .broadcast        = fpu::Broadcast::Row,
        .dest_write       = fpu::DestWriteMode::Overwrite,
        .address_modifier = rwc::addr_mod<2>,
        .dest_row_offset  = 16u,
        .clear_dvalid     = rwc::ClearDvalid::SrcB,
    }>();
    fpu::eltwise<fpu::Eltwise {
        .operation        = fpu::EltwiseOperation::Subtract,
        .broadcast        = fpu::Broadcast::Scalar,
        .dest_write       = fpu::DestWriteMode::Accumulate,
        .address_modifier = rwc::addr_mod<3>,
        .dest_row_offset  = 1023u,
        .clear_dvalid     = rwc::ClearDvalid::Both,
    }>();
    // On Quasar, ELWMUL honors both Overwrite (0) and Accumulate (1).
    fpu::eltwise<fpu::Eltwise {
        .operation        = fpu::EltwiseOperation::Multiply,
        .broadcast        = fpu::Broadcast::None,
        .dest_write       = fpu::DestWriteMode::Overwrite,
        .address_modifier = rwc::addr_mod<4>,
        .dest_row_offset  = 0u,
        .clear_dvalid     = rwc::ClearDvalid::None,
    }>();
    fpu::eltwise<fpu::Eltwise {
        .operation        = fpu::EltwiseOperation::Multiply,
        .broadcast        = fpu::Broadcast::Scalar,
        .dest_write       = fpu::DestWriteMode::Accumulate,
        .address_modifier = rwc::addr_mod<7>,
        .dest_row_offset  = 1023u,
        .clear_dvalid     = rwc::ClearDvalid::Both,
    }>();
}

extern "C" __attribute__((noinline, used)) void reference_eltwise_direct()
{
    TTI_ELWADD(ckernel::p_elwise::CLR_NONE, ckernel::p_elwise::DISABLE_ACCUM, ckernel::p_elwise::SRCB_NO_BCAST, 0u, 0u);
    TTI_ELWADD(ckernel::p_elwise::CLR_SRCA_VLD, ckernel::p_elwise::ENABLE_ACCUM, ckernel::p_elwise::SRCB_BCAST_COL, 1u, 8u);
    TTI_ELWSUB(ckernel::p_elwise::CLR_SRCB_VLD, ckernel::p_elwise::DISABLE_ACCUM, ckernel::p_elwise::SRCB_BCAST_ROW, 2u, 16u);
    TTI_ELWSUB(ckernel::p_elwise::CLR_SRCAB_VLD, ckernel::p_elwise::ENABLE_ACCUM, ckernel::p_elwise::SRCB_BCAST_ALL, 3u, 1023u);
    TTI_ELWMUL(ckernel::p_elwise::CLR_NONE, ckernel::p_elwise::DISABLE_ACCUM, ckernel::p_elwise::SRCB_NO_BCAST, 4u, 0u);
    TTI_ELWMUL(ckernel::p_elwise::CLR_SRCAB_VLD, ckernel::p_elwise::ENABLE_ACCUM, ckernel::p_elwise::SRCB_BCAST_ALL, 7u, 1023u);
}

// -----------------------------------------------------------------------------
// Direct-indexed eltwise (ELWADDDI, ELWSUBDI, ELWMULDI)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void eltwise_di_direct()
{
    fpu::eltwise_di<fpu::EltwiseDi {
        .operation        = fpu::EltwiseOperation::Add,
        .address_modifier = rwc::addr_mod<0>,
        .src_a_row_offset = 0u,
        .src_b_row_offset = 32u,
        .dest_row_offset  = 0u,
    }>();
    fpu::eltwise_di<fpu::EltwiseDi {
        .operation        = fpu::EltwiseOperation::Add,
        .broadcast        = fpu::Broadcast::Column0,
        .dest_write       = fpu::DestWriteMode::Accumulate,
        .address_modifier = rwc::addr_mod<1>,
        .src_a_row_offset = 16u,
        .src_b_row_offset = 4u,
        .dest_row_offset  = 48u,
        .clear_dvalid     = rwc::ClearDvalid::SrcA,
    }>();
    fpu::eltwise_di<fpu::EltwiseDi {
        .operation        = fpu::EltwiseOperation::Subtract,
        .broadcast        = fpu::Broadcast::Row,
        .dest_write       = fpu::DestWriteMode::Overwrite,
        .address_modifier = rwc::addr_mod<2>,
        .src_a_row_offset = 8u,
        .src_b_row_offset = 24u,
        .dest_row_offset  = 64u,
        .clear_dvalid     = rwc::ClearDvalid::SrcB,
    }>();
    fpu::eltwise_di<fpu::EltwiseDi {
        .operation        = fpu::EltwiseOperation::Subtract,
        .broadcast        = fpu::Broadcast::Scalar,
        .dest_write       = fpu::DestWriteMode::Accumulate,
        .address_modifier = rwc::addr_mod<5>,
        .src_a_row_offset = 60u,
        .src_b_row_offset = 60u,
        .dest_row_offset  = 1020u,
        .clear_dvalid     = rwc::ClearDvalid::Both,
    }>();
    fpu::eltwise_di<fpu::EltwiseDi {
        .operation        = fpu::EltwiseOperation::Multiply,
        .broadcast        = fpu::Broadcast::None,
        .dest_write       = fpu::DestWriteMode::Overwrite,
        .address_modifier = rwc::addr_mod<6>,
        .src_a_row_offset = 4u,
        .src_b_row_offset = 12u,
        .dest_row_offset  = 20u,
        .clear_dvalid     = rwc::ClearDvalid::None,
    }>();
    fpu::eltwise_di<fpu::EltwiseDi {
        .operation        = fpu::EltwiseOperation::Multiply,
        .broadcast        = fpu::Broadcast::Scalar,
        .dest_write       = fpu::DestWriteMode::Accumulate,
        .address_modifier = rwc::addr_mod<7>,
        .src_a_row_offset = 60u,
        .src_b_row_offset = 56u,
        .dest_row_offset  = 1020u,
        .clear_dvalid     = rwc::ClearDvalid::Both,
    }>();
}

extern "C" __attribute__((noinline, used)) void reference_eltwise_di_direct()
{
    // TT_OP_ELW*DI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst), where *_addr = row >> 2.
    TTI_ELWADDDI(0u, 0u, 8u, 0u, 0u, 0u);
    TTI_ELWADDDI(1u, 5u, 1u, 4u, 1u, 12u);
    TTI_ELWSUBDI(2u, 2u, 6u, 2u, 2u, 16u);
    TTI_ELWSUBDI(3u, 7u, 15u, 15u, 5u, 255u);
    TTI_ELWMULDI(0u, 0u, 3u, 1u, 6u, 5u);
    TTI_ELWMULDI(3u, 7u, 14u, 15u, 7u, 255u);
}

// -----------------------------------------------------------------------------
// Matrix multiply (MVMUL, MVMULDI)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void matmul_direct()
{
    fpu::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<0>}>();
    fpu::matmul<fpu::Matmul {
        .mode             = fpu::MatmulMode::OneFourthBandwidth,
        .address_modifier = rwc::addr_mod<3>,
        .dest_row_offset  = 5u,
        .clear_dvalid     = rwc::ClearDvalid::SrcA,
    }>();
    fpu::matmul<fpu::Matmul {
        .mode             = fpu::MatmulMode::Sparse,
        .address_modifier = rwc::addr_mod<7>,
        .dest_row_offset  = 1023u,
        .clear_dvalid     = rwc::ClearDvalid::Both,
    }>();

    fpu::matmul_di<fpu::MatmulDi {
        .address_modifier = rwc::addr_mod<1>,
        .src_a_row_offset = 16u,
        .src_b_row_offset = 32u,
        .dest_row_offset  = 48u,
    }>();
    fpu::matmul_di<fpu::MatmulDi {
        .mode             = fpu::MatmulMode::OneFourthBandwidth,
        .address_modifier = rwc::addr_mod<2>,
        .src_a_row_offset = 4u,
        .src_b_row_offset = 8u,
        .dest_row_offset  = 12u,
        .clear_dvalid     = rwc::ClearDvalid::SrcB,
    }>();
    fpu::matmul_di<fpu::MatmulDi {
        .mode             = fpu::MatmulMode::Sparse,
        .address_modifier = rwc::addr_mod<7>,
        .src_a_row_offset = 60u,
        .src_b_row_offset = 60u,
        .dest_row_offset  = 1020u,
        .clear_dvalid     = rwc::ClearDvalid::Both,
    }>();
}

extern "C" __attribute__((noinline, used)) void reference_matmul_direct()
{
    TTI_MVMUL(0u, 0u, 0u, 0u);
    TTI_MVMUL(1u, 1u, 3u, 5u);
    TTI_MVMUL(3u, 2u, 7u, 1023u);

    TTI_MVMULDI(0u, 0u, 8u, 4u, 1u, 12u);
    TTI_MVMULDI(2u, 1u, 2u, 1u, 2u, 3u);
    TTI_MVMULDI(3u, 2u, 15u, 15u, 7u, 255u);
}

// -----------------------------------------------------------------------------
// Global pooling (GAPOOL, GMPOOL) and horizontal SrcB shift (SHIFTXB)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void pool_and_shift_direct()
{
    fpu::pool<fpu::Pool {.function = fpu::PoolFunction::Sum, .address_modifier = rwc::addr_mod<0>}>();
    fpu::pool<fpu::Pool {
        .function         = fpu::PoolFunction::Sum,
        .mode             = fpu::PoolMode::SingleRow,
        .address_modifier = rwc::addr_mod<2>,
        .dest_row_offset  = 8u,
        .clear_dvalid     = rwc::ClearDvalid::SrcA,
    }>();
    fpu::pool<fpu::Pool {
        .function         = fpu::PoolFunction::Maximum,
        .mode             = fpu::PoolMode::Face16x16,
        .address_modifier = rwc::addr_mod<5>,
        .dest_row_offset  = 32u,
        .clear_dvalid     = rwc::ClearDvalid::SrcB,
    }>();
    fpu::pool<fpu::Pool {
        .function         = fpu::PoolFunction::Maximum,
        .mode             = fpu::PoolMode::SingleRow,
        .address_modifier = rwc::addr_mod<7>,
        .dest_row_offset  = 1023u,
        .clear_dvalid     = rwc::ClearDvalid::Both,
    }>();

    fpu::shift_srcb<fpu::ShiftSrcB {.address_modifier = rwc::addr_mod<0>}>();
    fpu::shift_srcb<fpu::ShiftSrcB {.mode = fpu::ShiftMode::Rotate, .address_modifier = rwc::addr_mod<3>, .src_b_row_offset = 16u}>();
    fpu::shift_srcb<fpu::ShiftSrcB {.mode = fpu::ShiftMode::ZeroFill, .address_modifier = rwc::addr_mod<7>, .src_b_row_offset = 63u}>();
}

extern "C" __attribute__((noinline, used)) void reference_pool_and_shift_direct()
{
    TTI_GAPOOL(0u, ckernel::p_gpool::DIM_16X16, 0u, 0u, 0u);
    TTI_GAPOOL(1u, ckernel::p_gpool::DIM_1X16, 2u, 0u, 8u);
    TTI_GMPOOL(2u, ckernel::p_gpool::DIM_16X16, 5u, 0u, 32u);
    TTI_GMPOOL(3u, ckernel::p_gpool::DIM_1X16, 7u, 0u, 1023u);

    TTI_SHIFTXB(0u, 0u, 0u);
    TTI_SHIFTXB(3u, 0u, 16u);
    TTI_SHIFTXB(7u, 1u, 63u);
}

// -----------------------------------------------------------------------------
// Runtime hal::Operation selection via pre-encoded operation::* words
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void runtime_operation_select(const bool reuse_a, const bool acc_to_dest)
{
    constexpr auto clr_a = fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<5>, .clear_dvalid = rwc::ClearDvalid::SrcA}>();
    constexpr auto clr_b = fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<5>, .clear_dvalid = rwc::ClearDvalid::SrcB}>();
    hal::run(reuse_a ? clr_a : clr_b);

    constexpr auto ow  = fpu::operation::eltwise<fpu::Eltwise {
         .operation = fpu::EltwiseOperation::Multiply, .dest_write = fpu::DestWriteMode::Overwrite, .address_modifier = rwc::addr_mod<0>}>();
    constexpr auto acc = fpu::operation::eltwise<fpu::Eltwise {
        .operation = fpu::EltwiseOperation::Multiply, .dest_write = fpu::DestWriteMode::Accumulate, .address_modifier = rwc::addr_mod<0>}>();
    hal::run(acc_to_dest ? acc : ow);
}

extern "C" __attribute__((noinline, used)) void reference_runtime_operation_select(const bool reuse_a, const bool acc_to_dest)
{
    constexpr std::uint32_t clr_a = TT_OP_MVMUL(1u, 0u, 5u, 0u);
    constexpr std::uint32_t clr_b = TT_OP_MVMUL(2u, 0u, 5u, 0u);
    TT_INSN(reuse_a ? clr_a : clr_b);

    constexpr std::uint32_t ow  = TT_OP_ELWMUL(0u, 0u, 0u, 0u, 0u);
    constexpr std::uint32_t acc = TT_OP_ELWMUL(0u, 1u, 0u, 0u, 0u);
    TT_INSN(acc_to_dest ? acc : ow);
}

// -----------------------------------------------------------------------------
// Sequence composition (FPU + RWC + MOVE) and replay recording
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void sequence_and_replay_composition()
{
    constexpr auto mixed = hal::sequence<
        rwc::operation::set<rwc::reset_all_math()>(),
        fpu::operation::eltwise<fpu::Eltwise {.operation = fpu::EltwiseOperation::Add, .address_modifier = rwc::addr_mod<0>}>(),
        fpu::operation::eltwise_di<fpu::EltwiseDi {
            .operation        = fpu::EltwiseOperation::Subtract,
            .address_modifier = rwc::addr_mod<1>,
            .src_a_row_offset = 8u,
            .src_b_row_offset = 16u,
            .dest_row_offset  = 24u,
        }>(),
        fpu::operation::pool<fpu::Pool {.function = fpu::PoolFunction::Maximum, .address_modifier = rwc::addr_mod<2>, .dest_row_offset = 8u}>(),
        mv::operation::transfer<mv::Transfer<mv::Dest, mv::SrcB> {
            .from             = {8u},
            .to               = {32u},
            .rows             = mv::rows::One,
            .address_modifier = rwc::addr_mod<0>,
            .options          = {.transpose = true},
        }>(),
        fpu::operation::shift_srcb<fpu::ShiftSrcB {.mode = fpu::ShiftMode::ZeroFill, .address_modifier = rwc::addr_mod<0>, .src_b_row_offset = 32u}>()>;
    hal::run(mixed);

    constexpr auto matmul_body = hal::sequence<
        fpu::operation::matmul_di<fpu::MatmulDi {
            .address_modifier = rwc::addr_mod<0>, .src_a_row_offset = 0u, .src_b_row_offset = 0u, .dest_row_offset = 0u}>(),
        fpu::operation::matmul_di<fpu::MatmulDi {
            .address_modifier = rwc::addr_mod<0>, .src_a_row_offset = 0u, .src_b_row_offset = 8u, .dest_row_offset = 8u}>(),
        fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<1>, .clear_dvalid = rwc::ClearDvalid::SrcA}>()>;
    const auto image = hal::replay::record<0u>(matmul_body);
    image.run();
}

extern "C" __attribute__((noinline, used)) void reference_sequence_and_replay_composition()
{
    TTI_SETRWC(0u, 0u, 0u, ckernel::p_setrwc::SET_ABD_F);
    TTI_ELWADD(0u, 0u, 0u, 0u, 0u);
    TTI_ELWSUBDI(0u, 0u, 4u, 2u, 1u, 6u);
    TTI_GMPOOL(0u, ckernel::p_gpool::DIM_16X16, 2u, 0u, 8u);
    TTI_MOVD2B(0u, 32u, 0u, ckernel::p_movd2b::MOV_1_ROW, ckernel::p_movd2b::TRANSPOSE_ON, 8u);
    TTI_SHIFTXB(0u, 1u, 32u);

    TTI_REPLAY(0u, 3u, 0u, 0u, 0u, 1u);
    TTI_MVMULDI(0u, 0u, 0u, 0u, 0u, 0u);
    TTI_MVMULDI(0u, 0u, 2u, 0u, 0u, 2u);
    TTI_MVMUL(1u, 0u, 1u, 0u);
    TTI_REPLAY(0u, 3u, 0u, 0u, 0u, 0u);
}

// -----------------------------------------------------------------------------
// LLK 2.0-style compile-time parameter struct lowering to a static hal::Sequence
// (expands to 2 ELWADDDI ops on 8-row Quasar and 4 ELWADDDI ops on 4-row Trinity)
// -----------------------------------------------------------------------------
struct DiFaceSchedule
{
    fpu::EltwiseOperation operation;
    fpu::DestWriteMode dest_write;
    std::uint32_t face_rows;
    std::uint32_t src_b_base_row;
    rwc::AddrModId body_mod;
    rwc::AddrModId final_mod;
    rwc::ClearDvalid final_clear;
};

template <DiFaceSchedule Config, std::size_t... Step>
constexpr auto build_di_face_sequence(std::index_sequence<Step...>)
{
    constexpr std::size_t last = sizeof...(Step) - 1u;
    return hal::sequence<fpu::operation::eltwise_di<fpu::EltwiseDi {
        .operation        = Config.operation,
        .dest_write       = Config.dest_write,
        .address_modifier = (Step == last) ? Config.final_mod : Config.body_mod,
        .src_a_row_offset = static_cast<std::uint32_t>(Step) * fpu::FPU_MATH_ROWS,
        .src_b_row_offset = Config.src_b_base_row + static_cast<std::uint32_t>(Step) * fpu::FPU_MATH_ROWS,
        .dest_row_offset  = static_cast<std::uint32_t>(Step) * fpu::FPU_MATH_ROWS,
        .clear_dvalid     = (Step == last) ? Config.final_clear : rwc::ClearDvalid::None,
    }>()...>;
}

extern "C" __attribute__((noinline, used)) void llk2_generated_di_face_replay()
{
    constexpr DiFaceSchedule schedule {
        .operation      = fpu::EltwiseOperation::Add,
        .dest_write     = fpu::DestWriteMode::Accumulate,
        .face_rows      = hal::register_geometry::ROWS_PER_FACE,
        .src_b_base_row = 16u,
        .body_mod       = rwc::addr_mod<0>,
        .final_mod      = rwc::addr_mod<1>,
        .final_clear    = rwc::ClearDvalid::Both,
    };
    constexpr auto body = build_di_face_sequence<schedule>(std::make_index_sequence<schedule.face_rows / fpu::FPU_MATH_ROWS> {});
    const auto image    = hal::replay::record<0u>(body);
    image.run();
}

extern "C" __attribute__((noinline, used)) void reference_llk2_generated_di_face_replay()
{
#if MATH_ROWS == 8
    TTI_REPLAY(0u, 2u, 0u, 0u, 0u, 1u);
    TTI_ELWADDDI(0u, 4u, 4u, 0u, 0u, 0u);
    TTI_ELWADDDI(3u, 4u, 6u, 2u, 1u, 2u);
    TTI_REPLAY(0u, 2u, 0u, 0u, 0u, 0u);
#elif MATH_ROWS == 4
    TTI_REPLAY(0u, 4u, 0u, 0u, 0u, 1u);
    TTI_ELWADDDI(0u, 4u, 4u, 0u, 0u, 0u);
    TTI_ELWADDDI(0u, 4u, 5u, 1u, 0u, 1u);
    TTI_ELWADDDI(0u, 4u, 6u, 2u, 0u, 2u);
    TTI_ELWADDDI(3u, 4u, 7u, 3u, 1u, 3u);
    TTI_REPLAY(0u, 4u, 0u, 0u, 0u, 0u);
#else
#error "Unexpected MATH_ROWS"
#endif
}

// -----------------------------------------------------------------------------
// MOP Template 1 programming with hal::fpu::operation::*
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void mop_fpu_program()
{
    constexpr auto replay_op = hal::replay::Range<0u, 15u> {}.operation();
    constexpr auto phase_op  = fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<4>}>();
    constexpr auto done_op   = fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<5>, .clear_dvalid = rwc::ClearDvalid::SrcA}>();
    constexpr auto config    = mop::outer<1u>(mop::inner<4u>(replay_op, phase_op)).last_outer(done_op);
    mop::program(config);
}

extern "C" __attribute__((noinline, used)) void reference_mop_fpu_program()
{
    volatile auto* regs = reinterpret_cast<volatile mop_config_regs_t*>(MOP_CFG_BASE);
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 1u;
    regs->BANK0_LOOP1_LEN         = 4u;
    regs->BANK0_LOOP_START_INSTR0 = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = TT_OP_REPLAY(0u, 15u, 0u, 0u, 0u, 0u);
    regs->BANK0_LOOP_INSTR1       = TT_OP_MVMUL(0u, 0u, 4u, 0u);
    regs->BANK0_LOOP0_LAST_INSTR  = TT_OP_MVMUL(1u, 0u, 5u, 0u);
    regs->BANK0_LOOP1_LAST_INSTR  = TT_OP_MVMUL(0u, 0u, 4u, 0u);
}
