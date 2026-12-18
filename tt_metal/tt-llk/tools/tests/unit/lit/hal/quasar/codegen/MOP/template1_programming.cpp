// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %s -o %t.o
// RUN: %{quasar_objdump} -drz %t.o > %t.dump
// RUN: %{quasar_compare_codegen} %t.dump
// clang-format on

// Compare each HAL function with its adjacent reference_ function. Disable
// identical-code folding so both bodies are emitted independently.

#include <cstdint>

#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/rwc/addr_mod.h"

namespace fpu = hal::fpu;
namespace mop = hal::mop;
namespace rwc = hal::rwc;

// Template 1 bank words: 0 = outer count, 1 = inner count, 2 = StartOp,
// 3 = EndOp0, 4 = EndOp1, 5 = LoopOp, 6 = LoopOp1, 7 = Loop0Last, 8 = Loop1Last.
// EndOp1 is written only with end ops; every other word is always written.
inline volatile mop_config_regs_t *reference_mop_regs()
{
    return reinterpret_cast<volatile mop_config_regs_t *>(MOP_CFG_BASE);
}

inline constexpr auto OP_START      = fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<0>}>();
inline constexpr auto OP_END        = fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<1>}>();
inline constexpr auto OP_SECOND_END = fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<2>}>();
inline constexpr auto OP_BODY       = hal::replay::Range<0, 15> {}.operation();
inline constexpr auto OP_ALTERNATE  = fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<4>}>();
inline constexpr auto OP_LAST_OUTER = fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<5>, .clear_dvalid = rwc::ClearDvalid::SrcA}>();
inline constexpr auto OP_LAST_INNER = fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<5>, .clear_dvalid = rwc::ClearDvalid::SrcB}>();

static_assert(OP_ALTERNATE == TT_OP_MVMUL(0, 0, 4, 0));
static_assert(OP_LAST_OUTER == TT_OP_MVMUL(1, 0, 5, 0));
static_assert(OP_LAST_INNER == TT_OP_MVMUL(2, 0, 5, 0));

inline constexpr auto complete =
    mop::outer<4>(OP_START, mop::inner<8>(OP_BODY, OP_ALTERNATE), OP_END, OP_SECOND_END).last_outer(OP_LAST_OUTER).last_inner(OP_LAST_INNER);

// ---- SW Bank0 (default) ----

extern "C" __attribute__((noinline, used)) void program_complete_bank0()
{
    mop::program(complete);
}

extern "C" __attribute__((noinline, used)) void reference_program_complete_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 4;
    regs->BANK0_LOOP1_LEN         = 8;
    regs->BANK0_LOOP_START_INSTR0 = OP_START.word;
    regs->BANK0_LOOP_END_INSTR0   = OP_END.word;
    regs->BANK0_LOOP_END_INSTR1   = OP_SECOND_END.word;
    regs->BANK0_LOOP_INSTR0       = OP_BODY.word;
    regs->BANK0_LOOP_INSTR1       = OP_ALTERNATE.word;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_LAST_OUTER.word;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_LAST_INNER.word;
}

extern "C" __attribute__((noinline, used)) void program_body_only()
{
    mop::program(mop::outer<2>(mop::inner<3>(OP_BODY)));
}

extern "C" __attribute__((noinline, used)) void reference_program_body_only()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 2;
    regs->BANK0_LOOP1_LEN         = 3;
    regs->BANK0_LOOP_START_INSTR0 = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = OP_BODY.word;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_BODY.word;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_BODY.word;
}

extern "C" __attribute__((noinline, used)) void program_alternate()
{
    mop::program(mop::outer<1>(OP_START, mop::inner<2>(OP_BODY, OP_ALTERNATE)));
}

extern "C" __attribute__((noinline, used)) void reference_program_alternate()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 1;
    regs->BANK0_LOOP1_LEN         = 2;
    regs->BANK0_LOOP_START_INSTR0 = OP_START.word;
    regs->BANK0_LOOP_END_INSTR0   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = OP_BODY.word;
    regs->BANK0_LOOP_INSTR1       = OP_ALTERNATE.word;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_ALTERNATE.word;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_ALTERNATE.word;
}

extern "C" __attribute__((noinline, used)) void program_end()
{
    mop::program(mop::outer<2>(mop::inner<3>(OP_BODY), OP_END));
}

extern "C" __attribute__((noinline, used)) void reference_program_end()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 2;
    regs->BANK0_LOOP1_LEN         = 3;
    regs->BANK0_LOOP_START_INSTR0 = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0   = OP_END.word;
    regs->BANK0_LOOP_END_INSTR1   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = OP_BODY.word;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_BODY.word;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_BODY.word;
}

extern "C" __attribute__((noinline, used)) void program_two_ends()
{
    mop::program(mop::outer<2>(mop::inner<3>(OP_BODY), OP_END, OP_SECOND_END));
}

extern "C" __attribute__((noinline, used)) void reference_program_two_ends()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 2;
    regs->BANK0_LOOP1_LEN         = 3;
    regs->BANK0_LOOP_START_INSTR0 = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0   = OP_END.word;
    regs->BANK0_LOOP_END_INSTR1   = OP_SECOND_END.word;
    regs->BANK0_LOOP_INSTR0       = OP_BODY.word;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_BODY.word;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_BODY.word;
}

extern "C" __attribute__((noinline, used)) void program_start_end()
{
    mop::program(mop::outer<2>(OP_START, mop::inner<3>(OP_BODY), OP_END));
}

extern "C" __attribute__((noinline, used)) void reference_program_start_end()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 2;
    regs->BANK0_LOOP1_LEN         = 3;
    regs->BANK0_LOOP_START_INSTR0 = OP_START.word;
    regs->BANK0_LOOP_END_INSTR0   = OP_END.word;
    regs->BANK0_LOOP_END_INSTR1   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = OP_BODY.word;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_BODY.word;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_BODY.word;
}

extern "C" __attribute__((noinline, used)) void program_last_outer()
{
    mop::program(mop::outer<2>(mop::inner<3>(OP_BODY)).last_outer(OP_LAST_OUTER));
}

extern "C" __attribute__((noinline, used)) void reference_program_last_outer()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 2;
    regs->BANK0_LOOP1_LEN         = 3;
    regs->BANK0_LOOP_START_INSTR0 = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = OP_BODY.word;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_LAST_OUTER.word;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_BODY.word;
}

// ---- SW Bank1 ----

extern "C" __attribute__((noinline, used)) void program_complete_bank1(const std::uint32_t inner)
{
    const auto program = mop::program<mop::Bank::Bank1>(complete);
    program.run();
    program.run({.inner = inner});
    hal::run(program.operation({.outer = 2}));
}

extern "C" __attribute__((noinline, used)) void reference_program_complete_bank1(const std::uint32_t inner)
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK1_LOOP0_LEN         = 4;
    regs->BANK1_LOOP1_LEN         = 8;
    regs->BANK1_LOOP_START_INSTR0 = OP_START.word;
    regs->BANK1_LOOP_END_INSTR0   = OP_END.word;
    regs->BANK1_LOOP_END_INSTR1   = OP_SECOND_END.word;
    regs->BANK1_LOOP_INSTR0       = OP_BODY.word;
    regs->BANK1_LOOP_INSTR1       = OP_ALTERNATE.word;
    regs->BANK1_LOOP0_LAST_INSTR  = OP_LAST_OUTER.word;
    regs->BANK1_LOOP1_LAST_INSTR  = OP_LAST_INNER.word;
    TTI_MOP(1, 1, 0, 0);
    TT_MOP(1, 1, 0, inner);
    TTI_MOP(1, 1, 0, 2u << 9);
}

// ---- HW automatic handoff (program_queued) ----

extern "C" __attribute__((noinline, used)) void program_queued_complete()
{
    mop::program_queued(complete);
}

extern "C" __attribute__((noinline, used)) void reference_program_queued_complete()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    regs->BANK0_LOOP0_LEN            = 4;
    regs->BANK0_LOOP1_LEN            = 8;
    regs->BANK0_LOOP_START_INSTR0    = OP_START.word;
    regs->BANK0_LOOP_END_INSTR0      = OP_END.word;
    regs->BANK0_LOOP_END_INSTR1      = OP_SECOND_END.word;
    regs->BANK0_LOOP_INSTR0          = OP_BODY.word;
    regs->BANK0_LOOP_INSTR1          = OP_ALTERNATE.word;
    regs->BANK0_LOOP0_LAST_INSTR     = OP_LAST_OUTER.word;
    regs->BANK0_LOOP1_LAST_INSTR     = OP_LAST_INNER.word;
    regs->MOP_CONFIG                 = MOP_CONFIG_REGS__CONFIG__CFG_DONE_bm;
}

extern "C" __attribute__((noinline, used)) void program_queued_body_only()
{
    mop::program_queued(mop::outer<1023>(mop::inner<1023>(OP_BODY)));
}

extern "C" __attribute__((noinline, used)) void reference_program_queued_body_only()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    regs->BANK0_LOOP0_LEN            = 1023;
    regs->BANK0_LOOP1_LEN            = 1023;
    regs->BANK0_LOOP_START_INSTR0    = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0      = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0          = OP_BODY.word;
    regs->BANK0_LOOP_INSTR1          = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR     = OP_BODY.word;
    regs->BANK0_LOOP1_LAST_INSTR     = OP_BODY.word;
    regs->MOP_CONFIG                 = MOP_CONFIG_REGS__CONFIG__CFG_DONE_bm;
}

// ---- Reuse a queued program with live overrides, then release it ----

extern "C" __attribute__((noinline, used)) void reuse_queued(hal::Operation body, const std::uint32_t inner)
{
    const auto program = mop::program_queued(mop::outer<2>(mop::inner<4>(body)));
    program.run<mop::BankAction::Keep>({.inner = inner});
    hal::run(program.operation<mop::BankAction::Keep>({.outer = 3}));
    program.run<mop::BankAction::Release>();
}

extern "C" __attribute__((noinline, used)) void reference_reuse_queued(const std::uint32_t body, const std::uint32_t inner)
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    regs->BANK0_LOOP0_LEN            = 2;
    regs->BANK0_LOOP1_LEN            = 4;
    regs->BANK0_LOOP_START_INSTR0    = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0      = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0          = body;
    regs->BANK0_LOOP_INSTR1          = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR     = body;
    regs->BANK0_LOOP1_LAST_INSTR     = body;
    regs->MOP_CONFIG                 = MOP_CONFIG_REGS__CONFIG__CFG_DONE_bm;
    TT_MOP(1, 0, 0, inner);
    TTI_MOP(1, 0, 0, 3u << 9);
    TTI_MOP(1, 1, 0, 0);
}

extern "C" __attribute__((noinline, used)) void program_runtime_operations(hal::Operation body, hal::Operation last_inner)
{
    mop::program(mop::outer<2>(mop::inner<4>(body)).last_inner(last_inner));
}

extern "C" __attribute__((noinline, used)) void reference_program_runtime_operations(const std::uint32_t body, const std::uint32_t last_inner)
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 2;
    regs->BANK0_LOOP1_LEN         = 4;
    regs->BANK0_LOOP_START_INSTR0 = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = body;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = body;
    regs->BANK0_LOOP1_LAST_INSTR  = last_inner;
}

// Matmul with static reuse: the final MVMUL clears SrcA instead of advancing the fidelity phase.
extern "C" __attribute__((noinline, used)) void program_matmul()
{
    constexpr auto image = hal::replay::Range<0, 15> {};
    constexpr auto body  = mop::outer<1>(mop::inner<2>(image.operation(), fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<4>}>()))
                              .last_outer(fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<5>, .clear_dvalid = rwc::ClearDvalid::SrcA}>());
    mop::program(body);
}

extern "C" __attribute__((noinline, used)) void reference_program_matmul()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 1;
    regs->BANK0_LOOP1_LEN         = 2;
    regs->BANK0_LOOP_START_INSTR0 = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = TT_OP_REPLAY(0, 15, 0, 0, 0, 0);
    regs->BANK0_LOOP_INSTR1       = TT_OP_MVMUL(0, 0, 4, 0);
    regs->BANK0_LOOP0_LAST_INSTR  = TT_OP_MVMUL(1, 0, 5, 0);
    regs->BANK0_LOOP1_LAST_INSTR  = TT_OP_MVMUL(0, 0, 4, 0);
}
