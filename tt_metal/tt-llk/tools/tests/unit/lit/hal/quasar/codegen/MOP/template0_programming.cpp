// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %s -o %t.o
// RUN: %{quasar_objdump} -drz %t.o > %t.dump
// RUN: %{quasar_compare_codegen} %t.dump
// clang-format on

// Compare each HAL function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

#include <cstdint>

#include "hal/mop.h"
#include "hal/replay.h"

namespace mop = hal::mop;

// Template 0 bank words: 1 = flags (bit 0 InsnB, bit 1 InsnA1-3), 2 = InsnB,
// 3 = InsnA0, 4-6 = InsnA1-3, 7 = SkipA0, 8 = SkipB.
inline volatile mop_config_regs_t *reference_mop_regs()
{
    return reinterpret_cast<volatile mop_config_regs_t *>(MOP_CFG_BASE);
}

inline constexpr auto OP_A0     = hal::replay::Range<0, 2> {}.operation();
inline constexpr auto OP_A1     = hal::replay::Range<2, 2> {}.operation();
inline constexpr auto OP_A2     = hal::replay::Range<4, 2> {}.operation();
inline constexpr auto OP_A3     = hal::replay::Range<6, 2> {}.operation();
inline constexpr auto OP_B      = hal::replay::Range<8, 2> {}.operation();
inline constexpr auto OP_SKIP_A = hal::replay::Range<10, 2> {}.operation();
inline constexpr auto OP_SKIP_B = hal::replay::Range<12, 2> {}.operation();

inline constexpr mop::Slot<mop::MopTemplate::Template0> MASK {};
inline constexpr mop::Slot<mop::MopTemplate::Template0, mop::Bank::Bank1> MASK_BANK1 {};
inline constexpr mop::Queue<mop::MopTemplate::Template0> MASK_QUEUE {};

extern "C" __attribute__((noinline, used)) void program_a0_bank0()
{
    MASK.program(mop::foreach_mask_bit(mop::if_clear(OP_A0)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG             = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN        = 0;
    regs->BANK0_LOOP_END_INSTR0  = OP_A0.word;
    regs->BANK0_LOOP0_LAST_INSTR = TT_OP_NOP;
}

extern "C" __attribute__((noinline, used)) void program_a0_otherwise_bank0()
{
    MASK.program(mop::foreach_mask_bit(mop::if_clear(OP_A0), mop::otherwise(OP_SKIP_A)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_otherwise_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG             = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN        = 0;
    regs->BANK0_LOOP_END_INSTR0  = OP_A0.word;
    regs->BANK0_LOOP0_LAST_INSTR = OP_SKIP_A.word;
}

extern "C" __attribute__((noinline, used)) void program_a0_b_bank0()
{
    MASK.program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_B)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_b_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN         = 1;
    regs->BANK0_LOOP_START_INSTR0 = OP_B.word;
    regs->BANK0_LOOP_END_INSTR0   = OP_A0.word;
    regs->BANK0_LOOP0_LAST_INSTR  = TT_OP_NOP;
    regs->BANK0_LOOP1_LAST_INSTR  = TT_OP_NOP;
}

extern "C" __attribute__((noinline, used)) void program_a0_b_otherwise_bank0()
{
    MASK.program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_B), mop::otherwise(OP_SKIP_A, OP_SKIP_B)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_b_otherwise_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN         = 1;
    regs->BANK0_LOOP_START_INSTR0 = OP_B.word;
    regs->BANK0_LOOP_END_INSTR0   = OP_A0.word;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_SKIP_A.word;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_SKIP_B.word;
}

extern "C" __attribute__((noinline, used)) void program_a0_a3_bank0()
{
    MASK.program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_A1, OP_A2, OP_A3)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_a3_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG             = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN        = 2;
    regs->BANK0_LOOP_END_INSTR0  = OP_A0.word;
    regs->BANK0_LOOP_END_INSTR1  = OP_A1.word;
    regs->BANK0_LOOP_INSTR0      = OP_A2.word;
    regs->BANK0_LOOP_INSTR1      = OP_A3.word;
    regs->BANK0_LOOP0_LAST_INSTR = TT_OP_NOP;
}

extern "C" __attribute__((noinline, used)) void program_a0_a3_otherwise_bank0()
{
    MASK.program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_A1, OP_A2, OP_A3), mop::otherwise(OP_SKIP_A)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_a3_otherwise_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG             = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN        = 2;
    regs->BANK0_LOOP_END_INSTR0  = OP_A0.word;
    regs->BANK0_LOOP_END_INSTR1  = OP_A1.word;
    regs->BANK0_LOOP_INSTR0      = OP_A2.word;
    regs->BANK0_LOOP_INSTR1      = OP_A3.word;
    regs->BANK0_LOOP0_LAST_INSTR = OP_SKIP_A.word;
}

extern "C" __attribute__((noinline, used)) void program_a0_a3_b_bank0()
{
    MASK.program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_A1, OP_A2, OP_A3, OP_B)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_a3_b_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN         = 3;
    regs->BANK0_LOOP_START_INSTR0 = OP_B.word;
    regs->BANK0_LOOP_END_INSTR0   = OP_A0.word;
    regs->BANK0_LOOP_END_INSTR1   = OP_A1.word;
    regs->BANK0_LOOP_INSTR0       = OP_A2.word;
    regs->BANK0_LOOP_INSTR1       = OP_A3.word;
    regs->BANK0_LOOP0_LAST_INSTR  = TT_OP_NOP;
    regs->BANK0_LOOP1_LAST_INSTR  = TT_OP_NOP;
}

extern "C" __attribute__((noinline, used)) void program_a0_a3_b_otherwise_bank0()
{
    MASK.program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_A1, OP_A2, OP_A3, OP_B), mop::otherwise(OP_SKIP_A, OP_SKIP_B)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_a3_b_otherwise_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN         = 3;
    regs->BANK0_LOOP_START_INSTR0 = OP_B.word;
    regs->BANK0_LOOP_END_INSTR0   = OP_A0.word;
    regs->BANK0_LOOP_END_INSTR1   = OP_A1.word;
    regs->BANK0_LOOP_INSTR0       = OP_A2.word;
    regs->BANK0_LOOP_INSTR1       = OP_A3.word;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_SKIP_A.word;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_SKIP_B.word;
}

extern "C" __attribute__((noinline, used)) void program_a0_a3_b_otherwise_bank1()
{
    constexpr auto body = mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_A1, OP_A2, OP_A3, OP_B), mop::otherwise(OP_SKIP_A, OP_SKIP_B));
    MASK_BANK1.program(body);
    MASK_BANK1.run<9, 0x145u>();
    hal::run(MASK_BANK1.operation<9, 0x145u, mop::MaskHigh::Preset>());
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_a3_b_otherwise_bank1()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK1_LOOP1_LEN         = 3;
    regs->BANK1_LOOP_START_INSTR0 = OP_B.word;
    regs->BANK1_LOOP_END_INSTR0   = OP_A0.word;
    regs->BANK1_LOOP_END_INSTR1   = OP_A1.word;
    regs->BANK1_LOOP_INSTR0       = OP_A2.word;
    regs->BANK1_LOOP_INSTR1       = OP_A3.word;
    regs->BANK1_LOOP0_LAST_INSTR  = OP_SKIP_A.word;
    regs->BANK1_LOOP1_LAST_INSTR  = OP_SKIP_B.word;
    TTI_MOP_CFG(0x1u);
    TTI_MOP(0, 1, 8, 0x45u);
    TTI_MOP(0, 1, 8, 0x45u);
}

extern "C" __attribute__((noinline, used)) void program_queued_a0()
{
    MASK_QUEUE.program(mop::foreach_mask_bit(mop::if_clear(OP_A0)));
    MASK_QUEUE.run<4, 0u, mop::MaskHigh::Auto, mop::BankAction::Keep>();
    hal::run(MASK_QUEUE.operation<4>());
}

extern "C" __attribute__((noinline, used)) void reference_program_queued_a0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    regs->BANK0_LOOP1_LEN            = 0;
    regs->BANK0_LOOP_END_INSTR0      = OP_A0.word;
    regs->BANK0_LOOP0_LAST_INSTR     = TT_OP_NOP;
    regs->MOP_CONFIG                 = MOP_CONFIG_REGS__CONFIG__CFG_DONE_bm;
    TTI_MOP(0, 0, 3, 0);
    TTI_MOP(0, 1, 3, 0);
}

extern "C" __attribute__((noinline, used)) void program_queued_a0_a3_b_otherwise()
{
    MASK_QUEUE.program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_A1, OP_A2, OP_A3, OP_B), mop::otherwise(OP_SKIP_A, OP_SKIP_B)));
}

extern "C" __attribute__((noinline, used)) void reference_program_queued_a0_a3_b_otherwise()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    regs->BANK0_LOOP1_LEN            = 3;
    regs->BANK0_LOOP_START_INSTR0    = OP_B.word;
    regs->BANK0_LOOP_END_INSTR0      = OP_A0.word;
    regs->BANK0_LOOP_END_INSTR1      = OP_A1.word;
    regs->BANK0_LOOP_INSTR0          = OP_A2.word;
    regs->BANK0_LOOP_INSTR1          = OP_A3.word;
    regs->BANK0_LOOP0_LAST_INSTR     = OP_SKIP_A.word;
    regs->BANK0_LOOP1_LAST_INSTR     = OP_SKIP_B.word;
    regs->MOP_CONFIG                 = MOP_CONFIG_REGS__CONFIG__CFG_DONE_bm;
}

extern "C" __attribute__((noinline, used)) void program_runtime_operations(hal::Operation a0, hal::Operation mid, hal::Operation skip_a0)
{
    MASK.program(mop::foreach_mask_bit(mop::if_clear(a0, mid, mid, mid), mop::otherwise(skip_a0)));
}

extern "C" __attribute__((noinline, used)) void reference_program_runtime_operations(
    const std::uint32_t a0, const std::uint32_t mid, const std::uint32_t skip_a0)
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG             = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN        = 2;
    regs->BANK0_LOOP_END_INSTR0  = a0;
    regs->BANK0_LOOP_END_INSTR1  = mid;
    regs->BANK0_LOOP_INSTR0      = mid;
    regs->BANK0_LOOP_INSTR1      = mid;
    regs->BANK0_LOOP0_LAST_INSTR = skip_a0;
}
