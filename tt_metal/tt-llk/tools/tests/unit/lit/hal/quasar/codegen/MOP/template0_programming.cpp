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
// Every if_clear shape is programmed across SW Bank0, SW Bank1, and HW queued modes.

#include <cstdint>

#include "hal/mop.h"

namespace mop = hal::mop;

// Template 0 bank words: 1 = flags (bit 0 InsnB, bit 1 InsnA1-3), 2 = InsnB,
// 3 = InsnA0, 4-6 = InsnA1-3, 7 = SkipA0, 8 = SkipB. Words of a disabled group
// are not written.
inline volatile mop_config_regs_t *reference_mop_regs()
{
    return reinterpret_cast<volatile mop_config_regs_t *>(MOP_CFG_BASE);
}

inline constexpr std::uint32_t OP_A0     = 0x10001000;
inline constexpr std::uint32_t OP_A1     = 0x10002000;
inline constexpr std::uint32_t OP_A2     = 0x10003000;
inline constexpr std::uint32_t OP_A3     = 0x10004000;
inline constexpr std::uint32_t OP_B      = 0x10005000;
inline constexpr std::uint32_t OP_SKIP_A = 0x10006000;
inline constexpr std::uint32_t OP_SKIP_B = 0x10007000;

// ---- SW Bank0 (default) ----

extern "C" __attribute__((noinline, used)) void program_a0_bank0()
{
    mop::program(mop::foreach_mask_bit(mop::if_clear(OP_A0)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG             = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN        = 0;
    regs->BANK0_LOOP_END_INSTR0  = OP_A0;
    regs->BANK0_LOOP0_LAST_INSTR = TT_OP_NOP;
}

extern "C" __attribute__((noinline, used)) void program_a0_otherwise_bank0()
{
    mop::program(mop::foreach_mask_bit(mop::if_clear(OP_A0), mop::otherwise(OP_SKIP_A)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_otherwise_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG             = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN        = 0;
    regs->BANK0_LOOP_END_INSTR0  = OP_A0;
    regs->BANK0_LOOP0_LAST_INSTR = OP_SKIP_A;
}

extern "C" __attribute__((noinline, used)) void program_a0_b_bank0()
{
    mop::program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_B)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_b_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN         = 1;
    regs->BANK0_LOOP_START_INSTR0 = OP_B;
    regs->BANK0_LOOP_END_INSTR0   = OP_A0;
    regs->BANK0_LOOP0_LAST_INSTR  = TT_OP_NOP;
    regs->BANK0_LOOP1_LAST_INSTR  = TT_OP_NOP;
}

extern "C" __attribute__((noinline, used)) void program_a0_b_otherwise_bank0()
{
    mop::program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_B), mop::otherwise(OP_SKIP_A, OP_SKIP_B)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_b_otherwise_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN         = 1;
    regs->BANK0_LOOP_START_INSTR0 = OP_B;
    regs->BANK0_LOOP_END_INSTR0   = OP_A0;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_SKIP_A;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_SKIP_B;
}

extern "C" __attribute__((noinline, used)) void program_a0_a3_bank0()
{
    mop::program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_A1, OP_A2, OP_A3)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_a3_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG             = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN        = 2;
    regs->BANK0_LOOP_END_INSTR0  = OP_A0;
    regs->BANK0_LOOP_END_INSTR1  = OP_A1;
    regs->BANK0_LOOP_INSTR0      = OP_A2;
    regs->BANK0_LOOP_INSTR1      = OP_A3;
    regs->BANK0_LOOP0_LAST_INSTR = TT_OP_NOP;
}

extern "C" __attribute__((noinline, used)) void program_a0_a3_otherwise_bank0()
{
    mop::program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_A1, OP_A2, OP_A3), mop::otherwise(OP_SKIP_A)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_a3_otherwise_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG             = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN        = 2;
    regs->BANK0_LOOP_END_INSTR0  = OP_A0;
    regs->BANK0_LOOP_END_INSTR1  = OP_A1;
    regs->BANK0_LOOP_INSTR0      = OP_A2;
    regs->BANK0_LOOP_INSTR1      = OP_A3;
    regs->BANK0_LOOP0_LAST_INSTR = OP_SKIP_A;
}

extern "C" __attribute__((noinline, used)) void program_a0_a3_b_bank0()
{
    mop::program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_A1, OP_A2, OP_A3, OP_B)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_a3_b_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN         = 3;
    regs->BANK0_LOOP_START_INSTR0 = OP_B;
    regs->BANK0_LOOP_END_INSTR0   = OP_A0;
    regs->BANK0_LOOP_END_INSTR1   = OP_A1;
    regs->BANK0_LOOP_INSTR0       = OP_A2;
    regs->BANK0_LOOP_INSTR1       = OP_A3;
    regs->BANK0_LOOP0_LAST_INSTR  = TT_OP_NOP;
    regs->BANK0_LOOP1_LAST_INSTR  = TT_OP_NOP;
}

extern "C" __attribute__((noinline, used)) void program_a0_a3_b_otherwise_bank0()
{
    mop::program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_A1, OP_A2, OP_A3, OP_B), mop::otherwise(OP_SKIP_A, OP_SKIP_B)));
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_a3_b_otherwise_bank0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN         = 3;
    regs->BANK0_LOOP_START_INSTR0 = OP_B;
    regs->BANK0_LOOP_END_INSTR0   = OP_A0;
    regs->BANK0_LOOP_END_INSTR1   = OP_A1;
    regs->BANK0_LOOP_INSTR0       = OP_A2;
    regs->BANK0_LOOP_INSTR1       = OP_A3;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_SKIP_A;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_SKIP_B;
}

// ---- SW Bank1 ----

extern "C" __attribute__((noinline, used)) void program_a0_a3_b_otherwise_bank1()
{
    mop::program(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_A1, OP_A2, OP_A3, OP_B), mop::otherwise(OP_SKIP_A, OP_SKIP_B)), mop::Bank::Bank1);
}

extern "C" __attribute__((noinline, used)) void reference_program_a0_a3_b_otherwise_bank1()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK1_LOOP1_LEN         = 3;
    regs->BANK1_LOOP_START_INSTR0 = OP_B;
    regs->BANK1_LOOP_END_INSTR0   = OP_A0;
    regs->BANK1_LOOP_END_INSTR1   = OP_A1;
    regs->BANK1_LOOP_INSTR0       = OP_A2;
    regs->BANK1_LOOP_INSTR1       = OP_A3;
    regs->BANK1_LOOP0_LAST_INSTR  = OP_SKIP_A;
    regs->BANK1_LOOP1_LAST_INSTR  = OP_SKIP_B;
}

// ---- HW automatic handoff (program_queued) ----

extern "C" __attribute__((noinline, used)) void program_queued_a0()
{
    mop::program_queued(mop::foreach_mask_bit(mop::if_clear(OP_A0)));
}

extern "C" __attribute__((noinline, used)) void reference_program_queued_a0()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    regs->BANK0_LOOP1_LEN            = 0;
    regs->BANK0_LOOP_END_INSTR0      = OP_A0;
    regs->BANK0_LOOP0_LAST_INSTR     = TT_OP_NOP;
    regs->MOP_CONFIG                 = MOP_CONFIG_REGS__CONFIG__CFG_DONE_bm;
}

extern "C" __attribute__((noinline, used)) void program_queued_a0_a3_b_otherwise()
{
    mop::program_queued(mop::foreach_mask_bit(mop::if_clear(OP_A0, OP_A1, OP_A2, OP_A3, OP_B), mop::otherwise(OP_SKIP_A, OP_SKIP_B)));
}

extern "C" __attribute__((noinline, used)) void reference_program_queued_a0_a3_b_otherwise()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    regs->BANK0_LOOP1_LEN            = 3;
    regs->BANK0_LOOP_START_INSTR0    = OP_B;
    regs->BANK0_LOOP_END_INSTR0      = OP_A0;
    regs->BANK0_LOOP_END_INSTR1      = OP_A1;
    regs->BANK0_LOOP_INSTR0          = OP_A2;
    regs->BANK0_LOOP_INSTR1          = OP_A3;
    regs->BANK0_LOOP0_LAST_INSTR     = OP_SKIP_A;
    regs->BANK0_LOOP1_LAST_INSTR     = OP_SKIP_B;
    regs->MOP_CONFIG                 = MOP_CONFIG_REGS__CONFIG__CFG_DONE_bm;
}

// ---- Runtime operations ----

extern "C" __attribute__((noinline, used)) void program_runtime_operations(const std::uint32_t a0, const std::uint32_t mid, const std::uint32_t skip_a0)
{
    mop::program(mop::foreach_mask_bit(mop::if_clear(a0, mid, mid, mid), mop::otherwise(skip_a0)));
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
