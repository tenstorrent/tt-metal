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

#include "hal/mop.h"

namespace mop = hal::mop;

// Template 1 bank words: 0 = outer count, 1 = inner count, 2 = StartOp,
// 3 = EndOp0, 4 = EndOp1, 5 = LoopOp, 6 = LoopOp1, 7 = Loop0Last, 8 = Loop1Last.
// EndOp1 is written only with end ops; every other word is always written.
inline volatile mop_config_regs_t *reference_mop_regs()
{
    return reinterpret_cast<volatile mop_config_regs_t *>(MOP_CFG_BASE);
}

inline constexpr std::uint32_t OP_START      = 0x10001000;
inline constexpr std::uint32_t OP_END        = 0x10002000;
inline constexpr std::uint32_t OP_SECOND_END = 0x10003000;
inline constexpr std::uint32_t OP_BODY       = 0x10004000;
inline constexpr std::uint32_t OP_ALTERNATE  = 0x10005000;
inline constexpr std::uint32_t OP_LAST_OUTER = 0x10006000;
inline constexpr std::uint32_t OP_LAST_INNER = 0x10007000;

inline constexpr auto complete = mop::loop(4, OP_START, mop::loop(8, OP_BODY, OP_ALTERNATE), OP_END, OP_SECOND_END)
                                     .patch(mop::last_outer, OP_LAST_OUTER)
                                     .patch(mop::last_inner, OP_LAST_INNER);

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
    regs->BANK0_LOOP_START_INSTR0 = OP_START;
    regs->BANK0_LOOP_END_INSTR0   = OP_END;
    regs->BANK0_LOOP_END_INSTR1   = OP_SECOND_END;
    regs->BANK0_LOOP_INSTR0       = OP_BODY;
    regs->BANK0_LOOP_INSTR1       = OP_ALTERNATE;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_LAST_OUTER;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_LAST_INNER;
}

extern "C" __attribute__((noinline, used)) void program_body_only()
{
    mop::program(mop::loop(2, mop::loop(3, OP_BODY)));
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
    regs->BANK0_LOOP_INSTR0       = OP_BODY;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_BODY;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_BODY;
}

extern "C" __attribute__((noinline, used)) void program_alternate()
{
    mop::program(mop::loop(1, OP_START, mop::loop(2, OP_BODY, OP_ALTERNATE)));
}

extern "C" __attribute__((noinline, used)) void reference_program_alternate()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 1;
    regs->BANK0_LOOP1_LEN         = 2;
    regs->BANK0_LOOP_START_INSTR0 = OP_START;
    regs->BANK0_LOOP_END_INSTR0   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = OP_BODY;
    regs->BANK0_LOOP_INSTR1       = OP_ALTERNATE;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_ALTERNATE;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_ALTERNATE;
}

extern "C" __attribute__((noinline, used)) void program_end()
{
    mop::program(mop::loop(2, mop::loop(3, OP_BODY), OP_END));
}

extern "C" __attribute__((noinline, used)) void reference_program_end()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 2;
    regs->BANK0_LOOP1_LEN         = 3;
    regs->BANK0_LOOP_START_INSTR0 = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0   = OP_END;
    regs->BANK0_LOOP_END_INSTR1   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = OP_BODY;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_BODY;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_BODY;
}

extern "C" __attribute__((noinline, used)) void program_two_ends()
{
    mop::program(mop::loop(2, mop::loop(3, OP_BODY), OP_END, OP_SECOND_END));
}

extern "C" __attribute__((noinline, used)) void reference_program_two_ends()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 2;
    regs->BANK0_LOOP1_LEN         = 3;
    regs->BANK0_LOOP_START_INSTR0 = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0   = OP_END;
    regs->BANK0_LOOP_END_INSTR1   = OP_SECOND_END;
    regs->BANK0_LOOP_INSTR0       = OP_BODY;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_BODY;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_BODY;
}

extern "C" __attribute__((noinline, used)) void program_start_end()
{
    mop::program(mop::loop(2, OP_START, mop::loop(3, OP_BODY), OP_END));
}

extern "C" __attribute__((noinline, used)) void reference_program_start_end()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 2;
    regs->BANK0_LOOP1_LEN         = 3;
    regs->BANK0_LOOP_START_INSTR0 = OP_START;
    regs->BANK0_LOOP_END_INSTR0   = OP_END;
    regs->BANK0_LOOP_END_INSTR1   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = OP_BODY;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_BODY;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_BODY;
}

extern "C" __attribute__((noinline, used)) void program_patch_last_outer()
{
    mop::program(mop::loop(2, mop::loop(3, OP_BODY)).patch(mop::last_outer, OP_LAST_OUTER));
}

extern "C" __attribute__((noinline, used)) void reference_program_patch_last_outer()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 2;
    regs->BANK0_LOOP1_LEN         = 3;
    regs->BANK0_LOOP_START_INSTR0 = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = OP_BODY;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_LAST_OUTER;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_BODY;
}

// ---- SW Bank1 ----

extern "C" __attribute__((noinline, used)) void program_complete_bank1()
{
    mop::program(complete, mop::Bank::Bank1);
}

extern "C" __attribute__((noinline, used)) void reference_program_complete_bank1()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK1_LOOP0_LEN         = 4;
    regs->BANK1_LOOP1_LEN         = 8;
    regs->BANK1_LOOP_START_INSTR0 = OP_START;
    regs->BANK1_LOOP_END_INSTR0   = OP_END;
    regs->BANK1_LOOP_END_INSTR1   = OP_SECOND_END;
    regs->BANK1_LOOP_INSTR0       = OP_BODY;
    regs->BANK1_LOOP_INSTR1       = OP_ALTERNATE;
    regs->BANK1_LOOP0_LAST_INSTR  = OP_LAST_OUTER;
    regs->BANK1_LOOP1_LAST_INSTR  = OP_LAST_INNER;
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
    regs->BANK0_LOOP_START_INSTR0    = OP_START;
    regs->BANK0_LOOP_END_INSTR0      = OP_END;
    regs->BANK0_LOOP_END_INSTR1      = OP_SECOND_END;
    regs->BANK0_LOOP_INSTR0          = OP_BODY;
    regs->BANK0_LOOP_INSTR1          = OP_ALTERNATE;
    regs->BANK0_LOOP0_LAST_INSTR     = OP_LAST_OUTER;
    regs->BANK0_LOOP1_LAST_INSTR     = OP_LAST_INNER;
    regs->MOP_CONFIG                 = MOP_CONFIG_REGS__CONFIG__CFG_DONE_bm;
}

extern "C" __attribute__((noinline, used)) void program_queued_body_only()
{
    mop::program_queued(mop::loop(1023, mop::loop(1023, OP_BODY)));
}

extern "C" __attribute__((noinline, used)) void reference_program_queued_body_only()
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    regs->BANK0_LOOP0_LEN            = 1023;
    regs->BANK0_LOOP1_LEN            = 1023;
    regs->BANK0_LOOP_START_INSTR0    = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0      = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0          = OP_BODY;
    regs->BANK0_LOOP_INSTR1          = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR     = OP_BODY;
    regs->BANK0_LOOP1_LAST_INSTR     = OP_BODY;
    regs->MOP_CONFIG                 = MOP_CONFIG_REGS__CONFIG__CFG_DONE_bm;
}

// ---- Runtime counts & operations ----

extern "C" __attribute__((noinline, used)) void program_runtime_counts(const std::uint32_t outer, const std::uint32_t inner)
{
    mop::program(mop::loop(outer, OP_START, mop::loop(inner, OP_BODY), OP_END));
}

extern "C" __attribute__((noinline, used)) void reference_program_runtime_counts(const std::uint32_t outer, const std::uint32_t inner)
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = outer;
    regs->BANK0_LOOP1_LEN         = inner;
    regs->BANK0_LOOP_START_INSTR0 = OP_START;
    regs->BANK0_LOOP_END_INSTR0   = OP_END;
    regs->BANK0_LOOP_END_INSTR1   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = OP_BODY;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = OP_BODY;
    regs->BANK0_LOOP1_LAST_INSTR  = OP_BODY;
}

extern "C" __attribute__((noinline, used)) void program_runtime_operations(const std::uint32_t body, const std::uint32_t last_inner)
{
    mop::program(mop::loop(2, mop::loop(4, body)).patch(mop::last_inner, last_inner));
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

// ---- Updates (Bank0 & Bank1) ----

extern "C" __attribute__((noinline, used)) void update_inner_count_bank0(const std::uint32_t count)
{
    mop::update(mop::inner_count, count);
}

extern "C" __attribute__((noinline, used)) void reference_update_inner_count_bank0(const std::uint32_t count)
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG      = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP1_LEN = count;
}

extern "C" __attribute__((noinline, used)) void update_last_inner_bank1(const std::uint32_t operation)
{
    mop::update(mop::Bank::Bank1, mop::last_inner, operation);
}

extern "C" __attribute__((noinline, used)) void reference_update_last_inner_bank1(const std::uint32_t operation)
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG             = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK1_LOOP1_LAST_INSTR = operation;
}

extern "C" __attribute__((noinline, used)) void update_several_bank0(const std::uint32_t outer, const std::uint32_t operation)
{
    mop::update(mop::last_outer(operation), mop::outer_count(outer));
}

extern "C" __attribute__((noinline, used)) void reference_update_several_bank0(const std::uint32_t outer, const std::uint32_t operation)
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG             = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LAST_INSTR = operation;
    regs->BANK0_LOOP0_LEN        = outer;
}

extern "C" __attribute__((noinline, used)) void update_several_bank1(const std::uint32_t outer, const std::uint32_t inner)
{
    mop::update(mop::Bank::Bank1, mop::outer_count(outer), mop::inner_count(inner));
}

extern "C" __attribute__((noinline, used)) void reference_update_several_bank1(const std::uint32_t outer, const std::uint32_t inner)
{
    volatile mop_config_regs_t *regs = reference_mop_regs();
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG      = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK1_LOOP0_LEN = outer;
    regs->BANK1_LOOP1_LEN = inner;
}
