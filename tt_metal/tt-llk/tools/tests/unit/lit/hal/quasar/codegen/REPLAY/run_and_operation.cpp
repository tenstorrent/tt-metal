// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/t1_math.cpp -o %t/t1_math.o
// RUN: %{quasar_objdump} -drz %t/t1_math.o > %t/t1_math.dump
// RUN: %{quasar_compare_codegen} %t/t1_math.dump
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/t0_unpack.cpp -o %t/t0_unpack.o
// RUN: %{quasar_objdump} -drz %t/t0_unpack.o > %t/t0_unpack.dump
// RUN: %{quasar_compare_codegen} %t/t0_unpack.dump
// RUN: %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/t2_pack.cpp -o %t/t2_pack.o
// RUN: %{quasar_objdump} -drz %t/t2_pack.o > %t/t2_pack.dump
// RUN: %{quasar_compare_codegen} %t/t2_pack.dump
// RUN: %{quasar_tensix_compile} -DCOMPILE_FOR_TRISC=3 -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/t3_sfpu.cpp -o %t/t3_sfpu.o
// RUN: %{quasar_objdump} -drz %t/t3_sfpu.o > %t/t3_sfpu.dump
// RUN: %{quasar_compare_codegen} %t/t3_sfpu.dump
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/asserts_t1.cpp -o %t/asserts_t1.o
// RUN: %{quasar_objdump} -d %t/asserts_t1.o | FileCheck %s --check-prefix=ASSERT_T1
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -DENABLE_LLK_ASSERT -c %t/asserts_t0.cpp -o %t/asserts_t0.o
// RUN: %{quasar_objdump} -d %t/asserts_t0.o | FileCheck %s --check-prefix=ASSERT_T0
// RUN: %{quasar_tensix_compile} %{quasar_pack_thread} -DENABLE_LLK_ASSERT -c %t/asserts_t2.cpp -o %t/asserts_t2.o
// RUN: %{quasar_objdump} -d %t/asserts_t2.o | FileCheck %s --check-prefix=ASSERT_T2
// clang-format on

// Compare each HAL function with its adjacent reference_ function. Disable
// identical-code folding so both bodies are emitted independently.
// Quasar REPLAY operands are (start_idx, len, last, set_mutex, execute_while_loading, load_mode).

//--- t1_math.cpp
#include <cstdint>

#include "hal/mop.h"
#include "hal/replay.h"
#include "t6_mop_config_map.h"
#include "tt_t6_trisc_map.h"

namespace mop    = hal::mop;
namespace replay = hal::replay;

extern "C" __attribute__((noinline, used)) void run_full_bank()
{
    replay::run({0, 32});
}

extern "C" __attribute__((noinline, used)) void reference_run_full_bank()
{
    TTI_REPLAY(0 /*start_idx*/, 32 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) void run_last_slot()
{
    replay::run({31, 1});
}

extern "C" __attribute__((noinline, used)) void reference_run_last_slot()
{
    TTI_REPLAY(31 /*start_idx*/, 1 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) void run_release_bank()
{
    replay::run<replay::BankAction::Release>({0, 16});
}

extern "C" __attribute__((noinline, used)) void reference_run_release_bank()
{
    TTI_REPLAY(0 /*start_idx*/, 16 /*len*/, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) void run_lock_for_mmio()
{
    replay::run<replay::BankAction::LockForMmio>({0, 16});
}

extern "C" __attribute__((noinline, used)) void reference_run_lock_for_mmio()
{
    TTI_REPLAY(0 /*start_idx*/, 16 /*len*/, 0 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) void run_release_and_lock_for_mmio()
{
    replay::run<replay::BankAction::ReleaseAndLockForMmio>({0, 16});
}

extern "C" __attribute__((noinline, used)) void reference_run_release_and_lock_for_mmio()
{
    TTI_REPLAY(0 /*start_idx*/, 16 /*len*/, 1 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) void run_runtime_count(const std::uint32_t count)
{
    replay::run({5, count});
}

extern "C" __attribute__((noinline, used)) void reference_run_runtime_count(const std::uint32_t count)
{
    TT_REPLAY(5 /*start_idx*/, count, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) void run_runtime_start(const std::uint32_t start)
{
    replay::run({start, 5});
}

extern "C" __attribute__((noinline, used)) void reference_run_runtime_start(const std::uint32_t start)
{
    TT_REPLAY(start, 5 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t operation_max_count()
{
    return replay::operation({4, 28});
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_operation_max_count()
{
    return TT_OP_REPLAY(4 /*start_idx*/, 28 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t operation_last_slot_release()
{
    return replay::operation<replay::BankAction::Release>({31, 1});
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_operation_last_slot_release()
{
    return TT_OP_REPLAY(31 /*start_idx*/, 1 /*len*/, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t operation_lock_for_mmio()
{
    return replay::operation<replay::BankAction::LockForMmio>({4, 8});
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_operation_lock_for_mmio()
{
    return TT_OP_REPLAY(4 /*start_idx*/, 8 /*len*/, 0 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t operation_release_and_lock_for_mmio()
{
    return replay::operation<replay::BankAction::ReleaseAndLockForMmio>({4, 8});
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_operation_release_and_lock_for_mmio()
{
    return TT_OP_REPLAY(4 /*start_idx*/, 8 /*len*/, 1 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t operation_runtime(const std::uint32_t start, const std::uint32_t count)
{
    return replay::operation({start, count});
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_operation_runtime(const std::uint32_t start, const std::uint32_t count)
{
    return TT_OP_REPLAY(start, count, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

// An encoded replay operation composes directly into a MOP Template 1 body.
inline constexpr replay::BufferRange row_epilogue {16, 2};

extern "C" __attribute__((noinline, used)) void program_mop_with_replay()
{
    mop::program(mop::loop(1, mop::loop(4, replay::operation(row_epilogue))));
}

extern "C" __attribute__((noinline, used)) void reference_program_mop_with_replay()
{
    constexpr std::uint32_t replay_op = TT_OP_REPLAY(16 /*start_idx*/, 2 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);

    hal::sync::wait::mop_expander_idle();
    auto *const regs              = reinterpret_cast<volatile mop_config_regs_t *>(MOP_CFG_BASE);
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 1u;
    regs->BANK0_LOOP1_LEN         = 4u;
    regs->BANK0_LOOP_START_INSTR0 = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = replay_op;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = replay_op;
    regs->BANK0_LOOP1_LAST_INSTR  = replay_op;
}

// Encodes cleanly during constant evaluation.
template <replay::BankAction Action = replay::BankAction::Keep>
constexpr std::uint32_t replay_fragment(const std::uint32_t base, const std::uint32_t offset, const std::uint32_t count)
{
    return replay::operation<Action>({base + offset, count});
}

extern "C" __attribute__((noinline, used)) std::uint32_t operation_constant_evaluated()
{
    constexpr std::uint32_t fragment = replay_fragment<replay::BankAction::Release>(16, 2, 4);
    return fragment;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_operation_constant_evaluated()
{
    return TT_OP_REPLAY(18 /*start_idx*/, 4 /*len*/, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

//--- t0_unpack.cpp
#include <cstdint>

#include "hal/replay.h"

namespace replay = hal::replay;

extern "C" __attribute__((noinline, used)) void run_t0_full_bank()
{
    replay::run({0, 32});
}

extern "C" __attribute__((noinline, used)) void reference_run_t0_full_bank()
{
    TTI_REPLAY(0 /*start_idx*/, 32 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) void run_t0_runtime(const std::uint32_t start, const std::uint32_t count)
{
    replay::run({start, count});
}

extern "C" __attribute__((noinline, used)) void reference_run_t0_runtime(const std::uint32_t start, const std::uint32_t count)
{
    TT_REPLAY(start, count, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t operation_t0_last_slot()
{
    return replay::operation({31, 1});
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_operation_t0_last_slot()
{
    return TT_OP_REPLAY(31 /*start_idx*/, 1 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) void run_t0_lock_for_mmio()
{
    replay::run<replay::BankAction::LockForMmio>({0, 8});
}

extern "C" __attribute__((noinline, used)) void reference_run_t0_lock_for_mmio()
{
    TTI_REPLAY(0 /*start_idx*/, 8 /*len*/, 0 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t operation_t0_lock_for_mmio()
{
    return replay::operation<replay::BankAction::LockForMmio>({4, 8});
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_operation_t0_lock_for_mmio()
{
    return TT_OP_REPLAY(4 /*start_idx*/, 8 /*len*/, 0 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

//--- t2_pack.cpp
#include <cstdint>

#include "hal/replay.h"

namespace replay = hal::replay;

extern "C" __attribute__((noinline, used)) void run_t2_full_bank()
{
    replay::run({0, 16});
}

extern "C" __attribute__((noinline, used)) void reference_run_t2_full_bank()
{
    TTI_REPLAY(0 /*start_idx*/, 16 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) void run_t2_last_slot_release()
{
    replay::run<replay::BankAction::Release>({15, 1});
}

extern "C" __attribute__((noinline, used)) void reference_run_t2_last_slot_release()
{
    TTI_REPLAY(15 /*start_idx*/, 1 /*len*/, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) void run_t2_runtime_release(const std::uint32_t count)
{
    replay::run<replay::BankAction::Release>({0, count});
}

extern "C" __attribute__((noinline, used)) void reference_run_t2_runtime_release(const std::uint32_t count)
{
    TT_REPLAY(0 /*start_idx*/, count, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t operation_t2_last_slot_release()
{
    return replay::operation<replay::BankAction::Release>({15, 1});
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_operation_t2_last_slot_release()
{
    return TT_OP_REPLAY(15 /*start_idx*/, 1 /*len*/, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) void run_t2_release_and_lock_for_mmio()
{
    replay::run<replay::BankAction::ReleaseAndLockForMmio>({0, 16});
}

extern "C" __attribute__((noinline, used)) void reference_run_t2_release_and_lock_for_mmio()
{
    TTI_REPLAY(0 /*start_idx*/, 16 /*len*/, 1 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t operation_t2_release_and_lock_for_mmio()
{
    return replay::operation<replay::BankAction::ReleaseAndLockForMmio>({15, 1});
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_operation_t2_release_and_lock_for_mmio()
{
    return TT_OP_REPLAY(15 /*start_idx*/, 1 /*len*/, 1 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

//--- t3_sfpu.cpp
#include <cstdint>

#include "hal/replay.h"

namespace replay = hal::replay;

// Sfpu (TRISC3) is double-banked with 32 slots per bank.
extern "C" __attribute__((noinline, used)) void run_t3_full_bank_release_and_lock()
{
    replay::run<replay::BankAction::ReleaseAndLockForMmio>({0, 32});
}

extern "C" __attribute__((noinline, used)) void reference_run_t3_full_bank_release_and_lock()
{
    TTI_REPLAY(0 /*start_idx*/, 32 /*len*/, 1 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t operation_t3_last_slot_release()
{
    return replay::operation<replay::BankAction::Release>({31, 1});
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_operation_t3_last_slot_release()
{
    return TT_OP_REPLAY(31 /*start_idx*/, 1 /*len*/, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

//--- asserts_t1.cpp
#include <cstdint>

#include "hal/replay.h"
#include "hal/scalar.h"

namespace replay = hal::replay;
namespace scalar = hal::scalar;

// Valid constant ranges fold checks away completely.
extern "C" __attribute__((noinline, used)) void assert_t1_valid_constant_run()
{
    replay::run<replay::BankAction::Release>({0, 32});
}

// ASSERT_T1-LABEL: <assert_t1_valid_constant_run>:
// ASSERT_T1-NOT: ebreak
// ASSERT_T1: ttreplay
// ASSERT_T1: ret

extern "C" __attribute__((noinline, used)) void assert_t1_valid_release_and_lock()
{
    replay::run<replay::BankAction::ReleaseAndLockForMmio>({0, 32});
}

// ASSERT_T1-LABEL: <assert_t1_valid_release_and_lock>:
// ASSERT_T1-NOT: ebreak
// ASSERT_T1: ttreplay
// ASSERT_T1: ret

extern "C" __attribute__((noinline, used)) void assert_t1_runtime_run(const std::uint32_t count)
{
    replay::run({5, count});
}

// ASSERT_T1-LABEL: <assert_t1_runtime_run>:
// ASSERT_T1: ebreak

extern "C" __attribute__((noinline, used)) std::uint32_t assert_t1_runtime_operation(const std::uint32_t start, const std::uint32_t count)
{
    return replay::operation<replay::BankAction::Release>({start, count});
}

// ASSERT_T1-LABEL: <assert_t1_runtime_operation>:
// ASSERT_T1: ebreak

extern "C" __attribute__((noinline, used)) void assert_t1_runtime_record(const std::uint32_t count)
{
    replay::record(
        {4, count},
        [count]
        {
            for (std::uint32_t i = 0; i < count; ++i)
            {
                scalar::set(hal::gpr_low<1>(), 1u);
            }
        });
}

// ASSERT_T1-LABEL: <assert_t1_runtime_record>:
// ASSERT_T1: ebreak

//--- asserts_t0.cpp
#include <cstdint>

#include "hal/replay.h"
#include "hal/scalar.h"

namespace replay = hal::replay;
namespace scalar = hal::scalar;

// On Unpack, LockForMmio folds cleanly while runtime range bounds still trap.
extern "C" __attribute__((noinline, used)) void assert_t0_valid_lock_for_mmio()
{
    replay::run<replay::BankAction::LockForMmio>({0, 4});
}

// ASSERT_T0-LABEL: <assert_t0_valid_lock_for_mmio>:
// ASSERT_T0-NOT: ebreak
// ASSERT_T0: ttreplay
// ASSERT_T0: ret

extern "C" __attribute__((noinline, used)) void assert_t0_runtime_run(const std::uint32_t count)
{
    replay::run<replay::BankAction::LockForMmio>({0, count});
}

// ASSERT_T0-LABEL: <assert_t0_runtime_run>:
// ASSERT_T0: ebreak

//--- asserts_t2.cpp
#include <cstdint>

#include "hal/replay.h"

namespace replay = hal::replay;

// On Pack, BUFFER_SIZE is 16: {0, 16} folds away cleanly, while runtime count traps out-of-range.
extern "C" __attribute__((noinline, used)) void assert_t2_valid_full_bank()
{
    replay::run<replay::BankAction::Release>({0, 16});
}

// ASSERT_T2-LABEL: <assert_t2_valid_full_bank>:
// ASSERT_T2-NOT: ebreak
// ASSERT_T2: ttreplay
// ASSERT_T2: ret

extern "C" __attribute__((noinline, used)) void assert_t2_runtime_run(const std::uint32_t count)
{
    replay::run({0, count});
}

// ASSERT_T2-LABEL: <assert_t2_runtime_run>:
// ASSERT_T2: ebreak
