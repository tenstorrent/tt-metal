// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: %{blackhole_tensix_compile} %{blackhole_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %s -o %t.o
// RUN: %{blackhole_objdump} -drz %t.o > %t.dump
// RUN: %{blackhole_compare_codegen} %t.dump

// Compare each HAL function with its adjacent reference_ function. Disable
// identical-code folding so both bodies are emitted independently.
// Execution uses TTI_*/TT_* references; replay encoding uses TT_OP_* references.
// REPLAY operands are (start, count, execute while recording, record).

#include <cstdint>

#include "hal/mop.h"
#include "hal/replay.h"

namespace mop    = hal::mop;
namespace replay = hal::replay;

extern "C" __attribute__((noinline, used)) void run_full_buffer()
{
    replay::run<replay::BufferRange {0, 32}>();
}

extern "C" __attribute__((noinline, used)) void reference_run_full_buffer()
{
    TTI_REPLAY(0 /*start_idx*/, 32 /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) void run_last_slot()
{
    replay::run<replay::BufferRange {31, 1}>();
}

extern "C" __attribute__((noinline, used)) void reference_run_last_slot()
{
    TTI_REPLAY(31 /*start_idx*/, 1 /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

// A constant range passed to the runtime overload still lowers to an immediate REPLAY.
extern "C" __attribute__((noinline, used)) void run_constant_runtime_range()
{
    replay::run(replay::BufferRange {5, 3});
}

extern "C" __attribute__((noinline, used)) void reference_run_constant_runtime_range()
{
    TTI_REPLAY(5 /*start_idx*/, 3 /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) void run_runtime_count(const std::uint32_t count)
{
    replay::run(replay::BufferRange {5, count});
}

// TT_REPLAY issues the word through the instruction buffer, in the same operation order as the HAL.
extern "C" __attribute__((noinline, used)) void reference_run_runtime_count(const std::uint32_t count)
{
    TT_REPLAY(5 /*start*/, count, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

// A runtime start index is encoded in a register and issued through the instruction buffer.
extern "C" __attribute__((noinline, used)) void run_runtime_start(const std::uint32_t start)
{
    replay::run(replay::BufferRange {start, 5});
}

extern "C" __attribute__((noinline, used)) void reference_run_runtime_start(const std::uint32_t start)
{
    TT_REPLAY(start, 5 /*count*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_operation_max_count()
{
    return replay::get_operation<replay::BufferRange {4, 28}>();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_operation_max_count()
{
    return TT_OP_REPLAY(4 /*start_idx*/, 28 /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_operation_last_slot()
{
    return replay::get_operation<replay::BufferRange {31, 1}>();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_operation_last_slot()
{
    return TT_OP_REPLAY(31 /*start_idx*/, 1 /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_operation_runtime(const std::uint32_t start, const std::uint32_t count)
{
    return replay::get_operation({start, count});
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_operation_runtime(const std::uint32_t start, const std::uint32_t count)
{
    return TT_OP_REPLAY(start, count, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

// An encoded replay is a MOP body op; both last-iteration ops repeat it.
inline constexpr replay::BufferRange row_epilogue {16, 2};

extern "C" __attribute__((noinline, used)) void program_mop_with_replay()
{
    mop::program(mop::loop(1, mop::loop(4, replay::get_operation<row_epilogue>())));
}

// Template 1 MopCfg words written by the reference:
//
//   word | field
//   -----+------------
//   0    | outer count
//   1    | inner count
//   2    | StartOp
//   3    | EndOp0
//   4    | EndOp1
//   5    | LoopOp
//   6    | LoopOp1
//   7    | Loop0Last
//   8    | Loop1Last
//
// EndOp1 is written only with end ops; every other word is always written.
extern "C" __attribute__((noinline, used)) void reference_program_mop_with_replay()
{
    constexpr std::uint32_t replay_op = TT_OP_REPLAY(16 /*start_idx*/, 2 /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);

    volatile std::uint32_t *mop_cfg = reinterpret_cast<volatile std::uint32_t *>(TENSIX_MOP_CFG_BASE);
    ckernel::mop_sync();
    mop_cfg[0] = 1;
    mop_cfg[1] = 4;
    mop_cfg[2] = TT_OP_NOP;
    mop_cfg[3] = TT_OP_NOP;
    mop_cfg[5] = replay_op;
    mop_cfg[6] = TT_OP_NOP;
    mop_cfg[7] = replay_op;
    mop_cfg[8] = replay_op;
}

// A const local initialized from a constant is a constant expression, so it selects
// the compile-time form.
extern "C" __attribute__((noinline, used)) void run_const_local_range()
{
    const std::uint32_t count = 6;
    replay::run<replay::BufferRange {0, count}>();
}

extern "C" __attribute__((noinline, used)) void reference_run_const_local_range()
{
    TTI_REPLAY(0 /*start_idx*/, 6 /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

// The runtime overload also encodes during constant evaluation, for ranges found by a
// constexpr search.
constexpr std::uint32_t replay_fragment(const std::uint32_t base, const std::uint32_t offset, const std::uint32_t count)
{
    return replay::get_operation({base + offset, count});
}

extern "C" __attribute__((noinline, used)) std::uint32_t get_operation_constant_evaluated()
{
    constexpr std::uint32_t fragment = replay_fragment(16, 2, 4);
    return fragment;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_get_operation_constant_evaluated()
{
    return TT_OP_REPLAY(18 /*start_idx*/, 4 /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}
