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
// clang-format on

// Compare each HAL function with its adjacent reference_ function. Disable
// identical-code folding so both bodies are emitted independently.
// Recorded bodies use HAL scalar operations; references use TTI_*/TT_* instructions.
// Quasar REPLAY operands are (start_idx, len, last, set_mutex, execute_while_loading, load_mode).

//--- t1_math.cpp
#include <cstdint>

#include "hal/replay.h"
#include "hal/scalar.h"

namespace replay = hal::replay;
namespace scalar = hal::scalar;

extern "C" __attribute__((noinline, used)) void record_only()
{
    replay::record(
        {16, 2},
        []
        {
            scalar::set(hal::gpr_low<1>(), 1u);
            scalar::set(hal::gpr_low<2>(), 2u);
        });
}

extern "C" __attribute__((noinline, used)) void reference_record_only()
{
    TTI_REPLAY(16 /*start_idx*/, 2 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 2 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 4 /*RegIndex16b*/);
}

// The range ends at slot 31 (last slot of a 32-slot bank on Math).
extern "C" __attribute__((noinline, used)) void record_last_slots()
{
    replay::record(
        {28, 4},
        []
        {
            scalar::set(hal::gpr_low<1>(), 1u);
            scalar::set(hal::gpr_low<2>(), 2u);
            scalar::set(hal::gpr_low<3>(), 3u);
            scalar::set(hal::gpr_low<4>(), 4u);
        });
}

extern "C" __attribute__((noinline, used)) void reference_record_last_slots()
{
    TTI_REPLAY(28 /*start_idx*/, 4 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 2 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 4 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 3 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 6 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 4 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 8 /*RegIndex16b*/);
}

// BankAction::Release sets REPLAY.last = 1 to select the alternate write bank for the next record.
extern "C" __attribute__((noinline, used)) void record_release_bank()
{
    replay::record<replay::BankAction::Release>(
        {0, 2},
        []
        {
            scalar::set(hal::gpr_low<1>(), 1u);
            scalar::set(hal::gpr_low<2>(), 2u);
        });
}

extern "C" __attribute__((noinline, used)) void reference_record_release_bank()
{
    TTI_REPLAY(0 /*start_idx*/, 2 /*len*/, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 2 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 4 /*RegIndex16b*/);
}

// BankAction::LockForMmio keeps the current bank (last = 0) and sets set_mutex = 1.
extern "C" __attribute__((noinline, used)) void record_lock_for_mmio()
{
    replay::record<replay::BankAction::LockForMmio>(
        {0, 2},
        []
        {
            scalar::set(hal::gpr_low<1>(), 1u);
            scalar::set(hal::gpr_low<2>(), 2u);
        });
}

extern "C" __attribute__((noinline, used)) void reference_record_lock_for_mmio()
{
    TTI_REPLAY(0 /*start_idx*/, 2 /*len*/, 0 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 2 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 4 /*RegIndex16b*/);
}

// BankAction::ReleaseAndLockForMmio sets both last = 1 and set_mutex = 1.
extern "C" __attribute__((noinline, used)) void record_release_and_lock_for_mmio()
{
    replay::record<replay::BankAction::ReleaseAndLockForMmio>(
        {0, 2},
        []
        {
            scalar::set(hal::gpr_low<1>(), 1u);
            scalar::set(hal::gpr_low<2>(), 2u);
        });
}

extern "C" __attribute__((noinline, used)) void reference_record_release_and_lock_for_mmio()
{
    TTI_REPLAY(0 /*start_idx*/, 2 /*len*/, 1 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 2 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 4 /*RegIndex16b*/);
}

extern "C" __attribute__((noinline, used)) void record_forwarded_arguments()
{
    replay::record(
        {0, 3},
        [](const std::uint32_t count)
        {
            for (std::uint32_t i = 0; i < count; ++i)
            {
                scalar::set(hal::gpr_low<1>(), 7u);
            }
        },
        3u);
}

extern "C" __attribute__((noinline, used)) void reference_record_forwarded_arguments()
{
    TTI_REPLAY(0 /*start_idx*/, 3 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 7 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 7 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 7 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
}

extern "C" __attribute__((noinline, used)) void record_forwarded_arguments_release()
{
    replay::record<replay::BankAction::Release>(
        {0, 2},
        [](const std::uint32_t count)
        {
            for (std::uint32_t i = 0; i < count; ++i)
            {
                scalar::set(hal::gpr_low<1>(), 5u);
            }
        },
        2u);
}

extern "C" __attribute__((noinline, used)) void reference_record_forwarded_arguments_release()
{
    TTI_REPLAY(0 /*start_idx*/, 2 /*len*/, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 5 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 5 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
}

extern "C" __attribute__((noinline, used)) void record_selected_count(const bool partial_face)
{
    const std::uint32_t count = partial_face ? 3u : 2u;
    replay::record(
        {0, count},
        [partial_face]
        {
            scalar::set(hal::gpr_low<1>(), 1u);
            if (partial_face)
            {
                scalar::set(hal::gpr_low<2>(), 2u);
            }
            scalar::set(hal::gpr_low<3>(), 3u);
        });
}

extern "C" __attribute__((noinline, used)) void reference_record_selected_count(const bool partial_face)
{
    const std::uint32_t count = partial_face ? 3u : 2u;
    TT_REPLAY(0 /*start_idx*/, count, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    if (partial_face)
    {
        TTI_SETGPR(0 /*Payload_SigSelSize*/, 2 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 4 /*RegIndex16b*/);
    }
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 3 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 6 /*RegIndex16b*/);
}

extern "C" __attribute__((noinline, used)) void record_runtime_count(const std::uint32_t count)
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

extern "C" __attribute__((noinline, used)) void reference_record_runtime_count(const std::uint32_t count)
{
    TT_REPLAY(4 /*start_idx*/, count, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    }
}

extern "C" __attribute__((noinline, used)) void record_runtime_count_release(const std::uint32_t count)
{
    replay::record<replay::BankAction::Release>(
        {0, count},
        [count]
        {
            for (std::uint32_t i = 0; i < count; ++i)
            {
                scalar::set(hal::gpr_low<1>(), 1u);
            }
        });
}

extern "C" __attribute__((noinline, used)) void reference_record_runtime_count_release(const std::uint32_t count)
{
    TT_REPLAY(0 /*start_idx*/, count, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    }
}

extern "C" __attribute__((noinline, used)) void record_runtime_start(const std::uint32_t start)
{
    replay::record({start, 1}, [] { scalar::set(hal::gpr_low<1>(), 1u); });
}

extern "C" __attribute__((noinline, used)) void reference_record_runtime_start(const std::uint32_t start)
{
    TT_REPLAY(start, 1 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
}

//--- t0_unpack.cpp
#include <cstdint>

#include "hal/replay.h"
#include "hal/scalar.h"

namespace replay = hal::replay;
namespace scalar = hal::scalar;

// Unpack (TRISC0) is single-banked with 32 slots.
extern "C" __attribute__((noinline, used)) void record_t0_last_slots()
{
    replay::record(
        {28, 4},
        []
        {
            scalar::set(hal::gpr_low<1>(), 1u);
            scalar::set(hal::gpr_low<2>(), 2u);
            scalar::set(hal::gpr_low<3>(), 3u);
            scalar::set(hal::gpr_low<4>(), 4u);
        });
}

extern "C" __attribute__((noinline, used)) void reference_record_t0_last_slots()
{
    TTI_REPLAY(28 /*start_idx*/, 4 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 2 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 4 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 3 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 6 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 4 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 8 /*RegIndex16b*/);
}

extern "C" __attribute__((noinline, used)) void record_t0_runtime_count(const std::uint32_t count)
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

extern "C" __attribute__((noinline, used)) void reference_record_t0_runtime_count(const std::uint32_t count)
{
    TT_REPLAY(4 /*start_idx*/, count, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    }
}

extern "C" __attribute__((noinline, used)) void record_t0_lock_for_mmio()
{
    replay::record<replay::BankAction::LockForMmio>({0, 1}, [] { scalar::set(hal::gpr_low<1>(), 1u); });
}

extern "C" __attribute__((noinline, used)) void reference_record_t0_lock_for_mmio()
{
    TTI_REPLAY(0 /*start_idx*/, 1 /*len*/, 0 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
}

//--- t2_pack.cpp
#include <cstdint>

#include "hal/replay.h"
#include "hal/scalar.h"

namespace replay = hal::replay;
namespace scalar = hal::scalar;

// Pack (TRISC2) is double-banked with 16 slots per bank.
extern "C" __attribute__((noinline, used)) void record_t2_last_slots_release()
{
    replay::record<replay::BankAction::Release>(
        {12, 4},
        []
        {
            scalar::set(hal::gpr_low<1>(), 1u);
            scalar::set(hal::gpr_low<2>(), 2u);
            scalar::set(hal::gpr_low<3>(), 3u);
            scalar::set(hal::gpr_low<4>(), 4u);
        });
}

extern "C" __attribute__((noinline, used)) void reference_record_t2_last_slots_release()
{
    TTI_REPLAY(12 /*start_idx*/, 4 /*len*/, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 2 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 4 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 3 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 6 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 4 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 8 /*RegIndex16b*/);
}

extern "C" __attribute__((noinline, used)) void record_t2_runtime_count(const std::uint32_t count)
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

extern "C" __attribute__((noinline, used)) void reference_record_t2_runtime_count(const std::uint32_t count)
{
    TT_REPLAY(4 /*start_idx*/, count, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    }
}

extern "C" __attribute__((noinline, used)) void record_t2_release_and_lock_for_mmio()
{
    replay::record<replay::BankAction::ReleaseAndLockForMmio>(
        {14, 2},
        []
        {
            scalar::set(hal::gpr_low<1>(), 1u);
            scalar::set(hal::gpr_low<2>(), 2u);
        });
}

extern "C" __attribute__((noinline, used)) void reference_record_t2_release_and_lock_for_mmio()
{
    TTI_REPLAY(14 /*start_idx*/, 2 /*len*/, 1 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 2 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 4 /*RegIndex16b*/);
}

//--- t3_sfpu.cpp
#include <cstdint>

#include "hal/replay.h"
#include "hal/scalar.h"

namespace replay = hal::replay;
namespace scalar = hal::scalar;

// Sfpu (TRISC3) is double-banked with 32 slots per bank.
extern "C" __attribute__((noinline, used)) void record_t3_last_slots_release_and_lock()
{
    replay::record<replay::BankAction::ReleaseAndLockForMmio>(
        {30, 2},
        []
        {
            scalar::set(hal::gpr_low<1>(), 1u);
            scalar::set(hal::gpr_low<2>(), 2u);
        });
}

extern "C" __attribute__((noinline, used)) void reference_record_t3_last_slots_release_and_lock()
{
    TTI_REPLAY(30 /*start_idx*/, 2 /*len*/, 1 /*last*/, 1 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 1 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 2 /*RegIndex16b*/);
    TTI_SETGPR(0 /*Payload_SigSelSize*/, 2 /*Payload_SigSel*/, 0 /*SetSignalsMode*/, 4 /*RegIndex16b*/);
}
