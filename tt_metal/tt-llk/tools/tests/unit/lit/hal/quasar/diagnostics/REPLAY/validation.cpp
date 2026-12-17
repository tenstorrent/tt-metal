// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Positive constexpr parity and valid per-TRISC bounds across all 4 TRISCs:
// RUN: %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/positive.cpp
// RUN: %{quasar_tensix_diagnose} %{quasar_math_thread} %t/positive.cpp
// RUN: %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/positive.cpp
// RUN: %{quasar_tensix_diagnose} -DCOMPILE_FOR_TRISC=3 %t/positive.cpp
//
// Out-of-range bounds on Math (32-slot bank) — static range rejection:
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -UENABLE_LLK_ASSERT -O0 %t/record-start-outside.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -UENABLE_LLK_ASSERT -O0 %t/record-count-zero.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -UENABLE_LLK_ASSERT -O0 %t/run-start-outside.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -UENABLE_LLK_ASSERT -O0 %t/run-count-zero.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -UENABLE_LLK_ASSERT -O0 %t/run-past-last-slot.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/operation-start-outside.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/operation-count-too-large.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/operation-overflow.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/operation-constant-past-last-slot.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
//
// Tighter 16-slot bank bound on Pack (TRISC2):
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -O0 %t/t2-start-outside.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -O0 %t/t2-past-last-slot.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/t2-count-too-large.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/t2-constant-operation-past-bank.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
//
// Single-banked Unpack (TRISC0) rejects BankAction::Release, BankAction::ReleaseAndLockForMmio, and >32 slots:
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -O0 %t/run-start-outside.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/t0-record-release.cpp 2>&1 | FileCheck %s --check-prefix=T0_RELEASE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/t0-run-release.cpp 2>&1 | FileCheck %s --check-prefix=T0_RELEASE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/t0-run-release-and-lock.cpp 2>&1 | FileCheck %s --check-prefix=T0_RELEASE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/t0-operation-release.cpp 2>&1 | FileCheck %s --check-prefix=T0_RELEASE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/t0-constant-operation-release.cpp 2>&1 | FileCheck %s --check-prefix=T0_RELEASE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/t0-constant-operation-release-and-lock.cpp 2>&1 | FileCheck %s --check-prefix=T0_RELEASE
//
// MMIO slot bound checks and deleted overload diagnostics:
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/mmio-write-past-32.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/mmio-write-past-32.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/mmio-write-past-16.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/mmio-write-negative-slot.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/mmio-write-bool-slot.cpp 2>&1 | FileCheck %s --check-prefix=DELETED_WRITE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/mmio-write-op-slot.cpp 2>&1 | FileCheck %s --check-prefix=DELETED_WRITE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -O0 %t/mmio-load-bank-past-32.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -UENABLE_LLK_ASSERT -O0 %t/mmio-load-bank-past-32.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -O0 %t/mmio-load-bank-past-16.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/mmio-load-bank-negative-start.cpp 2>&1 | FileCheck %s --check-prefix=NEGATIVE_COUNT
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/mmio-load-bank-empty.cpp 2>&1 | FileCheck %s --check-prefix=NO_MATCHING_LOAD_BANK
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/mmio-load-bank-non-op.cpp 2>&1 | FileCheck %s --check-prefix=NO_MATCHING_LOAD_BANK
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/mmio-load-bank-missing-start.cpp 2>&1 | FileCheck %s --check-prefix=NO_MATCHING_LOAD_BANK
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/mmio-load-bank-retired-start.cpp 2>&1 | FileCheck %s --check-prefix=NO_MATCHING_LOAD_BANK
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/mmio-load-bank-runtime-start.cpp 2>&1 | FileCheck %s --check-prefix=LIVE_START
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/mmio-load-bank-bool-start.cpp 2>&1 | FileCheck %s --check-prefix=BOOL_START
//
// Forged enum values, signed narrowing, and missing callable diagnostics:
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/forged-thread.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_THREAD
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/forged-action-run.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ACTION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/forged-action-constexpr.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ACTION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -Werror=narrowing %t/operation-int-count.cpp 2>&1 | FileCheck %s --check-prefix=INT_COUNT
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/run-negative-count.cpp 2>&1 | FileCheck %s --check-prefix=NEGATIVE_COUNT
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/record-missing-callable.cpp 2>&1 | FileCheck %s --check-prefix=MISSING_CALLABLE

// CONSTEXPR_RANGE: error: static assertion failed: Replay range must be nonempty and fit in the active bank
// COMPILE_TIME_REQUIRE: error: call to '{{.*}}fail_compile_time{{.*}}' declared with attribute error: HAL requirement violated by a compile-time constant
// T0_RELEASE: error: static assertion failed: Replay BankAction::Release and BankAction::ReleaseAndLockForMmio require a double-banked TRISC (Math, Pack, or Sfpu)
// INVALID_THREAD: error: static assertion failed: Quasar Thread must be Unpack, Math, Pack, or Sfpu
// INVALID_ACTION: error: static assertion failed: Replay BankAction must be Keep, LockForMmio, Release, or ReleaseAndLockForMmio
// INT_COUNT: error: 'need_stall' is not a constant expression
// NEGATIVE_COUNT: error: narrowing conversion
// MISSING_CALLABLE: error: no matching function for call to 'record
// DELETED_WRITE: error: use of deleted function 'void hal::replay::mmio::write
// NO_MATCHING_LOAD_BANK: error: no matching function for call to 'load_bank
// LIVE_START: 'start' is not a constant expression
// BOOL_START: error: static assertion failed: Replay MMIO start must be a non-bool integer
// clang-format on

//--- positive.cpp
#include <cstdint>

#include "hal/replay.h"

namespace replay = hal::replay;

// Explicit thread specializations work identically from any TRISC compilation unit.
static_assert(!replay::DOUBLE_BANKED<hal::Thread::Unpack>);
static_assert(replay::DOUBLE_BANKED<hal::Thread::Math>);
static_assert(replay::DOUBLE_BANKED<hal::Thread::Pack>);
static_assert(replay::DOUBLE_BANKED<hal::Thread::Sfpu>);
static_assert(replay::BUFFER_SIZE<hal::Thread::Unpack> == 32u);
static_assert(replay::BUFFER_SIZE<hal::Thread::Math> == 32u);
static_assert(replay::BUFFER_SIZE<hal::Thread::Pack> == 16u);
static_assert(replay::BUFFER_SIZE<hal::Thread::Sfpu> == 32u);

// Default template argument resolves to hal::CurrentThread.
#if (COMPILE_FOR_TRISC % 4) == 0
static_assert(!replay::DOUBLE_BANKED<>);
static_assert(replay::BUFFER_SIZE<> == 32u);
#elif (COMPILE_FOR_TRISC % 4) == 1
static_assert(replay::DOUBLE_BANKED<>);
static_assert(replay::BUFFER_SIZE<> == 32u);
#elif (COMPILE_FOR_TRISC % 4) == 2
static_assert(replay::DOUBLE_BANKED<>);
static_assert(replay::BUFFER_SIZE<> == 16u);
#elif (COMPILE_FOR_TRISC % 4) == 3
static_assert(replay::DOUBLE_BANKED<>);
static_assert(replay::BUFFER_SIZE<> == 32u);
#endif

// Exact bit-level TT_OP_REPLAY encoding:
//   [31:24] opcode = 0x04
//   [23:14] start_idx
//   [13:4]  len
//   [3]     last (BankAction bit 1)
//   [2]     set_mutex (BankAction bit 0)
//   [1]     execute_while_loading = 0
//   [0]     load_mode = 0
constexpr std::uint32_t expected_word(const std::uint32_t start, const std::uint32_t count, const std::uint32_t last, const std::uint32_t set_mutex = 0u)
{
    return (0x04u << 24) | (start << 14) | (count << 4) | (last << 3) | (set_mutex << 2);
}

static_assert(static_cast<std::uint32_t>(replay::operation(replay::Range<0, replay::BUFFER_SIZE<>> {})) == expected_word(0u, replay::BUFFER_SIZE<>, 0u, 0u));
static_assert(
    static_cast<std::uint32_t>(replay::operation(replay::Range<replay::BUFFER_SIZE<> - 1u, 1u> {})) == expected_word(replay::BUFFER_SIZE<> - 1u, 1u, 0u, 0u));
static_assert(static_cast<std::uint32_t>(replay::operation(replay::Range<5u, 7u> {})) == expected_word(5u, 7u, 0u, 0u));
static_assert(static_cast<std::uint32_t>(replay::operation<replay::BankAction::LockForMmio>(replay::Range<5u, 7u> {})) == expected_word(5u, 7u, 0u, 1u));

#if (COMPILE_FOR_TRISC % 4) != 0
static_assert(
    static_cast<std::uint32_t>(replay::operation<replay::BankAction::Release>(replay::Range<replay::BUFFER_SIZE<> - 1u, 1u> {})) ==
    expected_word(replay::BUFFER_SIZE<> - 1u, 1u, 1u, 0u));
static_assert(static_cast<std::uint32_t>(replay::operation<replay::BankAction::Release>(replay::Range<3u, 6u> {})) == expected_word(3u, 6u, 1u, 0u));
static_assert(
    static_cast<std::uint32_t>(replay::operation<replay::BankAction::ReleaseAndLockForMmio>(replay::Range<3u, 6u> {})) == expected_word(3u, 6u, 1u, 1u));
#endif

//--- record-start-outside.cpp
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::record_callback<32, 1>([] { TTI_NOP; });
}

//--- record-count-zero.cpp
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::record_callback<0, 0>([] {});
}

//--- run-start-outside.cpp
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::run(hal::replay::Range<32, 1> {});
}

//--- run-count-zero.cpp
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::run(hal::replay::Range<0, 0> {});
}

//--- run-past-last-slot.cpp
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::run(hal::replay::Range<31, 2> {});
}

//--- operation-start-outside.cpp
#include <cstdint>

#include "hal/replay.h"

constexpr auto op = hal::replay::operation(hal::replay::Range<32, 1> {});

//--- operation-count-too-large.cpp
#include <cstdint>

#include "hal/replay.h"

constexpr auto op = hal::replay::operation(hal::replay::Range<0, 33> {});

//--- operation-overflow.cpp
#include <cstdint>

#include "hal/replay.h"

constexpr auto op = hal::replay::operation(hal::replay::Range<1, 0xffffffffu> {});

//--- operation-constant-past-last-slot.cpp
#include <cstdint>

#include "hal/replay.h"

constexpr auto operation = hal::replay::operation(hal::replay::Range<30, 4> {});

//--- t2-start-outside.cpp
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::run(hal::replay::Range<16, 1> {});
}

//--- t2-past-last-slot.cpp
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::record_callback<15, 2>(
        []
        {
            TTI_NOP;
            TTI_NOP;
        });
}

//--- t2-count-too-large.cpp
#include <cstdint>

#include "hal/replay.h"

constexpr auto op = hal::replay::operation(hal::replay::Range<0, 17> {});

//--- t2-constant-operation-past-bank.cpp
#include <cstdint>

#include "hal/replay.h"

constexpr auto op = hal::replay::operation(hal::replay::Range<12, 5> {});

//--- t0-record-release.cpp
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::record_callback<0, 2, hal::replay::BankAction::Release>(
        []
        {
            TTI_NOP;
            TTI_NOP;
        });
}

//--- t0-run-release.cpp
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::run<hal::replay::BankAction::Release>(hal::replay::Range<0, 2> {});
}

//--- t0-operation-release.cpp
#include <cstdint>

#include "hal/replay.h"

extern "C" std::uint32_t probe()
{
    return hal::replay::operation<hal::replay::BankAction::Release>(hal::replay::Range<0, 2> {}).word;
}

//--- t0-constant-operation-release.cpp
#include <cstdint>

#include "hal/replay.h"

constexpr auto op = hal::replay::operation<hal::replay::BankAction::Release>(hal::replay::Range<0, 2> {});

//--- t0-run-release-and-lock.cpp
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::run<hal::replay::BankAction::ReleaseAndLockForMmio>(hal::replay::Range<0, 2> {});
}

//--- t0-constant-operation-release-and-lock.cpp
#include <cstdint>

#include "hal/replay.h"

constexpr auto op = hal::replay::operation<hal::replay::BankAction::ReleaseAndLockForMmio>(hal::replay::Range<0, 2> {});

//--- mmio-write-past-32.cpp
#include "hal/nop.h"
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::mmio::write(32u, hal::nop::thread_operation());
}

//--- mmio-write-past-16.cpp
#include "hal/nop.h"
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::mmio::write(16u, hal::nop::thread_operation());
}

//--- mmio-write-negative-slot.cpp
#include "hal/nop.h"
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::mmio::write(-1, hal::nop::thread_operation());
}

//--- mmio-write-bool-slot.cpp
#include "hal/nop.h"
#include "hal/replay.h"

void probe()
{
    hal::replay::mmio::write(true, hal::nop::thread_operation());
}

//--- mmio-write-op-slot.cpp
#include "hal/nop.h"
#include "hal/replay.h"

void probe()
{
    hal::replay::mmio::write(hal::nop::thread_operation(), hal::nop::scalar_operation());
}

//--- mmio-load-bank-past-32.cpp
#include "hal/nop.h"
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::mmio::load_bank<31u>(hal::nop::thread_operation(), hal::nop::scalar_operation());
}

//--- mmio-load-bank-past-16.cpp
#include "hal/nop.h"
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::mmio::load_bank<15u>(hal::nop::thread_operation(), hal::nop::scalar_operation());
}

//--- mmio-load-bank-negative-start.cpp
#include "hal/nop.h"
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::mmio::load_bank<-1>(hal::nop::thread_operation());
}

//--- mmio-load-bank-empty.cpp
#include "hal/replay.h"

void probe()
{
    hal::replay::mmio::load_bank<0u>();
}

//--- mmio-load-bank-non-op.cpp
#include "hal/replay.h"

void probe()
{
    hal::replay::mmio::load_bank<0u>(123u);
}

//--- mmio-load-bank-missing-start.cpp
#include "hal/nop.h"
#include "hal/replay.h"

void probe()
{
    hal::replay::mmio::load_bank(hal::nop::thread_operation());
}

//--- mmio-load-bank-retired-start.cpp
#include "hal/nop.h"
#include "hal/replay.h"

void probe(std::uint32_t start)
{
    hal::replay::mmio::load_bank(start, hal::nop::thread_operation());
}

//--- mmio-load-bank-runtime-start.cpp
#include "hal/nop.h"
#include "hal/replay.h"

void probe(std::uint32_t start)
{
    hal::replay::mmio::load_bank<start>(hal::nop::thread_operation());
}

//--- mmio-load-bank-bool-start.cpp
#include "hal/nop.h"
#include "hal/replay.h"

void probe()
{
    hal::replay::mmio::load_bank<true>(hal::nop::thread_operation());
}

//--- forged-thread.cpp
#include <cstdint>

#include "hal/replay.h"

constexpr std::uint32_t bad_size = hal::replay::BUFFER_SIZE<static_cast<hal::Thread>(5)>;

//--- forged-action-run.cpp
#include "hal/replay.h"

extern "C" void probe()
{
    hal::replay::run<static_cast<hal::replay::BankAction>(4)>(hal::replay::Range<0, 2> {});
}

//--- forged-action-constexpr.cpp
#include <cstdint>

#include "hal/replay.h"

constexpr auto op = hal::replay::operation<static_cast<hal::replay::BankAction>(4)>(hal::replay::Range<0, 2> {});

//--- operation-int-count.cpp
#include <cstdint>

#include "hal/replay.h"

std::uint32_t probe(const bool need_stall)
{
    return hal::replay::operation(hal::replay::Range<22, need_stall ? 3 : 2> {}).word;
}

//--- run-negative-count.cpp
#include "hal/replay.h"

void probe()
{
    hal::replay::run(hal::replay::Range<0, -1> {});
}

//--- record-missing-callable.cpp
#include "hal/replay.h"

void probe()
{
    hal::replay::record_callback<0, 2>(hal::replay::BankAction::Keep);
}
