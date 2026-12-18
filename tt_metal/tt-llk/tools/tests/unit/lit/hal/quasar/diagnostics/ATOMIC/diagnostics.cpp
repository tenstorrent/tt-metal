// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT
// RUN: %split-file %s %t
// RUN: %{diagnose} %t/valid.cpp
// RUN: %{diagnose} -DENABLE_LLK_ASSERT %t/valid.cpp
// RUN: not %{diagnose} %t/set-address-gpr-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/counter-gpr-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/fifo-gpr-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/lock-gpr-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/swap-data-gpr-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/counter-width-zero.cpp 2>&1 | FileCheck %s --check-prefix=CNT_WIDTH
// RUN: not %{diagnose} %t/counter-width-33.cpp 2>&1 | FileCheck %s --check-prefix=CNT_WIDTH
// RUN: not %{diagnose} %t/counter-alias.cpp 2>&1 | FileCheck %s --check-prefix=CNT_ALIAS
// RUN: not %{diagnose} %t/fifo-cap-zero.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_CAP
// RUN: not %{diagnose} %t/fifo-cap-nonpower.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_CAP
// RUN: not %{diagnose} %t/fifo-cap-oob.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_CAP
// RUN: not %{diagnose} %t/retired-fifo.cpp 2>&1 | FileCheck %s --check-prefix=RETIRED
// RUN: not %{diagnose} %t/fifo-pop-alias.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_ALIAS
// RUN: not %{diagnose} %t/fifo-push-alias.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_ALIAS
// RUN: not %{diagnose} %t/fifo-wait-alias.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_ALIAS
// RUN: not %{diagnose} %t/fifo-bad-state.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_STATE
// RUN: not %{diagnose} %t/swap-unaligned-1.cpp 2>&1 | FileCheck %s --check-prefix=SWAP_ALIGN
// RUN: not %{diagnose} %t/swap-unaligned-63.cpp 2>&1 | FileCheck %s --check-prefix=SWAP_ALIGN
// RUN: not %{diagnose} %t/constexpr-counter-word-oob.cpp 2>&1 | FileCheck %s --check-prefix=CNT_WORD
// RUN: not %{diagnose} %t/constexpr-fifo-pop-inc-oob.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_INC
// RUN: not %{diagnose} %t/constexpr-fifo-push-inc-oob.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_INC
// RUN: not %{diagnose} %t/constexpr-lock-word-oob.cpp 2>&1 | FileCheck %s --check-prefix=LOCK_WORD
// RUN: not %{diagnose} %t/const-counter-word-oob.cpp 2>&1 | FileCheck %s --check-prefix=CNT_WORD
// RUN: not %{diagnose} %t/const-fifo-inc-oob.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_INC
// RUN: not %{diagnose} %t/const-lock-word-oob.cpp 2>&1 | FileCheck %s --check-prefix=LOCK_WORD
// RUN: not %{diagnose} %t/runtime-config.cpp 2>&1 | FileCheck %s --check-prefix=RUNTIME
// RUN: not %{diagnose} %t/ambiguous.cpp 2>&1 | FileCheck %s --check-prefix=AMBIGUOUS
// RUN: not %{diagnose} %t/invalid-batches.cpp 2>&1 | FileCheck %s --check-prefix=BAD_BATCH
// RUN: not %{diagnose} %t/invalid-word.cpp 2>&1 | FileCheck %s --check-prefix=BAD_WORD
// RUN: not %{diagnose} %t/constexpr-lock-cmp-oob.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/constexpr-lock-set-oob.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-set-address-unaligned.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-set-address-unaligned.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-set-address-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-set-address-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-lock-cmp-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-lock-cmp-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-lock-set-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-lock-set-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR

// GPR_OOB: error: static assertion failed: GPR index must be in [0, 63]
// CNT_WIDTH: error: static assertion failed: ATINCGET counter width must be in [1, 32]
// CNT_WORD: error: static assertion failed: ATINCGET word selection must be in [0, 3]
// LOCK_WORD: error: static assertion failed: ATCAS word selection must be in [0, 3]
// FIFO_INC: error: static assertion failed: ATINCGETPTR batch size must not exceed FIFO capacity
// BAD_BATCH-COUNT-2: error: static assertion failed: ATINCGETPTR batch size must be a nonzero power of two
// BAD_WORD: error: static assertion failed: Atomic word selection must be in [0, 3]
// AMBIGUOUS-COUNT-2: error: no matching function for call to {{.*}}pop<2>
// AMBIGUOUS-COUNT-2: error: no matching function for call to {{.*}}push<2>
// AMBIGUOUS: error: no matching function for call to {{.*}}lock<2>
// AMBIGUOUS: error: no matching function for call to {{.*}}counter<8, 2>
// CNT_ALIAS: error: static assertion failed: ATINCGET data GPR must not alias the Counter address GPR
// FIFO_CAP: error: static assertion failed: ATINCGETPTR FIFO capacity must be a power of two in [1, 16384] slots
// RETIRED: error: 'fifo' is not a member of 'ha'
// RETIRED: error: 'Fifo' is not a member of 'ha'
// FIFO_ALIAS: error: static assertion failed: ATINCGETPTR result GPR must not alias the FIFO control-address GPR
// FIFO_STATE: error: static assertion failed: FIFO state must be Empty or Full
// SWAP_ALIGN: error: static assertion failed: ATSWAP data GPR must be four-word aligned
// RUNTIME-COUNT-2: error: no matching function for call to {{.*}}counter
// RUNTIME-COUNT-2: error: no matching function for call to {{.*}}lock
// RUNTIME: error: no matching function for call to {{.*}}fifo_slots
// RUNTIME-COUNT-2: error: no matching function for call to {{.*}}pop
// RUNTIME-COUNT-2: error: no matching function for call to {{.*}}push
// RUNTIME-COUNT-2: error: no matching function for call to {{.*}}store_masked(
// TRAP: error: {{.*}}__builtin_trap(){{.*}} is not a constant expression
// CONST_ERR: error: {{.*}}HAL requirement violated by a compile-time constant
// clang-format on

//--- common.h
#include <cstdint>

#include "hal/atomic.h"

namespace ha = hal::atomic;

//--- valid.cpp
#include "common.h"

// Absolute instruction words for ATINCGET (0x61).
static_assert(ha::counter<1>(hal::gpr<0>()).operation().fetch_add(hal::gpr<1>()) == 0x61000040u);
static_assert(ha::counter<16>(hal::gpr<4>(), ha::word<2>).operation().fetch_add(hal::gpr<17>()) == 0x6103E444u);
static_assert(ha::counter<32>(hal::gpr<63>(), ha::word<3>).operation().fetch_add(hal::gpr<62>()) == 0x6107FFBFu);

// Absolute instruction words for ATINCGETPTR (0x62).
static_assert(ha::fifo_slots<1>(hal::gpr<1>()).operation().pop(hal::gpr<2>()) == 0x62004081u);
static_assert(ha::fifo_slots<1>(hal::gpr<1>()).operation().pop_batch<1>(hal::gpr<2>()) == 0x62004081u);
static_assert(ha::fifo_slots<16>(hal::gpr<3>()).operation().push_batch<4>(hal::gpr<5>()) == 0x62095143u);
static_assert(ha::fifo_slots<16384>(hal::gpr<63>()).operation().push_batch<16384>(hal::gpr<62>()) == 0x623BDFBFu);
static_assert(ha::fifo_slots<16384>(hal::gpr<62>()).operation().wait_while<ha::FifoState::Empty>(hal::gpr<63>()) == 0x6243CFFEu);
static_assert(ha::fifo_slots<16384>(hal::gpr<63>()).operation().wait_while<ha::FifoState::Full>(hal::gpr<62>()) == 0x6243DFBFu);

// Absolute instruction words for ATSWAP (0x63).
static_assert(ha::operation::store_masked<0x00>(hal::gpr<0>(), hal::gpr<0>()) == 0x63000000u);
static_assert(ha::operation::store_masked<0x5a>(hal::gpr<5>(), hal::gpr<8>()) == 0x63168205u);
static_assert(ha::operation::store_masked<0xff>(hal::gpr<63>(), hal::gpr<60>()) == 0x633FCF3Fu);

// Absolute instruction words for ATCAS (0x64).
static_assert(ha::lock(hal::gpr<1>()).operation().acquire() == 0x64040001u);
static_assert(ha::lock(hal::gpr<1>(), ha::word<3>).operation().release() == 0x64007001u);
static_assert(ha::lock(hal::gpr<63>(), ha::word<2>).operation().compare_set(0u, 15u) == 0x643C203Fu);
static_assert(ha::lock(hal::gpr<5>(), ha::word<1>).operation().compare_set(15u, 7u) == 0x641FD005u);

// CTAD for Lock.
constexpr ha::Lock deduced_lock {hal::gpr<2>()};
static_assert(deduced_lock.operation().acquire() == 0x64040002u);

//--- ambiguous.cpp
#include "common.h"

// A leading number could be read as a GPR index, so reject it even when deduction would agree.
void f()
{
    constexpr auto reg  = hal::gpr<2>();
    constexpr auto fifo = ha::fifo_slots<16>(hal::gpr<1>());
    fifo.pop<2>(reg);
    (void)fifo.operation().pop<2>(reg);
    fifo.push<2>(reg);
    (void)fifo.operation().push<2>(reg);
    ha::lock<2>(reg).acquire();
    ha::counter<8, 2>(reg).fetch_add(hal::gpr<3>());
}

//--- invalid-batches.cpp
#include "common.h"

void f()
{
    constexpr auto fifo = ha::fifo_slots<16>(hal::gpr<1>());
    fifo.pop_batch<0>(hal::gpr<2>());
    (void)fifo.operation().push_batch<3>(hal::gpr<2>());
}

//--- invalid-word.cpp
#include "common.h"
constexpr auto bad = ha::word<4>;

//--- runtime-config.cpp
#include "common.h"

void f(std::uint8_t word, std::uint8_t increment, std::uint8_t mask, std::uint32_t slots)
{
    constexpr auto addr = hal::gpr<1>();
    constexpr auto data = hal::gpr<4>();
    constexpr auto fifo = ha::fifo_slots<16>(addr);
    ha::counter<8>(addr, word).fetch_add(data);
    (void)ha::counter<8>(addr, word).operation().fetch_add(data);
    ha::lock(addr, word).acquire();
    (void)ha::lock(addr, word).operation().compare_set(0, 1);
    (void)ha::fifo_slots(addr, slots);
    fifo.pop(data, increment);
    (void)fifo.operation().pop(data, increment);
    fifo.push(data, increment);
    (void)fifo.operation().push(data, increment);
    ha::store_masked(addr, data, mask);
    (void)ha::operation::store_masked(addr, data, mask);
}

//--- set-address-gpr-oob.cpp
#include "common.h"

void f()
{
    ha::set_address(hal::gpr<64>(), 0u);
}

//--- counter-gpr-oob.cpp
#include "common.h"

void f()
{
    ha::counter<16>(hal::gpr<0>()).fetch_add(hal::gpr<64>());
}

//--- fifo-gpr-oob.cpp
#include "common.h"

void f()
{
    ha::fifo_slots<16>(hal::gpr<64>()).pop(hal::gpr<1>());
}

//--- lock-gpr-oob.cpp
#include "common.h"

void f()
{
    ha::lock(hal::gpr<64>()).acquire();
}

//--- swap-data-gpr-oob.cpp
#include "common.h"

void f()
{
    ha::store_masked<0xff>(hal::gpr<0>(), hal::gpr<64>());
}

//--- counter-width-zero.cpp
#include "common.h"

void f()
{
    ha::counter<0>(hal::gpr<0>()).fetch_add(hal::gpr<1>());
}

//--- counter-width-33.cpp
#include "common.h"

void f()
{
    ha::counter<33>(hal::gpr<0>()).fetch_add(hal::gpr<1>());
}

//--- counter-alias.cpp
#include "common.h"

void f()
{
    ha::counter<16>(hal::gpr<4>()).fetch_add(hal::gpr<4>());
}

//--- fifo-cap-zero.cpp
#include "common.h"
constexpr auto bad = ha::fifo_slots<0>(hal::gpr<0>());

//--- fifo-cap-nonpower.cpp
#include "common.h"
constexpr auto bad = ha::fifo_slots<3>(hal::gpr<0>());

//--- fifo-cap-oob.cpp
#include "common.h"
constexpr auto bad = ha::fifo_slots<32768>(hal::gpr<0>());

//--- retired-fifo.cpp
#include "common.h"

// The log2-capacity spellings are rejected so a capacity cannot silently change meaning.
void f()
{
    (void)ha::fifo<4>(hal::gpr<1>());
    ha::Fifo<4, 1> fifo {hal::gpr<1>()};
}

//--- fifo-pop-alias.cpp
#include "common.h"

void f()
{
    ha::fifo_slots<16>(hal::gpr<2>()).pop(hal::gpr<2>());
}

//--- fifo-push-alias.cpp
#include "common.h"

void f()
{
    ha::fifo_slots<16>(hal::gpr<2>()).push_batch<2>(hal::gpr<2>());
}

//--- fifo-wait-alias.cpp
#include "common.h"

void f()
{
    ha::fifo_slots<16>(hal::gpr<2>()).wait_while<ha::FifoState::Empty>(hal::gpr<2>());
}

//--- fifo-bad-state.cpp
#include "common.h"

void f()
{
    ha::fifo_slots<16>(hal::gpr<0>()).wait_while<static_cast<ha::FifoState>(2)>(hal::gpr<1>());
}

//--- swap-unaligned-1.cpp
#include "common.h"

void f()
{
    ha::store_masked<0xff>(hal::gpr<0>(), hal::gpr<1>());
}

//--- swap-unaligned-63.cpp
#include "common.h"

void f()
{
    ha::store_masked<0xff>(hal::gpr<0>(), hal::gpr<63>());
}

//--- constexpr-counter-word-oob.cpp
#include "common.h"
constexpr auto bad = ha::counter<8>(hal::gpr<0>(), ha::word<4>).operation().fetch_add(hal::gpr<1>());

//--- constexpr-fifo-pop-inc-oob.cpp
#include "common.h"
constexpr auto bad = ha::fifo_slots<16>(hal::gpr<0>()).operation().pop_batch<32>(hal::gpr<1>());

//--- constexpr-fifo-push-inc-oob.cpp
#include "common.h"
constexpr auto bad = ha::fifo_slots<16>(hal::gpr<0>()).operation().push_batch<32>(hal::gpr<1>());

//--- constexpr-lock-word-oob.cpp
#include "common.h"
constexpr auto bad = ha::lock(hal::gpr<0>(), ha::word<4>).operation().acquire();

//--- constexpr-lock-cmp-oob.cpp
#include "common.h"
constexpr auto bad = ha::lock(hal::gpr<0>()).operation().compare_set(16u, 0u);

//--- constexpr-lock-set-oob.cpp
#include "common.h"
constexpr auto bad = ha::lock(hal::gpr<0>()).operation().compare_set(0u, 16u);

//--- const-set-address-unaligned.cpp
#include "common.h"

void f()
{
    ha::set_address(hal::gpr<0>(), 0x4u);
}

//--- const-set-address-oob.cpp
#include "common.h"

void f()
{
    ha::set_address(hal::gpr<0>(), L1_SIZE_IN_BYTES);
}

//--- const-counter-word-oob.cpp
#include "common.h"

void f()
{
    ha::counter<8>(hal::gpr<0>(), ha::word<4>).fetch_add(hal::gpr<1>());
}

//--- const-fifo-inc-oob.cpp
#include "common.h"

void f()
{
    ha::fifo_slots<16>(hal::gpr<0>()).pop_batch<32>(hal::gpr<1>());
}

//--- const-lock-word-oob.cpp
#include "common.h"

void f()
{
    ha::lock(hal::gpr<0>(), ha::word<4>).acquire();
}

//--- const-lock-cmp-oob.cpp
#include "common.h"

void f()
{
    ha::lock(hal::gpr<0>()).compare_set(16u, 0u);
}

//--- const-lock-set-oob.cpp
#include "common.h"

void f()
{
    ha::lock(hal::gpr<0>()).compare_set(0u, 16u);
}
