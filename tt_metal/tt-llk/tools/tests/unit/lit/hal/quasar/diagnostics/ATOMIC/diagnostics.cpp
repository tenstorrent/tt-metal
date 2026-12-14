// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread}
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
// RUN: not %{diagnose} %t/fifo-cap-15.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_CAP
// RUN: not %{diagnose} %t/fifo-cap-16.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_CAP
// RUN: not %{diagnose} %t/fifo-pop-alias.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_ALIAS
// RUN: not %{diagnose} %t/fifo-push-alias.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_ALIAS
// RUN: not %{diagnose} %t/fifo-wait-alias.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_ALIAS
// RUN: not %{diagnose} %t/fifo-bad-state.cpp 2>&1 | FileCheck %s --check-prefix=FIFO_STATE
// RUN: not %{diagnose} %t/swap-unaligned-1.cpp 2>&1 | FileCheck %s --check-prefix=SWAP_ALIGN
// RUN: not %{diagnose} %t/swap-unaligned-63.cpp 2>&1 | FileCheck %s --check-prefix=SWAP_ALIGN
// RUN: not %{diagnose} %t/constexpr-counter-word-oob.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/constexpr-fifo-pop-inc-oob.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/constexpr-fifo-push-inc-oob.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/constexpr-lock-word-oob.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/constexpr-lock-cmp-oob.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/constexpr-lock-set-oob.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-set-address-unaligned.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-set-address-unaligned.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-set-address-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-set-address-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-counter-word-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-counter-word-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-fifo-inc-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-fifo-inc-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-lock-word-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-lock-word-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-lock-cmp-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-lock-cmp-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-lock-set-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-lock-set-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR

// GPR_OOB: error: static assertion failed: GPR index must be in [0, 63]
// CNT_WIDTH: error: static assertion failed: ATINCGET counter width must be in [1, 32]
// CNT_ALIAS: error: static assertion failed: ATINCGET data GPR must not alias the Counter address GPR
// FIFO_CAP: error: static assertion failed: ATINCGETPTR FIFO capacity logarithm must be in [0, 14]
// FIFO_ALIAS: error: static assertion failed: ATINCGETPTR result GPR must not alias the Fifo control-address GPR
// FIFO_STATE: error: static assertion failed: FIFO state must be Empty or Full
// SWAP_ALIGN: error: static assertion failed: ATSWAP data GPR must be four-word aligned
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
static_assert(ha::counter<1>(hal::gpr<0>(), 0u).operation().fetch_add(hal::gpr<1>()) == 0x61000040u);
static_assert(ha::counter<16>(hal::gpr<4>(), 2u).operation().fetch_add(hal::gpr<17>()) == 0x6103E444u);
static_assert(ha::counter<32>(hal::gpr<63>(), 3u).operation().fetch_add(hal::gpr<62>()) == 0x6107FFBFu);

// Absolute instruction words for ATINCGETPTR (0x62).
static_assert(ha::fifo<0>(hal::gpr<1>()).operation().pop(hal::gpr<2>()) == 0x62004081u);
static_assert(ha::fifo<4>(hal::gpr<3>()).operation().push(hal::gpr<5>(), 2u) == 0x62095143u);
static_assert(ha::fifo<14>(hal::gpr<63>()).operation().push(hal::gpr<62>(), 14u) == 0x623BDFBFu);
static_assert(ha::fifo<14>(hal::gpr<62>()).operation().wait_while<ha::FifoState::Empty>(hal::gpr<63>()) == 0x6243CFFEu);
static_assert(ha::fifo<14>(hal::gpr<63>()).operation().wait_while<ha::FifoState::Full>(hal::gpr<62>()) == 0x6243DFBFu);

// Absolute instruction words for ATSWAP (0x63).
static_assert(ha::store_masked_operation(hal::gpr<0>(), hal::gpr<0>(), 0x00u) == 0x63000000u);
static_assert(ha::store_masked_operation(hal::gpr<5>(), hal::gpr<8>(), 0x5au) == 0x63168205u);
static_assert(ha::store_masked_operation(hal::gpr<63>(), hal::gpr<60>(), 0xffu) == 0x633FCF3Fu);

// Absolute instruction words for ATCAS (0x64).
static_assert(ha::lock(hal::gpr<1>()).operation().acquire() == 0x64040001u);
static_assert(ha::lock(hal::gpr<1>(), 3u).operation().release() == 0x64007001u);
static_assert(ha::lock(hal::gpr<63>(), 2u).operation().compare_set(0u, 15u) == 0x643C203Fu);
static_assert(ha::lock(hal::gpr<5>(), 1u).operation().compare_set(15u, 7u) == 0x641FD005u);

// CTAD for Lock.
constexpr ha::Lock deduced_lock {hal::gpr<2>(), 1u};
static_assert(deduced_lock.operation().acquire() == 0x64041002u);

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
    ha::fifo<4>(hal::gpr<64>()).pop(hal::gpr<1>());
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
    ha::store_masked(hal::gpr<0>(), hal::gpr<64>(), 0xffu);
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

//--- fifo-cap-15.cpp
#include "common.h"

void f()
{
    ha::fifo<15>(hal::gpr<0>()).wait_while<ha::FifoState::Empty>(hal::gpr<1>());
}

//--- fifo-cap-16.cpp
#include "common.h"

void f()
{
    ha::fifo<16>(hal::gpr<0>()).wait_while<ha::FifoState::Empty>(hal::gpr<1>());
}

//--- fifo-pop-alias.cpp
#include "common.h"

void f()
{
    ha::fifo<4>(hal::gpr<2>()).pop(hal::gpr<2>());
}

//--- fifo-push-alias.cpp
#include "common.h"

void f()
{
    ha::fifo<4>(hal::gpr<2>()).push(hal::gpr<2>(), 1u);
}

//--- fifo-wait-alias.cpp
#include "common.h"

void f()
{
    ha::fifo<4>(hal::gpr<2>()).wait_while<ha::FifoState::Empty>(hal::gpr<2>());
}

//--- fifo-bad-state.cpp
#include "common.h"

void f()
{
    ha::fifo<4>(hal::gpr<0>()).wait_while<static_cast<ha::FifoState>(2)>(hal::gpr<1>());
}

//--- swap-unaligned-1.cpp
#include "common.h"

void f()
{
    ha::store_masked(hal::gpr<0>(), hal::gpr<1>(), 0xffu);
}

//--- swap-unaligned-63.cpp
#include "common.h"

void f()
{
    ha::store_masked(hal::gpr<0>(), hal::gpr<63>(), 0xffu);
}

//--- constexpr-counter-word-oob.cpp
#include "common.h"
constexpr auto bad = ha::counter<8>(hal::gpr<0>(), 4u).operation().fetch_add(hal::gpr<1>());

//--- constexpr-fifo-pop-inc-oob.cpp
#include "common.h"
constexpr auto bad = ha::fifo<4>(hal::gpr<0>()).operation().pop(hal::gpr<1>(), 5u);

//--- constexpr-fifo-push-inc-oob.cpp
#include "common.h"
constexpr auto bad = ha::fifo<4>(hal::gpr<0>()).operation().push(hal::gpr<1>(), 5u);

//--- constexpr-lock-word-oob.cpp
#include "common.h"
constexpr auto bad = ha::lock(hal::gpr<0>(), 4u).operation().acquire();

//--- constexpr-lock-cmp-oob.cpp
#include "common.h"
constexpr auto bad = ha::lock(hal::gpr<0>(), 0u).operation().compare_set(16u, 0u);

//--- constexpr-lock-set-oob.cpp
#include "common.h"
constexpr auto bad = ha::lock(hal::gpr<0>(), 0u).operation().compare_set(0u, 16u);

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
    ha::counter<8>(hal::gpr<0>(), 4u).fetch_add(hal::gpr<1>());
}

//--- const-fifo-inc-oob.cpp
#include "common.h"

void f()
{
    ha::fifo<4>(hal::gpr<0>()).pop(hal::gpr<1>(), 5u);
}

//--- const-lock-word-oob.cpp
#include "common.h"

void f()
{
    ha::lock(hal::gpr<0>(), 4u).acquire();
}

//--- const-lock-cmp-oob.cpp
#include "common.h"

void f()
{
    ha::lock(hal::gpr<0>(), 0u).compare_set(16u, 0u);
}

//--- const-lock-set-oob.cpp
#include "common.h"

void f()
{
    ha::lock(hal::gpr<0>(), 0u).compare_set(0u, 16u);
}
