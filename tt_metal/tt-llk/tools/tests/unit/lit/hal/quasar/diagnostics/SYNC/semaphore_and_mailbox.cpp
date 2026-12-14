// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread}
// RUN: %split-file %s %t
// RUN: %{diagnose} %t/valid.cpp
// RUN: %{diagnose} -DENABLE_LLK_ASSERT %t/valid.cpp
// RUN: not %{diagnose} %t/sem-oob.cpp 2>&1 | FileCheck %s --check-prefix=SEM_OOB
// RUN: not %{diagnose} %t/sem-mmio-multi.cpp 2>&1 | FileCheck %s --check-prefix=MMIO_SINGLE
// RUN: not %{diagnose} %t/sem-cross-bank-post.cpp 2>&1 | FileCheck %s --check-prefix=CROSS_BANK
// RUN: not %{diagnose} %t/sem-cross-bank-init.cpp 2>&1 | FileCheck %s --check-prefix=CROSS_BANK
// RUN: not %{diagnose} %t/sem-init-above-max.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/sem-init-max-overflow.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/sem-init-val-overflow.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/sem-init-lit-above-max.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/sem-init-lit-above-max.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/sem-init-lit-max-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/sem-init-lit-max-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{diagnose} %t/mbox-current.cpp 2>&1 | FileCheck %s --check-prefix=MBOX_SELF
// RUN: not %{diagnose} %t/mbox-oob.cpp 2>&1 | FileCheck %s --check-prefix=MBOX_PEER
// RUN: not %{diagnose} %t/mbox-self-t1.cpp 2>&1 | FileCheck %s --check-prefix=MBOX_SELF
// RUN: not %{quasar_tensix_diagnose} -DCOMPILE_FOR_TRISC=3 -DLLK_TRISC_ISOLATE_SFPU %t/mbox-self-t3.cpp 2>&1 | FileCheck %s --check-prefix=MBOX_SELF
// RUN: not %{quasar_tensix_diagnose} -DCOMPILE_FOR_TRISC=5 -DLLK_TRISC_MATH %t/mbox-self-t1.cpp 2>&1 | FileCheck %s --check-prefix=MBOX_SELF
// RUN: not %{quasar_tensix_diagnose} -DCOMPILE_FOR_TRISC=16 %t/mbox-invalid-trisc.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_TRISC

// SEM_OOB: error: static assertion failed: Quasar semaphore index must be in [0, 31]
// MMIO_SINGLE: error: static assertion failed: MMIO semaphore access requires a single semaphore
// CROSS_BANK: error: static assertion failed: Multi-semaphore operations must select semaphores in the same bank of 8
// TRAP: error: {{.*}}__builtin_trap(){{.*}} is not a constant expression
// CONST_ERR: error: {{.*}}HAL requirement violated by a compile-time constant
// MBOX_PEER: error: static assertion failed: mailbox peer must be a valid TRISC thread (Unpack, Math, Pack, or Sfpu)
// MBOX_SELF: error: static assertion failed: mailbox self-loopback is not valid for inter-thread sync
// INVALID_TRISC: error: static assertion failed: COMPILE_FOR_TRISC must be a Quasar compute processor id in [0, 15]
// clang-format on

//--- common.h
#include <cstdint>

#include "hal/sync.h"

namespace hs = hal::sync;

//--- valid.cpp
#include "common.h"

// Absolute instruction words across all four semaphore banks.
static_assert((hs::semaphore<0> | hs::semaphore<7>).operation().init(1u, 2u) == 0xa3210081u);
static_assert((hs::semaphore<9> | hs::semaphore<12>).operation().init(2u, 4u) == 0xa3420112u);
static_assert((hs::semaphore<18> | hs::semaphore<19>).operation().post() == 0xa400020cu);
static_assert((hs::semaphore<24> | hs::semaphore<31>).operation().get() == 0xa5000381u);

void valid_calls()
{
    hs::semaphore<0>.init(0u, 15u);
    hs::semaphore<31>.mmio().post();
    hs::semaphore<8>.mmio().get();
    (void)hs::semaphore<16>.mmio().read();
    hs::mailbox::write<hal::Thread::Unpack>(1u);
    (void)hs::mailbox::read<hal::Thread::Pack>();
    (void)hs::mailbox::has_data<hal::Thread::Sfpu>();
}

//--- sem-oob.cpp
#include "common.h"

void f()
{
    hs::semaphore<32>.post();
}

//--- sem-mmio-multi.cpp
#include "common.h"

void f()
{
    (void)(hs::semaphore<0> | hs::semaphore<1>).mmio().read();
}

//--- sem-cross-bank-post.cpp
#include "common.h"

void f()
{
    (hs::semaphore<7> | hs::semaphore<8>).post();
}

//--- sem-cross-bank-init.cpp
#include "common.h"

void f()
{
    (hs::semaphore<0> | hs::semaphore<24>).init(0u, 1u);
}

//--- sem-init-above-max.cpp
#include "common.h"

constexpr std::uint32_t bad = hs::semaphore<0>.operation().init(3u, 2u);

//--- sem-init-max-overflow.cpp
#include "common.h"

constexpr std::uint32_t bad = hs::semaphore<0>.operation().init(0u, 16u);

//--- sem-init-val-overflow.cpp
#include "common.h"

constexpr std::uint32_t bad = hs::semaphore<0>.operation().init(16u, 16u);

//--- sem-init-lit-above-max.cpp
#include "common.h"

void f()
{
    hs::semaphore<0>.init(3u, 2u);
}

//--- sem-init-lit-max-oob.cpp
#include "common.h"

void f()
{
    hs::semaphore<0>.init(0u, 16u);
}

//--- mbox-current.cpp
#include "common.h"

void f()
{
    hs::mailbox::write<hal::CurrentThread>(0u);
}

//--- mbox-oob.cpp
#include "common.h"

void f()
{
    (void)hs::mailbox::read<static_cast<hal::Thread>(5)>();
}

//--- mbox-self-t1.cpp
#include "common.h"

void f()
{
    (void)hs::mailbox::has_data<hal::Thread::Math>();
}

//--- mbox-self-t3.cpp
#include "common.h"

void f()
{
    hs::mailbox::write<hal::Thread::Sfpu>(0u);
}

//--- mbox-invalid-trisc.cpp
#include "common.h"

void f()
{
    hs::mailbox::write<hal::Thread::Unpack>(0u);
}
