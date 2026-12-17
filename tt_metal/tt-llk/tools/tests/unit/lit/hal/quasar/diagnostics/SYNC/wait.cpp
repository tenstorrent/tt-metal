// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread}
// RUN: %split-file %s %t
// RUN: %{diagnose} %t/valid.cpp
// RUN: %{diagnose} -DENABLE_LLK_ASSERT %t/valid.cpp
// RUN: not %{diagnose} %t/stall-target-zero.cpp 2>&1 | FileCheck %s --check-prefix=STALL_TARGET
// RUN: not %{diagnose} %t/stall-target-oob.cpp 2>&1 | FileCheck %s --check-prefix=STALL_TARGET
// RUN: not %{diagnose} %t/stall-target-xmov.cpp 2>&1 | FileCheck %s --check-prefix=STALL_TARGET
// RUN: not %{diagnose} %t/stall-target-xmov-mixed.cpp 2>&1 | FileCheck %s --check-prefix=STALL_TARGET
// RUN: not %{diagnose} %t/stall-too-many-conds.cpp 2>&1 | FileCheck %s --check-prefix=TOO_MANY
// RUN: not %{diagnose} %t/stall-cond-unimp-3.cpp 2>&1 | FileCheck %s --check-prefix=STALL_COND
// RUN: not %{diagnose} %t/stall-cond-unimp-5.cpp 2>&1 | FileCheck %s --check-prefix=STALL_COND
// RUN: not %{diagnose} %t/stall-cond-unimp-7.cpp 2>&1 | FileCheck %s --check-prefix=STALL_COND
// RUN: not %{diagnose} %t/stall-cond-unimp-9.cpp 2>&1 | FileCheck %s --check-prefix=STALL_COND
// RUN: not %{diagnose} %t/stall-cond-unimp-11.cpp 2>&1 | FileCheck %s --check-prefix=STALL_COND
// RUN: not %{diagnose} %t/stall-cond-unimp-20.cpp 2>&1 | FileCheck %s --check-prefix=STALL_COND
// RUN: not %{diagnose} %t/stall-cond-oob.cpp 2>&1 | FileCheck %s --check-prefix=STALL_COND
// RUN: not %{diagnose} %t/stall-all-tdma-mixed-first.cpp 2>&1 | FileCheck %s --check-prefix=ALL_TDMA_MIX
// RUN: not %{diagnose} %t/stall-all-tdma-mixed-second.cpp 2>&1 | FileCheck %s --check-prefix=ALL_TDMA_MIX
// RUN: not %{diagnose} %t/semwait-target-zero.cpp 2>&1 | FileCheck %s --check-prefix=SEMWAIT_TARGET
// RUN: not %{diagnose} %t/semwait-target-oob.cpp 2>&1 | FileCheck %s --check-prefix=SEMWAIT_TARGET
// RUN: not %{diagnose} %t/semwait-target-xmov.cpp 2>&1 | FileCheck %s --check-prefix=SEMWAIT_TARGET
// RUN: not %{diagnose} %t/semwait-cond-zero.cpp 2>&1 | FileCheck %s --check-prefix=SEM_COND
// RUN: not %{diagnose} %t/semwait-cond-oob.cpp 2>&1 | FileCheck %s --check-prefix=SEM_COND
// RUN: not %{diagnose} %t/semwait-cross-bank.cpp 2>&1 | FileCheck %s --check-prefix=CROSS_BANK
// RUN: not %{diagnose} %t/semwait-sem-oob.cpp 2>&1 | FileCheck %s --check-prefix=SEM_OOB

// STALL_TARGET: error: static assertion failed: Quasar STALLWAIT target mask must be non-zero and fit in nine bits (bit 4 valid only in StallTarget::All)
// TOO_MANY: error: static assertion failed: Quasar STALLWAIT accepts at most three wait conditions
// STALL_COND: error: static assertion failed: Quasar STALLWAIT condition must be an implemented condition
// ALL_TDMA_MIX: error: static assertion failed: StallCondition::AllTdmaIdle cannot be combined with other conditions
// SEMWAIT_TARGET: error: static assertion failed: Quasar SEMWAIT target mask must be non-zero and fit in nine bits (bit 4 valid only in StallTarget::All)
// SEM_COND: error: static assertion failed: SEMWAIT requires WhileZero, WhileMaximum, or both
// CROSS_BANK: error: static assertion failed: Multi-semaphore operations must select semaphores in the same bank of 8
// SEM_OOB: error: static assertion failed: Quasar semaphore index must be in [0, 31]
// clang-format on

//--- common.h
#include <cstdint>

#include "hal/sync.h"

namespace hs = hal::sync;

//--- valid.cpp
#include "common.h"

// Absolute STALLWAIT instruction words across slot positions and targets.
static_assert(hs::wait::operation::stall<hs::StallTarget::Cfg, hs::StallCondition::FpuIdle>() == 0xa240000cu);
static_assert(
    hs::wait::operation::stall<hs::StallTarget::Fpu, hs::StallCondition::FpuIdle, hs::StallCondition::SfpuIdle, hs::StallCondition::SrcBValid>() ==
    0xa2204accu);
static_assert(hs::wait::operation::stall<hs::StallTarget::All, hs::StallCondition::AllTdmaIdle>() == 0xa2ff8000u);

// Absolute SEMWAIT instruction words across banks.
static_assert((hs::semaphore<1> | hs::semaphore<3>).operation().wait<hs::StallTarget::Fpu, hs::SemaphoreCondition::WhileZero>() == 0xa620200au);
static_assert(
    (hs::semaphore<24> | hs::semaphore<31>)
        .operation()
        .wait<hs::StallTarget::Pack | hs::StallTarget::Sync, hs::SemaphoreCondition::WhileZero | hs::SemaphoreCondition::WhileMaximum>() == 0xa6036381u);

void valid_calls()
{
    hs::wait::stall<hs::StallTarget::Cfg, hs::StallCondition::Unpacker0Idle>();
    hs::semaphore<8>.wait<hs::StallTarget::Pack, hs::SemaphoreCondition::WhileMaximum>();
}

//--- stall-target-zero.cpp
#include "common.h"

void f()
{
    hs::wait::stall<static_cast<hs::StallTarget>(0u), hs::StallCondition::FpuIdle>();
}

//--- stall-target-oob.cpp
#include "common.h"

void f()
{
    hs::wait::stall<static_cast<hs::StallTarget>(0x200u), hs::StallCondition::FpuIdle>();
}

//--- stall-target-xmov.cpp
#include "common.h"

void f()
{
    hs::wait::stall<static_cast<hs::StallTarget>(0x10u), hs::StallCondition::FpuIdle>();
}

//--- stall-target-xmov-mixed.cpp
#include "common.h"

void f()
{
    hs::wait::stall<static_cast<hs::StallTarget>(0x11u), hs::StallCondition::FpuIdle>();
}

//--- stall-too-many-conds.cpp
#include "common.h"

void f()
{
    hs::wait::
        stall<hs::StallTarget::Fpu, hs::StallCondition::FpuIdle, hs::StallCondition::SfpuIdle, hs::StallCondition::SrcAValid, hs::StallCondition::SrcBValid>();
}

//--- stall-cond-unimp-3.cpp
#include "common.h"

void f()
{
    hs::wait::stall<hs::StallTarget::Fpu, static_cast<hs::StallCondition>(3)>();
}

//--- stall-cond-unimp-5.cpp
#include "common.h"

void f()
{
    hs::wait::stall<hs::StallTarget::Fpu, static_cast<hs::StallCondition>(5)>();
}

//--- stall-cond-unimp-7.cpp
#include "common.h"

void f()
{
    hs::wait::stall<hs::StallTarget::Fpu, static_cast<hs::StallCondition>(7)>();
}

//--- stall-cond-unimp-9.cpp
#include "common.h"

void f()
{
    hs::wait::stall<hs::StallTarget::Fpu, static_cast<hs::StallCondition>(9)>();
}

//--- stall-cond-unimp-11.cpp
#include "common.h"

void f()
{
    hs::wait::stall<hs::StallTarget::Fpu, static_cast<hs::StallCondition>(11)>();
}

//--- stall-cond-unimp-20.cpp
#include "common.h"

void f()
{
    hs::wait::stall<hs::StallTarget::Fpu, static_cast<hs::StallCondition>(20)>();
}

//--- stall-cond-oob.cpp
#include "common.h"

void f()
{
    hs::wait::stall<hs::StallTarget::Fpu, static_cast<hs::StallCondition>(24)>();
}

//--- stall-all-tdma-mixed-first.cpp
#include "common.h"

void f()
{
    hs::wait::stall<hs::StallTarget::Fpu, hs::StallCondition::AllTdmaIdle, hs::StallCondition::FpuIdle>();
}

//--- stall-all-tdma-mixed-second.cpp
#include "common.h"

void f()
{
    hs::wait::stall<hs::StallTarget::Fpu, hs::StallCondition::FpuIdle, hs::StallCondition::AllTdmaIdle>();
}

//--- semwait-target-zero.cpp
#include "common.h"

void f()
{
    hs::semaphore<0>.wait<static_cast<hs::StallTarget>(0u), hs::SemaphoreCondition::WhileZero>();
}

//--- semwait-target-oob.cpp
#include "common.h"

void f()
{
    hs::semaphore<0>.wait<static_cast<hs::StallTarget>(0x200u), hs::SemaphoreCondition::WhileZero>();
}

//--- semwait-target-xmov.cpp
#include "common.h"

void f()
{
    hs::semaphore<0>.wait<static_cast<hs::StallTarget>(0x10u), hs::SemaphoreCondition::WhileZero>();
}

//--- semwait-cond-zero.cpp
#include "common.h"

void f()
{
    hs::semaphore<0>.wait<hs::StallTarget::Fpu, static_cast<hs::SemaphoreCondition>(0)>();
}

//--- semwait-cond-oob.cpp
#include "common.h"

void f()
{
    hs::semaphore<0>.wait<hs::StallTarget::Fpu, static_cast<hs::SemaphoreCondition>(4)>();
}

//--- semwait-cross-bank.cpp
#include "common.h"

void f()
{
    (hs::semaphore<7> | hs::semaphore<8>).wait<hs::StallTarget::Fpu, hs::SemaphoreCondition::WhileZero>();
}

//--- semwait-sem-oob.cpp
#include "common.h"

void f()
{
    hs::semaphore<32>.wait<hs::StallTarget::Fpu, hs::SemaphoreCondition::WhileZero>();
}
