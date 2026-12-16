// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Positive standalone inclusion of hal/rwc/addr_mod.h + handle invariants:
// RUN: %{quasar_tensix_diagnose} %{quasar_math_thread} %t/positive.cpp
//
// Template static_assert & compile-time type rejections:
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/forged-id.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ID
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/src-rejects-save.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/src-rejects-step-back.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/fidelity-rejects-cr.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/fidelity-rejects-save.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
//
// Compile-time value-range rejections (with -UENABLE_LLK_ASSERT):
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/srca-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/srcb-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/dest-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/dest-step-back-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/fidelity-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE

// INVALID_ID: error: static assertion failed: AddrMod index must be in [0, 7]
// BAD_CONVERSION: {{error: could not convert|cannot convert}}
// COMPILE_TIME_REQUIRE: error: call to '{{.*}}fail_compile_time{{.*}}' declared with attribute error: HAL requirement violated by a compile-time constant
// clang-format on

//--- positive.cpp
#include "hal/rwc/addr_mod.h"

#include <cstdint>

namespace rwc = hal::rwc;

// Zero-size handle & implicit AddrModId conversion checks.
static_assert(sizeof(rwc::addr_mod<0>) == 1u);
static_assert(sizeof(rwc::addr_mod<7>) == 1u);
static_assert(rwc::addr_mod<3>.id() == rwc::AddrModId {3u});
static_assert(static_cast<rwc::AddrModId>(rwc::addr_mod<5>) == rwc::AddrModId {5u});

//--- forged-id.cpp
#include "hal/rwc/addr_mod.h"

void probe()
{
    (void)hal::rwc::addr_mod<8>;
}

//--- src-rejects-save.cpp
#include "hal/rwc/addr_mod.h"

void probe()
{
    hal::rwc::addr_mod<0>.write({.src_a = hal::rwc::Save(8u)});
}

//--- src-rejects-step-back.cpp
#include "hal/rwc/addr_mod.h"

void probe()
{
    hal::rwc::addr_mod<0>.write({.src_b = hal::rwc::StepBack(8u)});
}

//--- fidelity-rejects-cr.cpp
#include "hal/rwc/addr_mod.h"

void probe()
{
    hal::rwc::addr_mod<0>.write({.fidelity = hal::rwc::AdvanceCr(1u)});
}

//--- fidelity-rejects-save.cpp
#include "hal/rwc/addr_mod.h"

void probe()
{
    hal::rwc::addr_mod<0>.write({.fidelity = hal::rwc::Save(1u)});
}

//--- srca-oob.cpp
#include "hal/rwc/addr_mod.h"

extern "C" void probe()
{
    hal::rwc::addr_mod<0>.write({.src_a = hal::rwc::Step(128u)});
}

//--- srcb-oob.cpp
#include "hal/rwc/addr_mod.h"

extern "C" void probe()
{
    hal::rwc::addr_mod<0>.write({.src_b = hal::rwc::AdvanceCr(128u)});
}

//--- dest-oob.cpp
#include "hal/rwc/addr_mod.h"

extern "C" void probe()
{
    hal::rwc::addr_mod<0>.write({.dest = hal::rwc::Step(1024u)});
}

//--- dest-step-back-oob.cpp
#include "hal/rwc/addr_mod.h"

extern "C" void probe()
{
    hal::rwc::addr_mod<0>.write({.dest = hal::rwc::StepBack(1024u)});
}

//--- fidelity-oob.cpp
#include "hal/rwc/addr_mod.h"

extern "C" void probe()
{
    hal::rwc::addr_mod<0>.write({.fidelity = hal::rwc::Step(4u)});
}
