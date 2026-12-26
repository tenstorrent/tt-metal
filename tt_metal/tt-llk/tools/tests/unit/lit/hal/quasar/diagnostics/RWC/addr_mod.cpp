// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT
// RUN: %split-file %s %t
// RUN: %{diagnose} %t/positive.cpp
// RUN: not %{diagnose} %t/forged-id.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ID
// RUN: not %{diagnose} %t/src-rejects-save.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{diagnose} %t/src-rejects-step-back.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{diagnose} %t/fidelity-rejects-cr.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{diagnose} %t/fidelity-rejects-save.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{diagnose} %t/srca-oob.cpp 2>&1 | FileCheck %s --check-prefix=SRCA
// RUN: not %{diagnose} %t/srcb-oob.cpp 2>&1 | FileCheck %s --check-prefix=SRCB
// RUN: not %{diagnose} %t/dest-oob.cpp 2>&1 | FileCheck %s --check-prefix=DEST
// RUN: not %{diagnose} %t/dest-step-back-oob.cpp 2>&1 | FileCheck %s --check-prefix=DEST
// RUN: not %{diagnose} %t/fidelity-oob.cpp 2>&1 | FileCheck %s --check-prefix=FIDELITY
// RUN: not %{diagnose} %t/forged-src.cpp 2>&1 | FileCheck %s --check-prefix=SRCA
// RUN: not %{diagnose} %t/forged-clear.cpp 2>&1 | FileCheck %s --check-prefix=DEST
// RUN: not %{diagnose} %t/runtime-write.cpp 2>&1 | FileCheck %s --check-prefix=NO_WRITE
// RUN: not %{diagnose} %t/runtime-increment.cpp 2>&1 | FileCheck %s --check-prefix=NONCONST

// INVALID_ID: error: static assertion failed: AddrMod index must be in [0, 7]
// BAD_CONVERSION: {{error: could not convert|cannot convert}}
// SRCA: error: static assertion failed: AddrMod src_a must be a valid operation with increment in
// SRCB: error: static assertion failed: AddrMod src_b must be a valid operation with increment in
// DEST: error: static assertion failed: AddrMod dest must be a valid operation with increment in
// FIDELITY: error: static assertion failed: AddrMod fidelity must be a valid operation with increment in
// NO_WRITE: error: no matching function for call to {{.*}}write
// NONCONST: error: 'incr' is not a constant expression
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
    hal::rwc::addr_mod<0>.write<hal::rwc::AddrMod {.src_a = hal::rwc::Save(8u)}>();
}

//--- src-rejects-step-back.cpp
#include "hal/rwc/addr_mod.h"

void probe()
{
    hal::rwc::addr_mod<0>.write<hal::rwc::AddrMod {.src_b = hal::rwc::StepBack(8u)}>();
}

//--- fidelity-rejects-cr.cpp
#include "hal/rwc/addr_mod.h"

void probe()
{
    hal::rwc::addr_mod<0>.write<hal::rwc::AddrMod {.fidelity = hal::rwc::AdvanceCr(1u)}>();
}

//--- fidelity-rejects-save.cpp
#include "hal/rwc/addr_mod.h"

void probe()
{
    hal::rwc::addr_mod<0>.write<hal::rwc::AddrMod {.fidelity = hal::rwc::Save(1u)}>();
}

//--- srca-oob.cpp
#include "hal/rwc/addr_mod.h"

extern "C" void probe()
{
    hal::rwc::addr_mod<0>.write<hal::rwc::AddrMod {.src_a = hal::rwc::Step(128u)}>();
}

//--- srcb-oob.cpp
#include "hal/rwc/addr_mod.h"

extern "C" void probe()
{
    hal::rwc::addr_mod<0>.write<hal::rwc::AddrMod {.src_b = hal::rwc::AdvanceCr(128u)}>();
}

//--- dest-oob.cpp
#include "hal/rwc/addr_mod.h"

extern "C" void probe()
{
    hal::rwc::addr_mod<0>.write<hal::rwc::AddrMod {.dest = hal::rwc::Step(1024u)}>();
}

//--- dest-step-back-oob.cpp
#include "hal/rwc/addr_mod.h"

extern "C" void probe()
{
    hal::rwc::addr_mod<0>.write<hal::rwc::AddrMod {.dest = hal::rwc::StepBack(1024u)}>();
}

//--- fidelity-oob.cpp
#include "hal/rwc/addr_mod.h"

extern "C" void probe()
{
    hal::rwc::addr_mod<0>.write<hal::rwc::AddrMod {.fidelity = hal::rwc::Step(4u)}>();
}

//--- forged-src.cpp
#include "hal/rwc/addr_mod.h"

void probe()
{
    constexpr auto forged = []
    {
        hal::rwc::AddrMod config {.dest = hal::rwc::Save(8u)};
        config.src_a.op = config.dest.op;
        return config;
    }();
    hal::rwc::addr_mod<0>.write<forged>();
}

//--- forged-clear.cpp
#include "hal/rwc/addr_mod.h"

void probe()
{
    constexpr auto forged = []
    {
        hal::rwc::AddrMod config {.dest = hal::rwc::Clear {}};
        config.dest.value = 1u;
        return config;
    }();
    hal::rwc::addr_mod<0>.write<forged>();
}

//--- runtime-write.cpp
#include "hal/rwc/addr_mod.h"

void probe(hal::rwc::AddrMod config)
{
    hal::rwc::addr_mod<0>.write(config);
}

//--- runtime-increment.cpp
#include "hal/rwc/addr_mod.h"

void probe(std::uint32_t incr)
{
    hal::rwc::addr_mod<0>.write<hal::rwc::AddrMod {.dest = hal::rwc::StepBack(incr)}>();
}
