// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Standalone inclusion of hal/rwc/counters.h (without planner.h) AND hal/rwc/planner.h independently:
// RUN: %{quasar_tensix_diagnose} %{quasar_math_thread} %t/standalone-counters.cpp
// RUN: %{quasar_tensix_diagnose} %{quasar_math_thread} %t/standalone-planner.cpp
//
// Layer 2 compile-time static_assert, consteval, & type rejections (-fsyntax-only):
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/empty-nttp.cpp 2>&1 | FileCheck %s --check-prefix=EMPTY_DESC
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/step-zero-only.cpp 2>&1 | FileCheck %s --check-prefix=EMPTY_DESC
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/forged-clear-dvalid.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_CLEAR_DVALID
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/nttp-dest-oob.cpp 2>&1 | FileCheck %s --check-prefix=DEST_INVALID
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/nttp-srca-step-oob.cpp 2>&1 | FileCheck %s --check-prefix=SRCA_INVALID
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/nttp-sfpu-oob.cpp 2>&1 | FileCheck %s --check-prefix=SFPU_INVALID
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/forged-srca-save.cpp 2>&1 | FileCheck %s --check-prefix=SRCA_INVALID
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/multi-op-distinct-set.cpp 2>&1 | FileCheck %s --check-prefix=SINGLE_INSTR_ONLY
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/multi-op-mixed-step-set.cpp 2>&1 | FileCheck %s --check-prefix=SINGLE_INSTR_ONLY
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/multi-op-wide-cr-and-step.cpp 2>&1 | FileCheck %s --check-prefix=SINGLE_INSTR_ONLY
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/multi-op-save-and-sp.cpp 2>&1 | FileCheck %s --check-prefix=SINGLE_INSTR_ONLY
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/multi-op-save-zero-and-sp.cpp 2>&1 | FileCheck %s --check-prefix=SINGLE_INSTR_ONLY
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/empty-op.cpp 2>&1 | FileCheck %s --check-prefix=EMPTY_DESC
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/src-rejects-save.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/dest-rejects-step-back.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/fidelity-rejects-set.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/sfpu-sp-rejects-step.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/sfpu-sp-rejects-cr.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/sfpu-sp-rejects-rewind.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/sfpu-sp-rejects-save.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/incrwc-rejects-clear.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/incrwc-rejects-save.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
//
// Layer 1 SetRwc / IncRwc compile-time require rejections (with -UENABLE_LLK_ASSERT):
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/setrwc-empty.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/setrwc-unused-value-fidelity.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/setrwc-unused-value-dvalid.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/setrwc-save-and-sp.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/setrwc-val-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/incrwc-empty.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/incrwc-srca-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/incrwc-srcb-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/incrwc-dest-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE

// EMPTY_DESC: error: static assertion failed: Counters descriptor must update at least one counter or clear a source bank
// EMPTY_DESC-NOT: Expected a single RWC instruction
// EMPTY_DESC-NOT: __builtin_trap
// INVALID_CLEAR_DVALID: error: static assertion failed: Counters clear_dvalid must be None, SrcA, SrcB, or Both
// DEST_INVALID: error: static assertion failed: Counters dest operation or value is invalid
// DEST_INVALID-NOT: __builtin_trap
// SRCA_INVALID: error: static assertion failed: Counters src_a operation or value is invalid
// SFPU_INVALID: error: static assertion failed: Counters sfpu_sp value must fit in 10 bits (<= 1023)
// SINGLE_INSTR_ONLY: error: static assertion failed: Expected a single RWC instruction; use set<Descriptor>() instead
// BAD_CONVERSION: {{error: could not convert|cannot convert}}
// COMPILE_TIME_REQUIRE: error: call to '{{.*}}fail_compile_time{{.*}}' declared with attribute error: HAL requirement violated by a compile-time constant
// clang-format on

//--- standalone-counters.cpp
#include <cstdint>

#include "ckernel_ops.h"
#include "hal/rwc/counters.h"

namespace rwc = hal::rwc;

// Layer 1 explicit single-instruction parity (independently of planner.h).
static_assert(
    static_cast<std::uint32_t>(rwc::SetRwc {.value = 16u, .src_a = rwc::SetMode::AdvanceCr, .dest = rwc::DestSetMode::AdvanceCr}.operation()) ==
    TT_OP_SETRWC(0u, 0x5u, 16u, 0x05u));
static_assert(
    static_cast<std::uint32_t>(rwc::SetRwc {.value = 0x3ffu, .dest = rwc::DestSetMode::Save, .fidelity = rwc::Clear {}}.operation()) ==
    TT_OP_SETRWC(0u, 0xcu, 0x3ffu, 0x0cu));
static_assert(
    static_cast<std::uint32_t>(rwc::IncRwc {.src_a = rwc::Step(31u), .src_b = rwc::AdvanceCr(31u), .dest = rwc::Step(255u)}.operation()) ==
    TT_OP_INCRWC(0x2u, 31u, 31u, 255u));
// Explicit zero-valued Step(0) is a permitted hardware no-op in Layer 1.
static_assert(static_cast<std::uint32_t>(rwc::IncRwc {.dest = rwc::Step(0u)}.operation()) == TT_OP_INCRWC(0u, 0u, 0u, 0u));

//--- standalone-planner.cpp
#include <cstdint>

#include "ckernel_ops.h"
#include "hal/rwc/planner.h"

namespace rwc = hal::rwc;

// Layer 2 single-instruction SETRWC (0x37) bit-exact parity via operation<Descriptor>().
static_assert(static_cast<std::uint32_t>(rwc::operation<rwc::reset_all_math()>()) == TT_OP_SETRWC(0u, 0u, 0u, 0x0fu));
static_assert(static_cast<std::uint32_t>(rwc::operation<rwc::reset_all_math(rwc::ClearDvalid::SrcB)>()) == TT_OP_SETRWC(2u, 0u, 0u, 0x0fu));
static_assert(
    static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.src_a = rwc::Clear {}, .src_b = rwc::Clear {}, .clear_dvalid = rwc::ClearDvalid::Both}>()) ==
    TT_OP_SETRWC(3u, 0u, 0u, 0x03u));
static_assert(static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.dest = rwc::Set(0x3ffu)}>()) == TT_OP_SETRWC(0u, 0u, 0x3ffu, 0x04u));
static_assert(
    static_cast<std::uint32_t>(
        rwc::operation<rwc::Counters {.src_a = rwc::Set(64u), .dest = rwc::Set(64u), .fidelity = rwc::Clear {}, .clear_dvalid = rwc::ClearDvalid::SrcA}>()) ==
    TT_OP_SETRWC(1u, 0u, 64u, 0x0du));
static_assert(static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.sfpu_sp = rwc::Set(0x123u)}>()) == TT_OP_SETRWC(0u, 0u, 0x123u, 0x10u));
static_assert(static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.fidelity = rwc::Clear {}}>()) == TT_OP_SETRWC(0u, 0u, 0u, 0x08u));
static_assert(static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.dest = rwc::AdvanceCr(512u)}>()) == TT_OP_SETRWC(0u, 0x4u, 512u, 0x04u));
static_assert(
    static_cast<std::uint32_t>(rwc::operation<rwc::Counters {
                                   .src_a = rwc::Rewind {}, .src_b = rwc::Rewind {}, .fidelity = rwc::Clear {}, .clear_dvalid = rwc::ClearDvalid::Both}>()) ==
    TT_OP_SETRWC(3u, 0x3u, 0u, 0x0bu));

// Rewind alone remains meaningful despite its zero increment (prefers INCRWC on equal-cost tie).
static_assert(static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.dest = rwc::Rewind {}}>()) == TT_OP_INCRWC(0x4u, 0u, 0u, 0u));

// Equal-cost in-range AdvanceCr prefers INCRWC to avoid the SETRWC math stall.
static_assert(static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.dest = rwc::AdvanceCr(8u)}>()) == TT_OP_INCRWC(0x4u, 0u, 0u, 8u));
static_assert(
    static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.src_a = rwc::AdvanceCr(8u), .dest = rwc::AdvanceCr(8u)}>()) == TT_OP_INCRWC(0x5u, 8u, 0u, 8u));

// Mixed-mode single SETRWC: Clear + Rewind, Clear + Save, Set + AdvanceCr + Fidelity.
static_assert(
    static_cast<std::uint32_t>(rwc::operation<rwc::Counters {
                                   .src_a        = rwc::Clear {},
                                   .src_b        = rwc::Clear {},
                                   .dest         = rwc::Rewind {},
                                   .fidelity     = rwc::Clear {},
                                   .clear_dvalid = rwc::ClearDvalid::Both,
                               }>()) == TT_OP_SETRWC(3u, 0x4u, 0u, 0x0fu));
static_assert(
    static_cast<std::uint32_t>(rwc::operation<rwc::Counters {
                                   .src_a        = rwc::Clear {},
                                   .src_b        = rwc::Clear {},
                                   .dest         = rwc::Save {},
                                   .fidelity     = rwc::Clear {},
                                   .clear_dvalid = rwc::ClearDvalid::SrcA,
                               }>()) == TT_OP_SETRWC(1u, 0xcu, 0u, 0x0fu));
static_assert(
    static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.src_a = rwc::Set(16u), .dest = rwc::AdvanceCr(16u), .fidelity = rwc::Clear {}}>()) ==
    TT_OP_SETRWC(0u, 0x4u, 16u, 0x0du));

// Dest AdvanceCr (not Save) CAN share a SETRWC with SfpuSp.
static_assert(
    static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.dest = rwc::AdvanceCr(8u), .sfpu_sp = rwc::Set(8u)}>()) == TT_OP_SETRWC(0u, 0x4u, 8u, 0x14u));

// Step(0) normalization: emits 1 SETRWC, no empty INCRWC.
static_assert(static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.src_a = rwc::Step(0u), .dest = rwc::Set(8u)}>()) == TT_OP_SETRWC(0u, 0u, 8u, 0x04u));

// Layer 2 single-instruction INCRWC (0x38) bit-exact parity (including boundary 31/255).
static_assert(
    static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.src_a = rwc::Step(31u), .src_b = rwc::Step(17u), .dest = rwc::Step(255u)}>()) ==
    TT_OP_INCRWC(0u, 31u, 17u, 255u));
static_assert(
    static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.src_a = rwc::Rewind {}, .src_b = rwc::AdvanceCr(8u), .dest = rwc::AdvanceCr(64u)}>()) ==
    TT_OP_INCRWC(7u, 0u, 8u, 64u));
static_assert(
    static_cast<std::uint32_t>(rwc::operation<rwc::Counters {.src_a = rwc::Step(1u), .src_b = rwc::AdvanceCr(31u), .dest = rwc::AdvanceCr(255u)}>()) ==
    TT_OP_INCRWC(0x6u, 1u, 31u, 255u));

//--- empty-nttp.cpp
#include "hal/rwc/planner.h"

void probe()
{
    hal::rwc::set<hal::rwc::Counters {}>();
}

//--- step-zero-only.cpp
#include "hal/rwc/planner.h"

void probe()
{
    hal::rwc::set<hal::rwc::Counters {.src_a = hal::rwc::Step(0u)}>();
}

//--- forged-clear-dvalid.cpp
#include "hal/rwc/planner.h"

void probe()
{
    hal::rwc::set<hal::rwc::Counters {.dest = hal::rwc::Clear {}, .clear_dvalid = static_cast<hal::rwc::ClearDvalid>(4u)}>();
}

//--- nttp-dest-oob.cpp
#include "hal/rwc/planner.h"

void probe()
{
    hal::rwc::set<hal::rwc::Counters {.dest = hal::rwc::Set(1024u)}>();
}

//--- nttp-srca-step-oob.cpp
#include "hal/rwc/planner.h"

void probe()
{
    hal::rwc::set<hal::rwc::Counters {.src_a = hal::rwc::Step(32u)}>();
}

//--- nttp-sfpu-oob.cpp
#include "hal/rwc/planner.h"

void probe()
{
    hal::rwc::set<hal::rwc::Counters {.sfpu_sp = hal::rwc::Set(1024u)}>();
}

//--- forged-srca-save.cpp
#include "hal/rwc/planner.h"

void probe()
{
    constexpr auto forged = []
    {
        hal::rwc::Counters c {.dest = hal::rwc::Save(4u)};
        c.src_a.op    = c.dest.op;
        c.src_a.value = 4u;
        return c;
    }();
    hal::rwc::set<forged>();
}

//--- multi-op-distinct-set.cpp
#include "hal/rwc/planner.h"

void probe()
{
    (void)hal::rwc::operation<hal::rwc::Counters {.src_a = hal::rwc::Set(16u), .dest = hal::rwc::Set(64u)}>();
}

//--- multi-op-mixed-step-set.cpp
#include "hal/rwc/planner.h"

void probe()
{
    (void)hal::rwc::operation<hal::rwc::Counters {.src_a = hal::rwc::Step(8u), .dest = hal::rwc::Set(64u)}>();
}

//--- multi-op-wide-cr-and-step.cpp
#include "hal/rwc/planner.h"

void probe()
{
    (void)hal::rwc::operation<hal::rwc::Counters {.src_a = hal::rwc::Step(8u), .dest = hal::rwc::AdvanceCr(256u)}>();
}

//--- multi-op-save-and-sp.cpp
#include "hal/rwc/planner.h"

void probe()
{
    (void)hal::rwc::operation<hal::rwc::Counters {.dest = hal::rwc::Save(8u), .sfpu_sp = hal::rwc::Set(8u)}>();
}

//--- multi-op-save-zero-and-sp.cpp
#include "hal/rwc/planner.h"

void probe()
{
    (void)hal::rwc::operation<hal::rwc::Counters {.dest = hal::rwc::Save(0u), .sfpu_sp = hal::rwc::Clear {}}>();
}

//--- empty-op.cpp
#include "hal/rwc/planner.h"

void probe()
{
    (void)hal::rwc::operation<hal::rwc::Counters {}>();
}

//--- src-rejects-save.cpp
#include "hal/rwc/planner.h"

void probe()
{
    const hal::rwc::Counters c {.src_a = hal::rwc::Save(8u)};
    (void)c;
}

//--- dest-rejects-step-back.cpp
#include "hal/rwc/planner.h"

void probe()
{
    const hal::rwc::Counters c {.dest = hal::rwc::StepBack(8u)};
    (void)c;
}

//--- fidelity-rejects-set.cpp
#include "hal/rwc/planner.h"

void probe()
{
    const hal::rwc::Counters c {.fidelity = hal::rwc::Set(1u)};
    (void)c;
}

//--- sfpu-sp-rejects-step.cpp
#include "hal/rwc/planner.h"

void probe()
{
    const hal::rwc::Counters c {.sfpu_sp = hal::rwc::Step(1u)};
    (void)c;
}

//--- sfpu-sp-rejects-cr.cpp
#include "hal/rwc/planner.h"

void probe()
{
    const hal::rwc::Counters c {.sfpu_sp = hal::rwc::AdvanceCr(4u)};
    (void)c;
}

//--- sfpu-sp-rejects-rewind.cpp
#include "hal/rwc/planner.h"

void probe()
{
    const hal::rwc::Counters c {.sfpu_sp = hal::rwc::Rewind {}};
    (void)c;
}

//--- sfpu-sp-rejects-save.cpp
#include "hal/rwc/planner.h"

void probe()
{
    const hal::rwc::Counters c {.sfpu_sp = hal::rwc::Save(8u)};
    (void)c;
}

//--- incrwc-rejects-clear.cpp
#include "hal/rwc/counters.h"

void probe()
{
    const hal::rwc::IncRwc inc {.dest = hal::rwc::Clear {}};
    (void)inc;
}

//--- incrwc-rejects-save.cpp
#include "hal/rwc/counters.h"

void probe()
{
    const hal::rwc::IncRwc inc {.dest = hal::rwc::Save(8u)};
    (void)inc;
}

//--- setrwc-empty.cpp
#include "hal/rwc/counters.h"

extern "C" void probe()
{
    hal::rwc::set(hal::rwc::SetRwc {});
}

//--- setrwc-unused-value-fidelity.cpp
#include "hal/rwc/counters.h"

extern "C" void probe()
{
    hal::rwc::set(hal::rwc::SetRwc {.value = 2u, .fidelity = hal::rwc::Clear {}});
}

//--- setrwc-unused-value-dvalid.cpp
#include "hal/rwc/counters.h"

extern "C" void probe()
{
    hal::rwc::set(hal::rwc::SetRwc {.value = 16u, .clear_dvalid = hal::rwc::ClearDvalid::SrcA});
}

//--- setrwc-save-and-sp.cpp
#include "hal/rwc/counters.h"

extern "C" void probe()
{
    hal::rwc::set(hal::rwc::SetRwc {.value = 8u, .dest = hal::rwc::DestSetMode::Save, .sfpu_sp = true});
}

//--- setrwc-val-oob.cpp
#include "hal/rwc/counters.h"

extern "C" void probe()
{
    hal::rwc::set(hal::rwc::SetRwc {.value = 1024u, .dest = hal::rwc::DestSetMode::Set});
}

//--- incrwc-empty.cpp
#include "hal/rwc/counters.h"

extern "C" void probe()
{
    hal::rwc::set(hal::rwc::IncRwc {});
}

//--- incrwc-srca-oob.cpp
#include "hal/rwc/counters.h"

extern "C" void probe()
{
    hal::rwc::set(hal::rwc::IncRwc {.src_a = hal::rwc::Step(32u)});
}

//--- incrwc-srcb-oob.cpp
#include "hal/rwc/counters.h"

extern "C" void probe()
{
    hal::rwc::set(hal::rwc::IncRwc {.src_b = hal::rwc::AdvanceCr(32u)});
}

//--- incrwc-dest-oob.cpp
#include "hal/rwc/counters.h"

extern "C" void probe()
{
    hal::rwc::set(hal::rwc::IncRwc {.dest = hal::rwc::Step(256u)});
}
