// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT
// RUN: %split-file %s %t
//
// RUN: %{diagnose} %t/standalone-counters.cpp
// RUN: %{diagnose} %t/standalone-planner.cpp
//
// Counter planner, count and operation validation.
// RUN: not %{diagnose} %t/empty-nttp.cpp 2>&1 | FileCheck %s --check-prefix=EMPTY_DESC
// RUN: not %{diagnose} %t/step-zero-only.cpp 2>&1 | FileCheck %s --check-prefix=EMPTY_DESC
// RUN: not %{diagnose} %t/forged-clear-dvalid.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_CLEAR_DVALID
// RUN: not %{diagnose} %t/nttp-dest-oob.cpp 2>&1 | FileCheck %s --check-prefix=DEST_INVALID
// RUN: not %{diagnose} %t/nttp-srca-step-oob.cpp 2>&1 | FileCheck %s --check-prefix=SRCA_INVALID
// RUN: not %{diagnose} %t/nttp-sfpu-oob.cpp 2>&1 | FileCheck %s --check-prefix=SFPU_INVALID
// RUN: not %{diagnose} %t/forged-srca-save.cpp 2>&1 | FileCheck %s --check-prefix=SRCA_INVALID
// RUN: not %{diagnose} %t/multi-op-distinct-set.cpp 2>&1 | FileCheck %s --check-prefix=SINGLE_INSTR_ONLY
// RUN: not %{diagnose} %t/multi-op-mixed-step-set.cpp 2>&1 | FileCheck %s --check-prefix=SINGLE_INSTR_ONLY
// RUN: not %{diagnose} %t/multi-op-wide-cr-and-step.cpp 2>&1 | FileCheck %s --check-prefix=SINGLE_INSTR_ONLY
// RUN: not %{diagnose} %t/multi-op-save-and-sp.cpp 2>&1 | FileCheck %s --check-prefix=SINGLE_INSTR_ONLY
// RUN: not %{diagnose} %t/multi-op-save-zero-and-sp.cpp 2>&1 | FileCheck %s --check-prefix=SINGLE_INSTR_ONLY
// RUN: not %{diagnose} %t/empty-op.cpp 2>&1 | FileCheck %s --check-prefix=EMPTY_DESC
// RUN: not %{diagnose} %t/empty-count.cpp 2>&1 | FileCheck %s --check-prefix=EMPTY_DESC
// RUN: not %{diagnose} %t/invalid-count.cpp 2>&1 | FileCheck %s --check-prefix=DEST_INVALID
// RUN: not %{diagnose} %t/src-rejects-save.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{diagnose} %t/dest-rejects-step-back.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{diagnose} %t/fidelity-rejects-set.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{diagnose} %t/sfpu-sp-rejects-step.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{diagnose} %t/sfpu-sp-rejects-cr.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{diagnose} %t/sfpu-sp-rejects-rewind.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{diagnose} %t/sfpu-sp-rejects-save.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
//
// Both issue and encoding require static descriptors, including the increment values.
// RUN: not %{diagnose} %t/runtime-issue.cpp 2>&1 | FileCheck %s --check-prefix=NONCONST
// RUN: not %{diagnose} %t/runtime-encode.cpp 2>&1 | FileCheck %s --check-prefix=NONCONST
// RUN: not %{diagnose} %t/runtime-mask.cpp 2>&1 | FileCheck %s --check-prefix=NONCONST
// RUN: not %{diagnose} %t/retired-issue.cpp 2>&1 | FileCheck %s --check-prefix=NO_ISSUE
// RUN: not %{diagnose} %t/retired-encode.cpp 2>&1 | FileCheck %s --check-prefix=NO_ENCODE
// RUN: not %{diagnose} %t/retired-dest.cpp 2>&1 | FileCheck %s --check-prefix=NO_DEST
// RUN: not %{diagnose} %t/runtime-dest.cpp 2>&1 | FileCheck %s --check-prefix=NONCONST
// RUN: not %{diagnose} %t/incrwc-srcb-oob.cpp 2>&1 | FileCheck %s --check-prefix=SRCB_INVALID
// RUN: not %{diagnose} %t/incrwc-dest-oob.cpp 2>&1 | FileCheck %s --check-prefix=DEST_INVALID

// EMPTY_DESC: error: static assertion failed: Counters descriptor must update at least one counter or clear a source bank
// EMPTY_DESC-NOT: A HAL sequence must not be empty
// EMPTY_DESC-NOT: __builtin_trap
// INVALID_CLEAR_DVALID: error: static assertion failed: Counters clear_dvalid must be None, SrcA, SrcB, or Both
// DEST_INVALID: error: static assertion failed: Counters dest operation or value is invalid
// DEST_INVALID-NOT: __builtin_trap
// SRCA_INVALID: error: static assertion failed: Counters src_a operation or value is invalid
// SFPU_INVALID: error: static assertion failed: Counters sfpu_sp value must fit in 10 bits (<= 1023)
// SINGLE_INSTR_ONLY: error: static assertion failed: This MOP slot takes a sequence of exactly 1 instruction
// BAD_CONVERSION: {{error: could not convert|cannot convert}}
// SRCB_INVALID: error: static assertion failed: Counters src_b operation or value is invalid
// NONCONST: '{{value|mask}}' is not a constant expression
// NO_ISSUE: error: no matching function for call to {{.*}}set
// NO_ENCODE: error: no matching function for call to {{.*}}set(
// NO_DEST: error: 'set_dest' is not a member of
// NO_DEST: error: 'set_dest_operation' is not a member of
// clang-format on

//--- standalone-counters.cpp
#include "hal/rwc/counters.h"

static_assert(hal::rwc::FidelityUpdate {hal::rwc::Clear {}}.clear);

//--- standalone-planner.cpp
#include <cstdint>

#include "ckernel_ops.h"
#include "hal/rwc/planner.h"

namespace rwc = hal::rwc;

// The only word of a one-instruction plan.
template <hal::Operation Op>
constexpr std::uint32_t word(hal::Sequence<Op>)
{
    return Op.word;
}

static_assert(rwc::operation::set<rwc::reset_all_math()>().count == 1u);
static_assert(rwc::operation::set<rwc::Counters {.src_a = rwc::Step(0u), .dest = rwc::Set(8u)}>().count == 1u);
static_assert(rwc::operation::set<rwc::Counters {.src_a = rwc::Set(16u), .dest = rwc::AdvanceCr(16u)}>().count == 1u);
static_assert(rwc::operation::set<rwc::Counters {.dest = rwc::Save(0u), .sfpu_sp = rwc::Clear {}}>().count == 2u);
static_assert(rwc::operation::set<rwc::Counters {.src_a = rwc::Step(4u), .src_b = rwc::Set(16u), .dest = rwc::Set(64u)}>().count == 3u);
static_assert(rwc::operation::set<rwc::Counters {.src_a = rwc::Set(1u), .src_b = rwc::Set(2u), .dest = rwc::Set(3u), .sfpu_sp = rwc::Set(4u)}>().count == 4u);

// Layer 2 single-instruction SETRWC (0x37) bit-exact parity via operation<Descriptor>().
static_assert(word(rwc::operation::set<rwc::reset_all_math()>()) == TT_OP_SETRWC(0u, 0u, 0u, 0x0fu));
static_assert(word(rwc::operation::set<rwc::reset_all_math(rwc::ClearDvalid::SrcB)>()) == TT_OP_SETRWC(2u, 0u, 0u, 0x0fu));
static_assert(
    word(rwc::operation::set<rwc::Counters {.src_a = rwc::Clear {}, .src_b = rwc::Clear {}, .clear_dvalid = rwc::ClearDvalid::Both}>()) ==
    TT_OP_SETRWC(3u, 0u, 0u, 0x03u));
static_assert(word(rwc::operation::set<rwc::Counters {.dest = rwc::Set(0x3ffu)}>()) == TT_OP_SETRWC(0u, 0u, 0x3ffu, 0x04u));
static_assert(
    word(rwc::operation::set<rwc::Counters {
             .src_a = rwc::Set(64u), .dest = rwc::Set(64u), .fidelity = rwc::Clear {}, .clear_dvalid = rwc::ClearDvalid::SrcA}>()) ==
    TT_OP_SETRWC(1u, 0u, 64u, 0x0du));
static_assert(word(rwc::operation::set<rwc::Counters {.sfpu_sp = rwc::Set(0x123u)}>()) == TT_OP_SETRWC(0u, 0u, 0x123u, 0x10u));
static_assert(word(rwc::operation::set<rwc::Counters {.fidelity = rwc::Clear {}}>()) == TT_OP_SETRWC(0u, 0u, 0u, 0x08u));
static_assert(word(rwc::operation::set<rwc::Counters {.dest = rwc::AdvanceCr(512u)}>()) == TT_OP_SETRWC(0u, 0x4u, 512u, 0x04u));
static_assert(
    word(rwc::operation::set<rwc::Counters {
             .src_a = rwc::Rewind {}, .src_b = rwc::Rewind {}, .fidelity = rwc::Clear {}, .clear_dvalid = rwc::ClearDvalid::Both}>()) ==
    TT_OP_SETRWC(3u, 0x3u, 0u, 0x0bu));

// Rewind alone remains meaningful despite its zero increment (prefers INCRWC on equal-cost tie).
static_assert(word(rwc::operation::set<rwc::Counters {.dest = rwc::Rewind {}}>()) == TT_OP_INCRWC(0x4u, 0u, 0u, 0u));

// Equal-cost in-range AdvanceCr prefers INCRWC to avoid the SETRWC math stall.
static_assert(word(rwc::operation::set<rwc::Counters {.dest = rwc::AdvanceCr(8u)}>()) == TT_OP_INCRWC(0x4u, 0u, 0u, 8u));
static_assert(word(rwc::operation::set<rwc::Counters {.src_a = rwc::AdvanceCr(8u), .dest = rwc::AdvanceCr(8u)}>()) == TT_OP_INCRWC(0x5u, 8u, 0u, 8u));

// Mixed-mode single SETRWC: Clear + Rewind, Clear + Save, Set + AdvanceCr + Fidelity.
static_assert(
    word(rwc::operation::set<rwc::Counters {
             .src_a        = rwc::Clear {},
             .src_b        = rwc::Clear {},
             .dest         = rwc::Rewind {},
             .fidelity     = rwc::Clear {},
             .clear_dvalid = rwc::ClearDvalid::Both,
         }>()) == TT_OP_SETRWC(3u, 0x4u, 0u, 0x0fu));
static_assert(
    word(rwc::operation::set<rwc::Counters {
             .src_a        = rwc::Clear {},
             .src_b        = rwc::Clear {},
             .dest         = rwc::Save {},
             .fidelity     = rwc::Clear {},
             .clear_dvalid = rwc::ClearDvalid::SrcA,
         }>()) == TT_OP_SETRWC(1u, 0xcu, 0u, 0x0fu));
static_assert(
    word(rwc::operation::set<rwc::Counters {.src_a = rwc::Set(16u), .dest = rwc::AdvanceCr(16u), .fidelity = rwc::Clear {}}>()) ==
    TT_OP_SETRWC(0u, 0x4u, 16u, 0x0du));

// Dest AdvanceCr (not Save) CAN share a SETRWC with SfpuSp.
static_assert(word(rwc::operation::set<rwc::Counters {.dest = rwc::AdvanceCr(8u), .sfpu_sp = rwc::Set(8u)}>()) == TT_OP_SETRWC(0u, 0x4u, 8u, 0x14u));

// Step(0) normalization: emits 1 SETRWC, no empty INCRWC.
static_assert(word(rwc::operation::set<rwc::Counters {.src_a = rwc::Step(0u), .dest = rwc::Set(8u)}>()) == TT_OP_SETRWC(0u, 0u, 8u, 0x04u));

// Layer 2 single-instruction INCRWC (0x38) bit-exact parity (including boundary 31/255).
static_assert(
    word(rwc::operation::set<rwc::Counters {.src_a = rwc::Step(31u), .src_b = rwc::Step(17u), .dest = rwc::Step(255u)}>()) == TT_OP_INCRWC(0u, 31u, 17u, 255u));
static_assert(
    word(rwc::operation::set<rwc::Counters {.src_a = rwc::Rewind {}, .src_b = rwc::AdvanceCr(8u), .dest = rwc::AdvanceCr(64u)}>()) ==
    TT_OP_INCRWC(7u, 0u, 8u, 64u));
static_assert(
    word(rwc::operation::set<rwc::Counters {.src_a = rwc::Step(1u), .src_b = rwc::AdvanceCr(31u), .dest = rwc::AdvanceCr(255u)}>()) ==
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
#include "hal/mop.h"
#include "hal/rwc/planner.h"

void probe()
{
    (void)hal::mop::outer<1>(
        hal::rwc::operation::set<hal::rwc::Counters {.src_a = hal::rwc::Set(16u), .dest = hal::rwc::Set(64u)}>(),
        hal::mop::inner<1>(hal::nop::operation::thread()));
}

//--- multi-op-mixed-step-set.cpp
#include "hal/mop.h"
#include "hal/rwc/planner.h"

void probe()
{
    (void)hal::mop::outer<1>(
        hal::rwc::operation::set<hal::rwc::Counters {.src_a = hal::rwc::Step(8u), .dest = hal::rwc::Set(64u)}>(),
        hal::mop::inner<1>(hal::nop::operation::thread()));
}

//--- multi-op-wide-cr-and-step.cpp
#include "hal/mop.h"
#include "hal/rwc/planner.h"

void probe()
{
    (void)hal::mop::outer<1>(
        hal::rwc::operation::set<hal::rwc::Counters {.src_a = hal::rwc::Step(8u), .dest = hal::rwc::AdvanceCr(256u)}>(),
        hal::mop::inner<1>(hal::nop::operation::thread()));
}

//--- multi-op-save-and-sp.cpp
#include "hal/mop.h"
#include "hal/rwc/planner.h"

void probe()
{
    (void)hal::mop::outer<1>(
        hal::rwc::operation::set<hal::rwc::Counters {.dest = hal::rwc::Save(8u), .sfpu_sp = hal::rwc::Set(8u)}>(),
        hal::mop::inner<1>(hal::nop::operation::thread()));
}

//--- multi-op-save-zero-and-sp.cpp
#include "hal/mop.h"
#include "hal/rwc/planner.h"

void probe()
{
    (void)hal::mop::outer<1>(
        hal::rwc::operation::set<hal::rwc::Counters {.dest = hal::rwc::Save(0u), .sfpu_sp = hal::rwc::Clear {}}>(),
        hal::mop::inner<1>(hal::nop::operation::thread()));
}

//--- empty-op.cpp
#include "hal/rwc/planner.h"

void probe()
{
    (void)hal::rwc::operation::set<hal::rwc::Counters {}>();
}

//--- empty-count.cpp
#include "hal/rwc/planner.h"

constexpr auto count = hal::rwc::operation::set<hal::rwc::Counters {}>().count;

//--- invalid-count.cpp
#include "hal/rwc/planner.h"

constexpr auto count = hal::rwc::operation::set<hal::rwc::Counters {.dest = hal::rwc::Step(256u)}>().count;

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

//--- runtime-issue.cpp
#include "hal/rwc.h"
namespace rwc = hal::rwc;

void probe(std::uint32_t value)
{
    rwc::set<rwc::Counters {.src_a = rwc::Step(value)}>();
}

//--- runtime-encode.cpp
#include "hal/rwc.h"
namespace rwc = hal::rwc;

void probe(std::uint32_t value)
{
    (void)rwc::operation::set<rwc::Counters {.dest = rwc::AdvanceCr(value)}>();
}

//--- runtime-mask.cpp
#include "hal/rwc.h"
namespace rwc = hal::rwc;

void probe(rwc::ClearDvalid mask)
{
    rwc::set<rwc::reset_all_math(mask)>();
}

//--- retired-issue.cpp
#include "hal/rwc.h"

void probe(hal::rwc::Counters counters)
{
    hal::rwc::set(counters);
}

//--- retired-encode.cpp
#include "hal/rwc.h"

void probe(hal::rwc::Counters counters)
{
    (void)hal::rwc::operation::set(counters);
}

//--- retired-dest.cpp
#include "hal/rwc.h"

void probe(std::uint32_t value)
{
    hal::rwc::set_dest(value);
    (void)hal::rwc::set_dest_operation(value);
}

//--- runtime-dest.cpp
#include "hal/rwc.h"
namespace rwc = hal::rwc;

void probe(std::uint32_t value)
{
    rwc::set<rwc::Counters {.dest = rwc::Set(value)}>();
}

//--- incrwc-srcb-oob.cpp
#include "hal/rwc.h"
namespace rwc = hal::rwc;

void probe()
{
    rwc::set<rwc::Counters {.src_b = rwc::Step(32u)}>();
}

//--- incrwc-dest-oob.cpp
#include "hal/rwc.h"
namespace rwc = hal::rwc;

void probe()
{
    (void)rwc::operation::set<rwc::Counters {.dest = rwc::Step(256u)}>();
}
