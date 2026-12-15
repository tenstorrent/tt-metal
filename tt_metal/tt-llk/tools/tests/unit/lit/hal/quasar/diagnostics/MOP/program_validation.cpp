// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread}
// RUN: %split-file %s %t
// RUN: %{diagnose} %t/valid.cpp
// RUN: %{diagnose} -DENABLE_LLK_ASSERT %t/valid.cpp
// RUN: not %{diagnose} %t/if-clear-three-ops.cpp 2>&1 | FileCheck %s --check-prefix=IF_CLEAR_SHAPE
// RUN: not %{diagnose} %t/if-clear-six-ops.cpp 2>&1 | FileCheck %s --check-prefix=IF_CLEAR_SHAPE
// RUN: not %{diagnose} %t/b-without-skip-b.cpp 2>&1 | FileCheck %s --check-prefix=B_PAIR
// RUN: not %{diagnose} %t/skip-b-without-b.cpp 2>&1 | FileCheck %s --check-prefix=B_PAIR
// RUN: not %{diagnose} %t/template1-outer-count-zero.cpp 2>&1 | FileCheck %s --check-prefix=REG_COUNT_RANGE
// RUN: not %{diagnose} %t/template1-inner-count-zero.cpp 2>&1 | FileCheck %s --check-prefix=REG_COUNT_RANGE
// RUN: not %{diagnose} %t/template1-inner-count-zero-start-end.cpp 2>&1 | FileCheck %s --check-prefix=REG_COUNT_RANGE
// RUN: not %{diagnose} %t/template1-second-end-without-end.cpp 2>&1 | FileCheck %s --check-prefix=SECOND_END
// RUN: not %{diagnose} %t/template1-outer-count-too-wide.cpp 2>&1 | FileCheck %s --check-prefix=REG_COUNT_RANGE
// RUN: not %{diagnose} %t/template1-inner-count-too-wide.cpp 2>&1 | FileCheck %s --check-prefix=REG_COUNT_RANGE
// RUN: not %{diagnose} %t/patch-not-last-op.cpp 2>&1 | FileCheck %s --check-prefix=PATCH_FIELD
// RUN: not %{diagnose} %t/update-empty.cpp 2>&1 | FileCheck %s --check-prefix=UPDATE_EMPTY
// RUN: not %{diagnose} %t/update-bank-empty.cpp 2>&1 | FileCheck %s --check-prefix=UPDATE_EMPTY
// RUN: not %{diagnose} %t/update-duplicate.cpp 2>&1 | FileCheck %s --check-prefix=UPDATE_UNIQUE
// RUN: not %{diagnose} %t/operation-t0-count-zero.cpp 2>&1 | FileCheck %s --check-prefix=T0_COUNT
// RUN: not %{diagnose} %t/operation-t0-count-too-large.cpp 2>&1 | FileCheck %s --check-prefix=T0_COUNT
// RUN: not %{diagnose} %t/operation-t0-long-count.cpp 2>&1 | FileCheck %s --check-prefix=T0_MASK_HIGH
// RUN: not %{diagnose} %t/operation-t0-bad-bank.cpp 2>&1 | FileCheck %s --check-prefix=BAD_BANK
// RUN: not %{diagnose} %t/operation-t0-bad-action.cpp 2>&1 | FileCheck %s --check-prefix=BAD_ACTION
// RUN: not %{diagnose} %t/operation-t1-outer-override-too-wide.cpp 2>&1 | FileCheck %s --check-prefix=T1_OUTER_OVR
// RUN: not %{diagnose} %t/operation-t1-inner-override-too-wide.cpp 2>&1 | FileCheck %s --check-prefix=T1_INNER_OVR
// RUN: not %{diagnose} %t/cfg-template1-direct-construct.cpp 2>&1 | FileCheck %s --check-prefix=CFG_PRIVATE
// RUN: not %{diagnose} %t/cfg-template0-direct-construct.cpp 2>&1 | FileCheck %s --check-prefix=CFG_PRIVATE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-run-t0-count-zero.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-run-t0-count-zero.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-run-t0-count-129.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-run-t0-count-129.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-run-t1-outer-1024.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-run-t1-outer-1024.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-run-t1-inner-512.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-run-t1-inner-512.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-update-count-1024.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-update-count-1024.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-update-outer-zero.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-update-outer-zero.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-update-inner-zero.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-update-inner-zero.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/const-program-bad-bank.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/const-program-bad-bank.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR

// IF_CLEAR_SHAPE: error: static assertion failed: Template 0 MOP if_clear takes {a0}, {a0, b}, {a0, a1, a2, a3} or {a0, a1, a2, a3, b}
// B_PAIR: error: static assertion failed: Template 0 MOP issues InsnB and SkipB under one flag
// PATCH_FIELD: error: static assertion failed: Template 1 MOP patch replaces last_outer or last_inner
// UPDATE_EMPTY: error: static assertion failed: Template 1 MOP update takes at least one word
// UPDATE_UNIQUE: error: static assertion failed: Template 1 MOP update takes each word at most once

// SECOND_END: in 'constexpr' expansion of 'hal::mop::loop(
// SECOND_END: in 'constexpr' expansion of 'hal::detail::require({{.*}}"Template 1 MOP second end op is never issued without an end op"))'
// SECOND_END: error: '__builtin_trap()' is not a constant expression
// REG_COUNT_RANGE: in 'constexpr' expansion of 'hal::mop::loop(
// REG_COUNT_RANGE: in 'constexpr' expansion of 'hal::detail::require({{.*}}"Template 1 MOP register loop count must be in [1, 1023]"
// REG_COUNT_RANGE: error: '__builtin_trap()' is not a constant expression
// T0_COUNT: in 'constexpr' expansion of 'hal::detail::require({{.*}}"Template 0 MOP inline count must be in [1, 128]"
// T0_COUNT: error: '__builtin_trap()' is not a constant expression
// T0_MASK_HIGH: in 'constexpr' expansion of 'hal::detail::require({{.*}}"Template 0 MOP operation cannot write the high 24 mask bits
// T0_MASK_HIGH: error: '__builtin_trap()' is not a constant expression
// BAD_BANK: in 'constexpr' expansion of 'hal::detail::require({{.*}}"MOP bank must be Bank0 or Bank1"
// BAD_BANK: error: '__builtin_trap()' is not a constant expression
// BAD_ACTION: in 'constexpr' expansion of 'hal::detail::require({{.*}}"MOP bank action must be Keep or Release"
// BAD_ACTION: error: '__builtin_trap()' is not a constant expression
// T1_OUTER_OVR: in 'constexpr' expansion of 'hal::detail::require({{.*}}"Template 1 MOP inline outer count override must fit in 10 bits"
// T1_OUTER_OVR: error: '__builtin_trap()' is not a constant expression
// T1_INNER_OVR: in 'constexpr' expansion of 'hal::detail::require({{.*}}"Template 1 MOP inline inner count override must fit in 9 bits"
// T1_INNER_OVR: error: '__builtin_trap()' is not a constant expression
// CFG_PRIVATE: error: {{.*}} is private within this context
// CONST_ERR: error: call to 'hal::detail::fail_compile_time' declared with attribute error: HAL requirement violated by a compile-time constant
// clang-format on

//--- configs.h
#pragma once

#include <cstdint>

#include "hal/mop.h"

namespace mop = hal::mop;

inline constexpr std::uint32_t OP = 0x10001000;

//--- valid.cpp
#include "configs.h"

using T0 = mop::Runner<mop::MopTemplate::Template0>;
using T1 = mop::Runner<mop::MopTemplate::Template1>;

// Verify absolute bit-level instruction words:
// MOP opcode = 0x01, [23] mop_type, [22] done, [21:15] loop_count, [14:0] zmask_lo8_or_loop_count.
static_assert(static_cast<std::uint32_t>(T0 {.count = 1, .mask = 0x00}.operation()) == 0x01000000u);
// Runs of at most 8 iterations never read bits [31:8], so unused high mask bits are accepted and masked off.
static_assert(static_cast<std::uint32_t>(T0 {.count = 1, .mask = 0x100u}.operation()) == 0x01000000u);
static_assert(static_cast<std::uint32_t>(T0 {.count = 8, .mask = 0xabcdef12u}.operation()) == 0x01038012u);
static_assert(static_cast<std::uint32_t>(T0 {.count = 8, .mask = 0xff}.operation()) == 0x010380ffu);
static_assert(static_cast<std::uint32_t>(T0 {.count = 8, .mask = 0xff, .bank = mop::Bank::Bank1}.operation()) == 0x014380ffu);
static_assert(static_cast<std::uint32_t>(T0 {.count = 128, .mask = 0x123456ab, .mask_high = mop::MaskHigh::Preset}.operation()) == 0x013f80abu);
static_assert(static_cast<std::uint32_t>(T0 {.count = 4, .mask = 0x55}.operation(mop::BankAction::Keep)) == 0x01018055u);
static_assert(static_cast<std::uint32_t>(T0 {.count = 4, .mask = 0x55}.operation(mop::BankAction::Release)) == 0x01418055u);

// Verify CTAD with `mop::cfg` works for both Template 0 and Template 1 invariant-preserving configs.
constexpr mop::cfg t0_ctad = mop::foreach_mask_bit(mop::if_clear(OP));
constexpr mop::cfg t1_ctad = mop::loop(2u, mop::loop(3u, OP));

// Template 1: [23]=1, [22]=done, [18:9]=10-bit outer override, [8:0]=9-bit inner override.
static_assert(static_cast<std::uint32_t>(T1 {}.operation()) == 0x01800000u);
static_assert(static_cast<std::uint32_t>(T1 {.bank = mop::Bank::Bank1}.operation()) == 0x01c00000u);
static_assert(static_cast<std::uint32_t>(T1 {}.operation(mop::BankAction::Keep)) == 0x01800000u);
static_assert(static_cast<std::uint32_t>(T1 {}.operation(mop::BankAction::Release)) == 0x01c00000u);
static_assert(static_cast<std::uint32_t>(T1 {.outer_count = 1023u, .inner_count = 511u}.operation()) == 0x0187ffffu);
static_assert(static_cast<std::uint32_t>(T1 {.outer_count = 0x2a5u, .inner_count = 0x15au, .bank = mop::Bank::Bank1}.operation()) == 0x01c54b5au);
static_assert(static_cast<std::uint32_t>(T1 {.outer_count = 1u, .inner_count = 0u}.operation(mop::BankAction::Release)) == 0x01c00200u);

// Register loop lengths allow full 10-bit [1, 1023], including inner == 1023 (> 9-bit inline inner override).
constexpr auto full_reg_counts = mop::loop(1023u, mop::loop(1023u, OP));
constexpr auto single_outer    = mop::loop(1u, mop::loop(1u, OP)).patch(mop::last_inner, OP);

void valid_calls()
{
    mop::program(full_reg_counts);
    mop::program(single_outer, mop::Bank::Bank1);
    mop::program_queued(single_outer);
    mop::update(mop::outer_count(1u));
    mop::update(mop::Bank::Bank1, mop::inner_count(1023u));
}

//--- if-clear-three-ops.cpp
#include "configs.h"

constexpr auto bad = mop::if_clear(OP, OP, OP);

//--- if-clear-six-ops.cpp
#include "configs.h"

constexpr auto bad = mop::if_clear(OP, OP, OP, OP, OP, OP);

//--- b-without-skip-b.cpp
#include "configs.h"

constexpr auto bad = mop::foreach_mask_bit(mop::if_clear(OP, OP), mop::otherwise(OP));

//--- skip-b-without-b.cpp
#include "configs.h"

constexpr auto bad = mop::foreach_mask_bit(mop::if_clear(OP), mop::otherwise(OP, OP));

//--- template1-outer-count-zero.cpp
#include "configs.h"

constexpr auto bad = mop::loop(0, mop::loop(1, OP));

//--- template1-inner-count-zero.cpp
#include "configs.h"

constexpr auto bad = mop::loop(4, mop::loop(0, OP));

//--- template1-inner-count-zero-start-end.cpp
#include "configs.h"

constexpr auto bad = mop::loop(1, OP, mop::loop(0, OP), OP);

//--- template1-second-end-without-end.cpp
#include "configs.h"

constexpr auto bad = mop::loop(2, mop::loop(3, OP), TT_OP_NOP, OP);

//--- template1-outer-count-too-wide.cpp
#include "configs.h"

constexpr auto bad = mop::loop(1024, mop::loop(1, OP));

//--- template1-inner-count-too-wide.cpp
#include "configs.h"

constexpr auto bad = mop::loop(1, mop::loop(1024, OP));

//--- patch-not-last-op.cpp
#include "configs.h"

constexpr auto bad = mop::loop(1, mop::loop(1, OP)).patch(mop::Field<5> {}, OP);

//--- update-empty.cpp
#include "configs.h"

void probe()
{
    mop::update();
}

//--- update-bank-empty.cpp
#include "configs.h"

void probe()
{
    mop::update(mop::Bank::Bank1);
}

//--- update-duplicate.cpp
#include "configs.h"

void probe(const std::uint32_t a, const std::uint32_t b)
{
    mop::update(mop::inner_count(a), mop::inner_count(b));
}

//--- operation-t0-count-zero.cpp
#include "configs.h"

constexpr std::uint32_t bad = mop::Runner<mop::MopTemplate::Template0> {.count = 0}.operation();

//--- operation-t0-count-too-large.cpp
#include "configs.h"

constexpr std::uint32_t bad = mop::Runner<mop::MopTemplate::Template0> {.count = 129, .mask_high = mop::MaskHigh::Preset}.operation();

//--- operation-t0-long-count.cpp
#include "configs.h"

// With MaskHigh::Auto the encoding cannot carry the MOP_CFG a run of 9 needs on Quasar.
constexpr std::uint32_t bad = mop::Runner<mop::MopTemplate::Template0> {.count = 9}.operation();

//--- cfg-template1-direct-construct.cpp
#include "configs.h"

constexpr auto bad = decltype(mop::loop(1u, mop::loop(1u, OP))) {1024u, 1u, TT_OP_NOP, TT_OP_NOP, TT_OP_NOP, OP, TT_OP_NOP, OP, OP};

//--- cfg-template0-direct-construct.cpp
#include "configs.h"

constexpr auto bad = decltype(mop::foreach_mask_bit(mop::if_clear(OP))) {OP, TT_OP_NOP, TT_OP_NOP, TT_OP_NOP, TT_OP_NOP, TT_OP_NOP, TT_OP_NOP};

//--- operation-t0-bad-bank.cpp
#include "configs.h"

constexpr std::uint32_t bad = mop::Runner<mop::MopTemplate::Template0> {.count = 1, .bank = static_cast<mop::Bank>(2)}.operation();

//--- operation-t0-bad-action.cpp
#include "configs.h"

constexpr std::uint32_t bad = mop::Runner<mop::MopTemplate::Template0> {.count = 1}.operation(static_cast<mop::BankAction>(2));

//--- operation-t1-outer-override-too-wide.cpp
#include "configs.h"

constexpr std::uint32_t bad = mop::Runner<mop::MopTemplate::Template1> {.outer_count = 1024u}.operation();

//--- operation-t1-inner-override-too-wide.cpp
#include "configs.h"

// Inline inner override is 9 bits ([0, 511]), narrower than the 10-bit LOOP1_LEN register.
constexpr std::uint32_t bad = mop::Runner<mop::MopTemplate::Template1> {.inner_count = 512u}.operation();

//--- const-run-t0-count-zero.cpp
#include "configs.h"

void probe()
{
    mop::Runner<mop::MopTemplate::Template0>::run(0, 1);
}

//--- const-run-t0-count-129.cpp
#include "configs.h"

void probe()
{
    mop::Runner<mop::MopTemplate::Template0>::run(129, 1);
}

//--- const-run-t1-outer-1024.cpp
#include "configs.h"

void probe()
{
    mop::Runner<mop::MopTemplate::Template1>::run(1024u);
}

//--- const-run-t1-inner-512.cpp
#include "configs.h"

void probe()
{
    mop::Runner<mop::MopTemplate::Template1>::run(0u, 512u);
}

//--- const-update-count-1024.cpp
#include "configs.h"

void probe()
{
    mop::update(mop::inner_count, 1024u);
}

//--- const-update-outer-zero.cpp
#include "configs.h"

void probe()
{
    mop::update(mop::outer_count, 0u);
}

//--- const-update-inner-zero.cpp
#include "configs.h"

void probe()
{
    mop::update(mop::inner_count, 0u);
}

//--- const-program-bad-bank.cpp
#include "configs.h"

void probe()
{
    mop::program(mop::loop(1, mop::loop(1, OP)), static_cast<mop::Bank>(2));
}
