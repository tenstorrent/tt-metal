// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT
// RUN: %split-file %s %t
// RUN: %{diagnose} %t/valid.cpp
// RUN: %{diagnose} -DENABLE_LLK_ASSERT %t/valid.cpp
// RUN: not %{diagnose} %t/runtime-settings.cpp 2>&1 | FileCheck %s --check-prefix=NONCONSTANT
// RUN: not %{diagnose} %t/retired.cpp 2>&1 | FileCheck %s --check-prefix=RETIRED
// RUN: not %{diagnose} %t/invalid-settings.cpp 2>&1 | FileCheck %s --check-prefix=INVALID
// RUN: not %{diagnose} %t/invalid-handles.cpp 2>&1 | FileCheck %s --check-prefix=HANDLE
// RUN: not %{diagnose} %t/mixed-selectors.cpp 2>&1 | FileCheck %s --check-prefix=MIXED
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
// RUN: not %{diagnose} %t/raw-instructions.cpp 2>&1 | FileCheck %s --check-prefix=RAW
// RUN: not %{diagnose} %t/sequence-slots.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_SLOTS
// RUN: not %{diagnose} %t/operation-counts.cpp 2>&1 | FileCheck %s --check-prefix=OP_COUNT
// RUN: not %{diagnose} %t/operation-t0-count-zero.cpp 2>&1 | FileCheck %s --check-prefix=T0_COUNT
// RUN: not %{diagnose} %t/operation-t0-count-too-large.cpp 2>&1 | FileCheck %s --check-prefix=T0_COUNT
// RUN: not %{diagnose} %t/operation-t0-long-count.cpp 2>&1 | FileCheck %s --check-prefix=T0_MASK_HIGH
// RUN: not %{diagnose} %t/operation-t0-bad-bank.cpp 2>&1 | FileCheck %s --check-prefix=BAD_BANK
// RUN: not %{diagnose} %t/operation-t0-bad-action.cpp 2>&1 | FileCheck %s --check-prefix=BAD_ACTION
// RUN: not %{diagnose} %t/operation-t1-outer-override-too-wide.cpp 2>&1 | FileCheck %s --check-prefix=T1_OUTER_OVR
// RUN: not %{diagnose} %t/operation-t1-inner-override-too-wide.cpp 2>&1 | FileCheck %s --check-prefix=T1_INNER_OVR
// RUN: not %{diagnose} %t/operation-t0-mask-above-count.cpp 2>&1 | FileCheck %s --check-prefix=T0_MASK_UNUSED
// RUN: not %{diagnose} %t/run-t0-mask-above-count.cpp 2>&1 | FileCheck %s --check-prefix=T0_MASK_UNUSED
// RUN: not %{diagnose} %t/cfg-template1-direct-construct.cpp 2>&1 | FileCheck %s --check-prefix=CFG_PRIVATE
// RUN: not %{diagnose} %t/cfg-template0-direct-construct.cpp 2>&1 | FileCheck %s --check-prefix=CFG_PRIVATE
// RUN: not %{diagnose} %t/const-run-t0-count-zero.cpp 2>&1 | FileCheck %s --check-prefix=T0_COUNT
// RUN: not %{diagnose} %t/const-run-t0-count-129.cpp 2>&1 | FileCheck %s --check-prefix=T0_COUNT
// RUN: not %{diagnose} %t/const-program-bad-bank.cpp 2>&1 | FileCheck %s --check-prefix=BAD_BANK
// RUN: not %{diagnose} %t/const-run-t1-outer-1024.cpp 2>&1 | FileCheck %s --check-prefix=T1_OUTER_OVR
// RUN: not %{diagnose} %t/const-run-t1-inner-512.cpp 2>&1 | FileCheck %s --check-prefix=T1_INNER_OVR

// NONCONSTANT: error: 'outer' is not a constant expression
// NONCONSTANT: error: 'inner' is not a constant expression
// NONCONSTANT: error: 'program_bank' is not a constant expression
// NONCONSTANT-COUNT-2: error: 'count' is not a constant expression
// NONCONSTANT-COUNT-2: error: 'mask' is not a constant expression
// NONCONSTANT-COUNT-2: error: 'high' is not a constant expression
// NONCONSTANT-COUNT-2: error: 'bank' is not a constant expression
// NONCONSTANT-COUNT-2: error: 'action' is not a constant expression
// NONCONSTANT-COUNT-2: error: 'counts' is not a constant expression
// NONCONSTANT-COUNT-2: error: 'bank' is not a constant expression
// NONCONSTANT-COUNT-2: error: 'action' is not a constant expression
// RETIRED: error: no matching function for call to {{.*}}inner(
// RETIRED: error: no matching function for call to {{.*}}outer(
// RETIRED: error: no matching function for call to {{.*}}program(
// RETIRED-COUNT-2: error: 'update' is not a member of 'mop'
// RETIRED: error: 'last_outer' is not a member of 'mop'
// RETIRED: error: {{.*}} has no member named 'patch'
// RETIRED: error: 'last_inner' is not a member of 'mop'
// RETIRED: error: no matching function for call to {{.*}}run(
// RETIRED: error: no matching function for call to {{.*}}run_queued(
// RETIRED: error: no matching function for call to {{.*}}run(
// RETIRED: error: no matching function for call to {{.*}}run_queued(
// RETIRED: error: too many initializers for 'T0'
// RETIRED: error: too many initializers for 'T1'
// RETIRED-COUNT-2: error: no matching function for call to {{.*}}operation(
// RETIRED: error: no matching function for call to {{.*}}run<4>(
// RETIRED: error: no matching function for call to {{.*}}operation(
// RETIRED: error: no matching function for call to {{.*}}run(
// INVALID-DAG: error: static assertion failed: Template 0 MOP MaskHigh must be Auto or Preset
// INVALID-DAG: error: static assertion failed: MOP bank must be Bank0 or Bank1
// INVALID-DAG: error: static assertion failed: MOP bank action must be Keep or Release
// INVALID-DAG: error: static assertion failed: Template 0 MOP operation cannot write the high 24 mask bits
// HANDLE-DAG: error: static assertion failed: Template 0 MOP inline count must be in [1, 128]
// HANDLE-DAG: error: static assertion failed: Template 0 MOP operation cannot write the high 24 mask bits
// HANDLE-DAG: error: static assertion failed: MOP bank action must be Keep or Release
// HANDLE-DAG: error: static assertion failed: Template 1 MOP inner count override must fit in 9 bits
// MIXED-DAG: error: no matching function for call to {{.*}}run<
// MIXED-DAG: error: no matching function for call to {{.*}}operation<

// IF_CLEAR_SHAPE: error: static assertion failed: Template 0 MOP if_clear takes {a0}, {a0, b}, {a0, a1, a2, a3} or {a0, a1, a2, a3, b}
// B_PAIR: error: static assertion failed: Template 0 MOP issues InsnB and SkipB under one flag
// RAW-DAG: error: no matching function for call to {{.*}}if_clear(
// RAW-DAG: error: static assertion failed: Template 0 MOP if_clear takes hal::Operation instructions
// RAW-DAG: error: no matching function for call to {{.*}}otherwise(
// RAW-DAG: error: no matching function for call to {{.*}}inner<1>(
// RAW-DAG: error: no matching function for call to {{.*}}outer<2>(
// RAW-DAG: error: no matching function for call to {{.*}}outer<3>(
// RAW-DAG: error: no matching function for call to {{.*}}last_outer(
// RAW-DAG: error: no matching function for call to {{.*}}last_inner(
// SEQ_SLOTS-DAG: error: static assertion failed: Template 0 MOP if_clear takes a sequence of 1, 2, 4 or 5 instructions
// SEQ_SLOTS-DAG: error: static assertion failed: Template 0 MOP otherwise takes a sequence of 1 or 2 instructions
// SEQ_SLOTS-DAG: error: static assertion failed: Template 1 MOP inner loop takes a sequence of 1 or 2 instructions
// SEQ_SLOTS-DAG: error: static assertion failed: Template 1 MOP end ops take a sequence of 1 or 2 instructions
// SEQ_SLOTS-DAG: error: static assertion failed: This MOP slot takes a sequence of exactly 1 instruction
// OP_COUNT: error: no matching function for call to {{.*}}inner<
// OP_COUNT: error: no matching function for call to {{.*}}run(

// SECOND_END: in 'constexpr' expansion of 'hal::detail::require({{.*}}"Template 1 MOP second end op is never issued without an end op"))'
// SECOND_END: error: '__builtin_trap()' is not a constant expression
// REG_COUNT_RANGE: error: static assertion failed: Template 1 MOP register loop count must be in [1, 1023]
// T0_COUNT: error: static assertion failed: Template 0 MOP inline count must be in [1, 128]
// T0_MASK_HIGH: error: static assertion failed: Template 0 MOP operation cannot write the high 24 mask bits
// BAD_BANK: error: static assertion failed: MOP bank must be Bank0 or Bank1
// BAD_ACTION: error: static assertion failed: MOP bank action must be Keep or Release
// T1_OUTER_OVR: error: static assertion failed: Template 1 MOP outer count override must fit in 10 bits ([1, 1023], 0 keeps LOOP0_LEN)
// T1_INNER_OVR: error: static assertion failed: Template 1 MOP inner count override must fit in 9 bits ([1, 511], 0 keeps LOOP1_LEN)
// T0_MASK_UNUSED: error: static assertion failed: Template 0 MOP mask sets a bit at or above Count; no iteration reads it
// CFG_PRIVATE: error: {{.*}} is private within this context
// clang-format on

//--- configs.h
#pragma once

#include <cstdint>

#include "hal/mop.h"

namespace mop = hal::mop;

inline constexpr auto OP = hal::nop::operation::scalar();

using T0 = mop::Runner<mop::MopTemplate::Template0>;
using T1 = mop::Runner<mop::MopTemplate::Template1>;

//--- valid.cpp
#include "configs.h"
#include "hal/fpu.h"
#include "hal/rwc/addr_mod.h"

static_assert(!std::is_convertible_v<std::uint32_t, hal::Operation>);
static_assert(!std::is_convertible_v<hal::Operation, std::uint32_t>);

// Verify absolute bit-level instruction words:
// MOP opcode = 0x01, [23] mop_type, [22] done, [21:15] loop_count, [14:0] zmask_lo8_or_loop_count.
static_assert(T0::operation<1>() == 0x01000000u);
static_assert(T0::operation<1, 0x1u>() == 0x01000001u);
static_assert(T0::operation<8, 0x12u>() == 0x01038012u);
static_assert(T0::operation<8, 0xffu>() == 0x010380ffu);
static_assert(T0::operation<8, 0xffu, mop::MaskHigh::Auto, mop::Bank::Bank1>() == 0x014380ffu);
// Runs of 32 or more iterations accept every mask bit.
static_assert(T0::operation<128, 0x123456abu, mop::MaskHigh::Preset>() == 0x013f80abu);
static_assert(T0::operation_queued<4, 0x5u, mop::MaskHigh::Auto, mop::BankAction::Keep>() == 0x01018005u);
static_assert(T0::operation_queued<4, 0x5u>() == 0x01418005u);

// Verify CTAD with `mop::cfg` works for both Template 0 and Template 1 invariant-preserving configs.
constexpr mop::cfg t0_ctad = mop::foreach_mask_bit(mop::if_clear(OP));
constexpr mop::cfg t1_ctad = mop::outer<2>(mop::inner<3>(OP));
static_assert(!std::is_same_v<decltype(t1_ctad), const decltype(mop::outer<1>(mop::inner<3>(OP)))>);
static_assert(!std::is_same_v<decltype(t1_ctad), const decltype(mop::outer<2>(mop::inner<4>(OP)))>);

// Template 1: [23]=1, [22]=done, [18:9]=10-bit outer override, [8:0]=9-bit inner override.
static_assert(T1::operation() == 0x01800000u);
static_assert(T1::operation<mop::Overrides {}, mop::Bank::Bank1>() == 0x01c00000u);
static_assert(T1::operation_queued<mop::Overrides {}, mop::BankAction::Keep>() == 0x01800000u);
static_assert(T1::operation_queued() == 0x01c00000u);
static_assert(T1::operation<mop::Overrides {.outer = 1023u, .inner = 511u}>() == 0x0187ffffu);
static_assert(T1::operation<mop::Overrides {.outer = 0x2a5u, .inner = 0x15au}, mop::Bank::Bank1>() == 0x01c54b5au);
static_assert(T1::operation_queued<mop::Overrides {.outer = 1u}>() == 0x01c00200u);

// Register loop lengths allow full 10-bit [1, 1023], including inner == 1023 (> 9-bit inline inner override).
constexpr auto full_reg_counts = mop::outer<1023>(mop::inner<1023>(OP));
constexpr auto single_outer    = mop::outer<1>(mop::inner<1>(OP)).last_inner(OP);

// A slot group also takes one planned Sequence that fits it; the configuration matches the Operation form.
constexpr auto one  = hal::sequence<OP>;
constexpr auto pair = hal::sequence<OP, OP>;
static_assert(std::is_same_v<decltype(mop::if_clear(pair)), decltype(mop::if_clear(OP, OP))>);
static_assert(std::is_same_v<decltype(mop::if_clear(hal::sequence<pair, pair, one>)), decltype(mop::if_clear(OP, OP, OP, OP, OP))>);
static_assert(std::is_same_v<decltype(mop::otherwise(pair)), decltype(mop::otherwise(OP, OP))>);
static_assert(std::is_same_v<decltype(mop::inner<3>(pair)), decltype(mop::inner<3>(OP, OP))>);
static_assert(std::is_same_v<decltype(mop::outer<2>(one, mop::inner<3>(pair), pair)), decltype(mop::outer<2>(OP, mop::inner<3>(OP, OP), OP, OP))>);
static_assert(std::is_same_v<decltype(mop::outer<2>(mop::inner<3>(one), one)), decltype(mop::outer<2>(mop::inner<3>(OP), OP))>);
static_assert(std::is_same_v<decltype(mop::outer<2>(one, mop::inner<3>(one))), decltype(mop::outer<2>(OP, mop::inner<3>(OP)))>);
constexpr auto sequence_slots = mop::outer<2>(OP, mop::inner<3>(one), pair).last_outer(one).last_inner(one);

void valid_calls()
{
    mop::program(sequence_slots);
    mop::program(full_reg_counts);
    mop::program<mop::Bank::Bank1>(single_outer);
    mop::program_queued(single_outer);
}

void handle_operations()
{
    const auto mask_program = mop::program<mop::Bank::Bank1>(t0_ctad);
    const auto mask_queued  = mop::program_queued(t0_ctad);
    const auto loop_program = mop::program(t1_ctad);
    const auto loop_queued  = mop::program_queued(t1_ctad);
    static_assert(std::is_empty_v<decltype(mask_program)> && std::is_empty_v<decltype(mask_queued)>);
    static_assert(std::is_empty_v<decltype(loop_program)> && std::is_empty_v<decltype(loop_queued)>);
    static_assert(std::is_same_v<decltype(mask_program.operation<1>()), hal::Operation>);
    static_assert(std::is_same_v<decltype(loop_queued.operation()), hal::Operation>);
    static_assert(!std::is_same_v<decltype(mop::program(t1_ctad)), decltype(mop::program<mop::Bank::Bank1>(t1_ctad))>);
    static_assert(mask_program.operation<128, 0x123456abu, mop::MaskHigh::Preset>() == 0x017f80abu);
    static_assert(mask_queued.operation<4, 0x5u, mop::MaskHigh::Auto, mop::BankAction::Keep>() == 0x01018005u);
    static_assert(mask_queued.operation<4, 0x5u>() == 0x01418005u);
    static_assert(loop_program.operation() == 0x01800000u);
    static_assert(loop_program.operation<mop::Overrides {.outer = 1023u, .inner = 511u}>() == 0x0187ffffu);
    static_assert(loop_queued.operation<mop::Overrides {.inner = 3u}, mop::BankAction::Keep>() == 0x01800003u);
    static_assert(loop_queued.operation() == 0x01c00000u);
}

void select_instruction(bool use_second)
{
    constexpr hal::Operation choices[] = {
        hal::fpu::operation::matmul<hal::fpu::Matmul {.address_modifier = hal::rwc::addr_mod<5>, .clear_dvalid = hal::rwc::ClearDvalid::SrcA}>(),
        hal::fpu::operation::matmul<hal::fpu::Matmul {.address_modifier = hal::rwc::addr_mod<5>, .clear_dvalid = hal::rwc::ClearDvalid::SrcB}>()};
    const auto program = mop::program(t1_ctad.last_outer(choices[use_second]));
    program.run<mop::Overrides {.inner = 3u}>();
}

//--- runtime-settings.cpp
#include "configs.h"

void program_settings(std::uint32_t outer, std::uint32_t inner, mop::Bank program_bank)
{
    mop::outer<outer>(mop::inner<1>(OP));
    mop::inner<inner>(OP);
    mop::program<program_bank>(mop::outer<1>(mop::inner<1>(OP)));
}

void issue_settings(std::uint32_t count, std::uint32_t mask, mop::MaskHigh high, mop::Bank bank, mop::BankAction action, mop::Overrides counts)
{
    T0::run<count>();
    (void)T0::operation<count>();
    T0::run<8, mask>();
    (void)T0::operation<8, mask>();
    T0::run_queued<9, 0u, high>();
    (void)T0::operation_queued<9, 0u, high>();
    T0::run<8, 0u, mop::MaskHigh::Auto, bank>();
    (void)T0::operation<8, 0u, mop::MaskHigh::Auto, bank>();
    T0::run_queued<8, 0u, mop::MaskHigh::Auto, action>();
    (void)T0::operation_queued<8, 0u, mop::MaskHigh::Auto, action>();
    T1::run<counts>();
    (void)T1::operation<counts>();
    T1::run<mop::Overrides {}, bank>();
    (void)T1::operation<mop::Overrides {}, bank>();
    T1::run_queued<mop::Overrides {}, action>();
    (void)T1::operation_queued<mop::Overrides {}, action>();
}

//--- retired.cpp
#include "configs.h"

void probe(std::uint32_t count, mop::Bank bank, mop::BankAction action)
{
    mop::inner(count, OP);
    mop::outer(count, mop::inner<1>(OP));
    mop::program(mop::outer<1>(mop::inner<1>(OP)), bank);
    mop::update(mop::inner_count, count);
    mop::update(mop::last_outer, OP);
    (void)mop::outer<1>(mop::inner<1>(OP)).patch(mop::last_inner, OP);
    T0::run(count, 0);
    T0::run_queued(count, 0, action);
    T1::run(bank, count);
    T1::run_queued(action, count);
    (void)T0 {.count = count}.operation();
    (void)T1 {.bank = bank}.operation();
    (void)T0 {}.operation(action);
    (void)T1 {}.operation(action);
    T0::run<4>(count);
    (void)T1::operation(count);
    mop::program(mop::outer<1>(mop::inner<1>(OP))).run({.inner = count});
}

//--- invalid-settings.cpp
#include "configs.h"

void probe()
{
    T0::run<9, 0u, static_cast<mop::MaskHigh>(2)>();
    T1::run<mop::Overrides {}, static_cast<mop::Bank>(2)>();
    T1::run_queued<mop::Overrides {}, static_cast<mop::BankAction>(2)>();
    (void)T0::operation_queued<9>();
}

//--- invalid-handles.cpp
#include "configs.h"

void probe()
{
    const auto mask = mop::program(mop::foreach_mask_bit(mop::if_clear(OP)));
    mask.run<0>();
    (void)mask.operation<9>();
    const auto queued = mop::program_queued(mop::outer<1>(mop::inner<1>(OP)));
    queued.run<mop::Overrides {}, static_cast<mop::BankAction>(2)>();
    constexpr auto bad = queued.operation<mop::Overrides {.inner = 512u}>();
}

//--- mixed-selectors.cpp
#include "configs.h"

void probe()
{
    const auto mask = mop::program(mop::foreach_mask_bit(mop::if_clear(OP)));
    mask.run<1, 0u, mop::MaskHigh::Auto, mop::BankAction::Keep>();
    const auto queued = mop::program_queued(mop::outer<1>(mop::inner<1>(OP)));
    (void)queued.operation<mop::Bank::Bank1>();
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

auto bad = mop::outer<0>(mop::inner<1>(OP));

//--- template1-inner-count-zero.cpp
#include "configs.h"

auto bad = mop::outer<4>(mop::inner<0>(OP));

//--- template1-inner-count-zero-start-end.cpp
#include "configs.h"

auto bad = mop::outer<1>(OP, mop::inner<0>(OP), OP);

//--- template1-second-end-without-end.cpp
#include "configs.h"

constexpr auto bad = mop::outer<2>(mop::inner<3>(OP), hal::nop::operation::thread(), OP);

//--- template1-outer-count-too-wide.cpp
#include "configs.h"

auto bad = mop::outer<1024>(mop::inner<1>(OP));

//--- template1-inner-count-too-wide.cpp
#include "configs.h"

auto bad = mop::outer<1>(mop::inner<1024>(OP));

//--- raw-instructions.cpp
#include "configs.h"

void probe(std::uint32_t count)
{
    mop::if_clear(count);
    mop::if_clear(OP, count);
    mop::otherwise(count);
    mop::inner<1>(count);
    mop::outer<2>(count, mop::inner<1>(OP));
    mop::outer<3>(mop::inner<1>(OP), count);
    (void)mop::outer<1>(mop::inner<1>(OP)).last_outer(count);
    (void)mop::outer<1>(mop::inner<1>(OP)).last_inner(count);
}

//--- sequence-slots.cpp
#include "configs.h"

constexpr auto pair  = hal::sequence<OP, OP>;
constexpr auto three = hal::sequence<OP, OP, OP>;

void probe()
{
    mop::if_clear(three);
    mop::otherwise(three);
    mop::inner<1>(three);
    mop::outer<2>(mop::inner<1>(OP), three);
    mop::outer<2>(pair, mop::inner<1>(OP));
    (void)mop::outer<1>(mop::inner<1>(OP)).last_outer(pair);
}

//--- operation-counts.cpp
#include "configs.h"

void probe()
{
    mop::inner<OP>(OP);
    T1::run(OP);
}

//--- operation-t0-count-zero.cpp
#include "configs.h"

auto bad = T0::operation<0>();

//--- operation-t0-count-too-large.cpp
#include "configs.h"

auto bad = T0::operation<129, 0u, mop::MaskHigh::Preset>();

//--- operation-t0-long-count.cpp
#include "configs.h"

// With MaskHigh::Auto the encoding cannot carry the MOP_CFG a run of 9 needs on Quasar.
auto bad = T0::operation<9>();

//--- cfg-template1-direct-construct.cpp
#include "configs.h"

constexpr auto bad = decltype(mop::outer<1>(mop::inner<1>(OP))) {OP, mop::inner<1>(OP), OP, OP, OP, OP};

//--- cfg-template0-direct-construct.cpp
#include "configs.h"

constexpr auto bad = decltype(mop::foreach_mask_bit(mop::if_clear(OP))) {mop::if_clear(OP), mop::otherwise(OP)};

//--- operation-t0-bad-bank.cpp
#include "configs.h"

auto bad = T0::operation<1, 0u, mop::MaskHigh::Auto, static_cast<mop::Bank>(2)>();

//--- operation-t0-bad-action.cpp
#include "configs.h"

auto bad = T0::operation_queued<1, 0u, mop::MaskHigh::Auto, static_cast<mop::BankAction>(2)>();

//--- operation-t1-outer-override-too-wide.cpp
#include "configs.h"

constexpr auto bad = T1::operation<mop::Overrides {.outer = 1024u}>();

//--- operation-t1-inner-override-too-wide.cpp
#include "configs.h"

// Inline inner override is 9 bits ([0, 511]), narrower than the 10-bit LOOP1_LEN register.
constexpr auto bad = T1::operation<mop::Overrides {.inner = 512u}>();

//--- operation-t0-mask-above-count.cpp
#include "configs.h"

// A run of 1 reads only bit 0, so bit 8 would be silently ignored.
auto bad = T0::operation<1, 0x100u>();

//--- run-t0-mask-above-count.cpp
#include "configs.h"

void probe()
{
    T0::run<9, 0x200u>();
}

//--- const-run-t0-count-zero.cpp
#include "configs.h"

void probe()
{
    T0::run<0>();
}

//--- const-run-t0-count-129.cpp
#include "configs.h"

void probe()
{
    T0::run_queued<129>();
}

//--- const-run-t1-outer-1024.cpp
#include "configs.h"

void probe()
{
    T1::run<mop::Overrides {.outer = 1024u}>();
}

//--- const-run-t1-inner-512.cpp
#include "configs.h"

void probe()
{
    T1::run<mop::Overrides {.inner = 512u}>();
}

//--- const-program-bad-bank.cpp
#include "configs.h"

void probe()
{
    mop::program<static_cast<mop::Bank>(2)>(mop::outer<1>(mop::inner<1>(OP)));
}
