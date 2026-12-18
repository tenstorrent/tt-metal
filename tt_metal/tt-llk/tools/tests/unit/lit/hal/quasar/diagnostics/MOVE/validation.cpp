// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Standalone inclusion of types.h, transfer.h, span.h, and factories.h + bit-exact constexpr parity:
// RUN: %{quasar_tensix_diagnose} %{quasar_math_thread} %t/standalone-types.cpp
// RUN: %{quasar_tensix_diagnose} %{quasar_math_thread} %t/standalone-transfer.cpp
// RUN: %{quasar_tensix_diagnose} %{quasar_math_thread} %t/standalone-span.cpp
// RUN: %{quasar_tensix_diagnose} %{quasar_math_thread} %t/standalone-factories.cpp
//
// Four-row FPU variant (MATH_ROWS == 4) coverage:
// RUN: %{quasar_tensix_diagnose} %{quasar_math_thread} -iquote %{tt_llk_root}/tt_llk_quasar/arch/trinity -I %{tt_llk_root}/tt_llk_quasar %t/four-row-variant.cpp
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -iquote %{tt_llk_root}/tt_llk_quasar/arch/trinity -I %{tt_llk_root}/tt_llk_quasar %t/four-row-reject-8.cpp 2>&1 | FileCheck %s --check-prefix=BAD_ROWS
//
// Type safety & Layer 1 NTTP static_assert rejections (-fsyntax-only):
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/face-no-implicit-int.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/face-private-ctor.cpp 2>&1 | FileCheck %s --check-prefix=PRIVATE_CTOR
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/dest-row-private-ctor.cpp 2>&1 | FileCheck %s --check-prefix=DEST_ROW_PRIVATE_CTOR
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/relative-row-low.cpp 2>&1 | FileCheck %s --check-prefix=REL_OOB
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/relative-row-high.cpp 2>&1 | FileCheck %s --check-prefix=REL_OOB
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-omit-rows.cpp 2>&1 | FileCheck %s --check-prefix=BAD_ROWS
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-omit-addrmod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_ADDRMOD
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-forged-addrmod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_ADDRMOD
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-forged-bcast.cpp 2>&1 | FileCheck %s --check-prefix=BAD_OPTIONS
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-forged-access.cpp 2>&1 | FileCheck %s --check-prefix=BAD_OPTIONS
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-rows-2.cpp 2>&1 | FileCheck %s --check-prefix=BAD_ROWS
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-rows-16.cpp 2>&1 | FileCheck %s --check-prefix=BAD_ROWS
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/movb2d-row-bcast-1.cpp 2>&1 | FileCheck %s --check-prefix=BAD_ROWS
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/movb2d-scalar-bcast-1.cpp 2>&1 | FileCheck %s --check-prefix=BAD_ROWS
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-unaligned-from.cpp 2>&1 | FileCheck %s --check-prefix=BAD_FROM_ALIGN
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/movb2d-odd-dest-nonbcast.cpp 2>&1 | FileCheck %s --check-prefix=BAD_TO_ALIGN
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-src-oob.cpp 2>&1 | FileCheck %s --check-prefix=BAD_FROM_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/movb2a-src-oob-64.cpp 2>&1 | FileCheck %s --check-prefix=BAD_FROM_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-dest-oob.cpp 2>&1 | FileCheck %s --check-prefix=BAD_TO_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-dest32-low-oob.cpp 2>&1 | FileCheck %s --check-prefix=BAD_TO_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-dest32-norm-oob.cpp 2>&1 | FileCheck %s --check-prefix=BAD_FROM_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-count-invalid.cpp 2>&1 | FileCheck %s --check-prefix=BAD_TO_RANGE
//
// Layer 2 planned-move PlanError static_assert rejections (issuers and operation:: encoders):
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-invalid-desc.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_INVALID
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-forged-final-mod.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_INVALID
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-forged-final-mod-255.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_INVALID
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/factory-forged-final-mod-255.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_INVALID
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-forged-access.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_INVALID
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-src-overflow.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_SRC_OVF
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-dest-overflow.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_DST_OVF
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-dest-overflow-count.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_DST_OVF
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-dest32-overflow.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_DST_OVF
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-rel-dest16-overflow.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_DST_OVF
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-rel-dest32-overflow.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_DST_OVF
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-rel-dest32-faces33.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_DST_OVF
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-transpose-cross-box.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_TRNSP
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-transpose-multi-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_TRNSP
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/span-transpose-multi-nonface.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_TRNSP
//
// Static checks and rejection of dynamic calls must not depend on optimization or LLK assertions.
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/operation-oob.cpp 2>&1 | FileCheck %s --check-prefix=BAD_FROM_RANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/debug-operation-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=BAD_FROM_ALIGN
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/debug-transfer-bad-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_ADDRMOD
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/retired-api.cpp 2>&1 | FileCheck %s --check-prefix=RETIRED
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/dynamic-config.cpp 2>&1 | FileCheck %s --check-prefix=DYNAMIC
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/invalid-faces.cpp 2>&1 | FileCheck %s --check-prefix=BAD_FACE
//
// Semantic factories and sequence composition rejections:
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/factory-invalid-route.cpp 2>&1 | FileCheck %s --check-prefix=NO_MATCH
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/factory-same-endpoint.cpp 2>&1 | FileCheck %s --check-prefix=NO_MATCH
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/factory-raw-int-mod.cpp 2>&1 | FileCheck %s --check-prefix=NO_MATCH
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/factory-broadcast-wrong-src.cpp 2>&1 | FileCheck %s --check-prefix=NO_MATCH
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/factory-transpose-wrong-dst.cpp 2>&1 | FileCheck %s --check-prefix=NO_MATCH
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/factory-missing-intermediate.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_INVALID
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/transfer-empty.cpp 2>&1 | FileCheck %s --check-prefix=NO_MATCH
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/sequence-bad-step.cpp 2>&1 | FileCheck %s --check-prefix=BAD_STEP
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/sequence-invalid-span.cpp 2>&1 | FileCheck %s --check-prefix=PLAN_DST_OVF
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/sequence-invalid-transfer-count.cpp 2>&1 | FileCheck %s --check-prefix=BAD_FROM_RANGE

// NO_MATCH: error: no matching function for call to
// BAD_STEP: error: static assertion failed: Sequence requires a HAL Operation or Sequence; encode descriptors with their operation:: encoder
// BAD_CONVERSION: {{error: cannot convert|error: could not convert}}
// PRIVATE_CTOR: error: '{{.*}}FaceIndex{{.*}}' is private
// DEST_ROW_PRIVATE_CTOR: error: '{{.*}}DestRow{{.*}}' is private
// REL_OOB: error: static assertion failed: counter-relative Dest row offset must fit 10 signed bits (-512..511)
// BAD_ADDRMOD: error: static assertion failed: move address_modifier must be a valid hal::rwc::AddrModId in [0, 7]
// BAD_ADDRMOD-NOT: __builtin_trap
// BAD_OPTIONS: error: static assertion failed: move DestAccess or route options contain an invalid enum value
// BAD_ROWS: error: static assertion failed: move transfer rows must be 1, 4, or 8
// BAD_ROWS-NOT: move from.row must be aligned
// BAD_ROWS-NOT: move to.row must be aligned
// BAD_FROM_RANGE: error: static assertion failed: move from.row exceeds register capacity
// BAD_TO_RANGE: error: static assertion failed: move to.row exceeds register capacity
// BAD_FROM_ALIGN: error: static assertion failed: move from.row must be aligned to rows
// BAD_TO_ALIGN: error: static assertion failed: move to.row must be aligned to rows
// PLAN_INVALID: error: static assertion failed: Planned move must specify non-zero rows, valid address modifiers, and valid DestAccess/route options
// PLAN_INVALID-NOT: Planned move from.row + rows exceeds
// PLAN_SRC_OVF: error: static assertion failed: Planned move from.row + rows exceeds source register capacity
// PLAN_DST_OVF: error: static assertion failed: Planned move to.row + rows exceeds destination register capacity
// PLAN_TRNSP: error: static assertion failed: MOVD2B planned transpose must stay within one 16-row face
// RETIRED: error: no matching function for call to 'transfer(
// RETIRED: error: {{.*}}has no member named 'operation'
// RETIRED: error: no matching function for call to 'transfer(
// RETIRED: error: no matching function for call to 'transfer(
// RETIRED: error: no matching function for call to 'transfer(
// RETIRED: error: no matching function for call to 'relative_row(
// RETIRED: error: no matching function for call to 'faces(
// RETIRED: error: no matching function for call to 'face(
// RETIRED: error: no matching function for call to '{{.*}}row(
// RETIRED: error: no matching function for call to 'transfer<
// RETIRED: error: 'instruction_count' is not a member of 'mv'
// RETIRED: error: no matching function for call to 'copy_face(
// DYNAMIC: error: {{.*}}'width' is not a constant expression
// DYNAMIC: error: {{.*}}'mod' is not a constant expression
// DYNAMIC: error: {{.*}}'access' is not a constant expression
// DYNAMIC: error: {{.*}}'broadcast' is not a constant expression
// DYNAMIC: error: {{.*}}'width' is not a constant expression
// DYNAMIC: error: {{.*}}'row' is not a constant expression
// BAD_FACE-DAG: error: static assertion failed: face count must be in [1, 64]
// BAD_FACE-DAG: error: static assertion failed: face index must be in [0, 63]
// BAD_FACE-DAG: error: static assertion failed: row within a face must be in [0, 15]
// clang-format on

//--- standalone-types.cpp
#include <cstdint>

#include "hal/move/types.h"

namespace mv = hal::move;

static_assert(mv::MAX_TRANSFER_ROWS == 8u);
static_assert(mv::rows::One.value == 1u);
static_assert(mv::rows::Four.value == 4u);
static_assert(mv::rows::Eight.value == 8u);
static_assert(mv::rows::Face.value == 16u);
static_assert(mv::rows::faces<4>().value == 64u);
static_assert(mv::face<2>().first_row() == 32u);
static_assert(mv::face<2>().row<5>() == 37u);

constexpr mv::DestRow rel_neg = mv::relative_row<-8>();
static_assert(rel_neg.value == 1016u && rel_neg.is_relative);

constexpr mv::DestRow rel_pos = mv::relative_row<511>();
static_assert(rel_pos.value == 511u && rel_pos.is_relative);

constexpr mv::DestRow abs_row = mv::face<3>();
static_assert(abs_row.value == 48u && !abs_row.is_relative);

constexpr mv::Dest d_norm32 {32u, mv::DestAccess::Normal32};
static_assert(d_norm32.row.value == 32u && d_norm32.access == mv::DestAccess::Normal32);

//--- standalone-transfer.cpp
#include <cstdint>

#include "ckernel_ops.h"
#include "hal/move/transfer.h"

namespace mv  = hal::move;
namespace rwc = hal::rwc;

constexpr rwc::AddrModId M0 {0u};
constexpr rwc::AddrModId M3 {3u};
constexpr rwc::AddrModId M7 {7u};

// Bit-exact encoding parity across all 7 opcodes.
constexpr mv::Transfer<mv::SrcA, mv::Dest> a2d {.from = {16u}, .to = {64u, mv::DestAccess::Low32}, .rows = mv::rows::Eight, .address_modifier = M3};
constexpr mv::Transfer<mv::SrcB, mv::Dest> scalar {
    .from = {5u}, .to = {24u, mv::DestAccess::Low32}, .rows = mv::rows::Eight, .address_modifier = M7, .options = {.broadcast = mv::Broadcast::Scalar}};
constexpr mv::Transfer<mv::SrcB, mv::Dest> row {
    .from = {3u}, .to = {12u}, .rows = mv::rows::Four, .address_modifier = M0, .options = {.broadcast = mv::Broadcast::Row}};
constexpr mv::Transfer<mv::Dest, mv::SrcA> d2a {.from = {32u, mv::DestAccess::Low32}, .to = {8u}, .rows = mv::rows::Four, .address_modifier = M3};
constexpr mv::Transfer<mv::Dest, mv::SrcB> d2b {
    .from = {8u, mv::DestAccess::Normal32}, .to = {8u}, .rows = mv::rows::Eight, .address_modifier = M7, .options = {.transpose = true}};
constexpr mv::Transfer<mv::SrcB, mv::SrcA> b2a {.from = {32u}, .to = {16u}, .rows = mv::rows::Eight, .address_modifier = M0};
constexpr mv::Transfer<mv::SrcA, mv::Dest> dbg_a2d {.from = {8u}, .to = {16u}, .rows = mv::rows::Eight, .address_modifier = M3};
constexpr mv::Transfer<mv::SrcB, mv::Dest> dbg_b2d {
    .from = {7u}, .to = {16u}, .rows = mv::rows::Eight, .address_modifier = M0, .options = {.broadcast = mv::Broadcast::Row}};

static_assert(mv::operation::transfer<a2d>() == TT_OP_MOVA2D(1u, 16u, 3u, 2u, 64u));
static_assert(mv::operation::transfer<scalar>() == TT_OP_MOVB2D(1u, 5u, 7u, 2u, 1u, 24u | 1u));
static_assert(mv::operation::transfer<row>() == TT_OP_MOVB2D(0u, 3u, 0u, 1u, 0u, 12u | 1u));
static_assert(mv::operation::transfer<d2a>() == TT_OP_MOVD2A(1u, 8u, 3u, 1u, 32u));
static_assert(mv::operation::transfer<d2b>() == TT_OP_MOVD2B(0u, 8u, 7u, 2u, 1u, 8u));
static_assert(mv::operation::transfer<b2a>() == TT_OP_MOVB2A(16u, 0u, 2u, 32u));
static_assert(mv::debug::operation::transfer<dbg_a2d>() == TT_OP_MOVDBGA2D(0u, 8u, 3u, 2u, 16u));
static_assert(mv::debug::operation::transfer<dbg_b2d>() == TT_OP_MOVDBGB2D(0u, 7u, 0u, 2u, 0u, 16u | 1u));

//--- standalone-span.cpp
#include <cstdint>

#include "ckernel_ops.h"
#include "hal/move/span.h"
// The planner's public entry points are the factories.
#include "hal/move/factories.h"

namespace mv  = hal::move;
namespace rwc = hal::rwc;

constexpr rwc::AddrModId M0 {0u};
constexpr rwc::AddrModId M1 {1u};

// Verify greedy instruction counts through the `count` of the planned sequences.
static_assert(mv::operation::copy_rows<mv::SrcA {0u}, mv::Dest {0u}, mv::rows::Face, M1>().count == 2u);
static_assert(mv::operation::copy_rows<mv::SrcA {0u}, mv::Dest {0u}, mv::RowCount {12u}, M1>().count == 2u);
static_assert(mv::operation::copy_rows<mv::SrcA {0u}, mv::Dest {0u}, mv::RowCount {13u}, M1>().count == 3u);
static_assert(mv::operation::copy_rows<mv::SrcA {0u}, mv::Dest {0u}, mv::RowCount {17u}, M1>().count == 3u);
static_assert(mv::operation::copy_rows<mv::SrcA {4u}, mv::Dest {4u}, mv::rows::Face, M1>().count == 3u);
static_assert(mv::operation::copy_rows<mv::SrcA {1u}, mv::Dest {0u}, mv::RowCount {17u}, M1>().count == 17u);
static_assert(mv::operation::copy_rows<mv::SrcA {0u}, mv::Dest {mv::relative_row<-8>()}, mv::rows::Face, mv::Modifiers {M1, M0}>().count == 2u);
static_assert(mv::operation::copy_rows<mv::SrcA {0u}, mv::Dest {496u, mv::DestAccess::Low32}, mv::rows::Face, M1>().count == 2u);
static_assert(mv::operation::transpose_rows<mv::Dest {0u}, mv::SrcB {0u}, mv::rows::faces<2>(), M1>().count == 4u);
static_assert(mv::operation::transpose_rows<mv::Dest {4u}, mv::SrcB {4u}, mv::rows::Eight, M1>().count == 2u);
static_assert(mv::operation::broadcast_row<mv::SrcB {3u}, mv::Dest {0u}, mv::RowCount {6u}, M1>().count == 3u);
static_assert(mv::operation::broadcast_scalar<mv::SrcB {5u}, mv::Dest {3u}, mv::RowCount {6u}, M1>().count == 3u);
static_assert(mv::operation::broadcast_row<mv::SrcB {0u}, mv::Dest {0u}, mv::RowCount {136u}, M1>().count == 17u);
// Relative Dest spans up to full register capacity (1024 for Normal16, 512 for Normal32/Low32) remain valid.
static_assert(
    mv::operation::broadcast_row<mv::SrcB {0u}, mv::Dest {mv::relative_row<-8>(), mv::DestAccess::Normal16}, mv::rows::faces<64>(), M1>().count == 128u);
static_assert(
    mv::operation::broadcast_row<mv::SrcB {0u}, mv::Dest {mv::relative_row<-8>(), mv::DestAccess::Normal32}, mv::rows::faces<32>(), M1>().count == 64u);

// True when a planned sequence encodes exactly the given single transfers, in order.
template <hal::Operation... Ops, typename... Expected>
constexpr bool encodes(hal::Sequence<Ops...>, const Expected... expected)
{
    return sizeof...(Ops) == sizeof...(Expected) && ((Ops == expected) && ...);
}

// An unset final modifier reuses the intermediate one.
static_assert(encodes(
    mv::operation::copy_face<mv::SrcA {0u}, mv::Dest {0u}, M1>(),
    mv::operation::transfer<mv::Transfer<mv::SrcA, mv::Dest> {.from = {0u}, .to = {0u}, .rows = mv::rows::Eight, .address_modifier = M1}>(),
    mv::operation::transfer<mv::Transfer<mv::SrcA, mv::Dest> {.from = {8u}, .to = {8u}, .rows = mv::rows::Eight, .address_modifier = M1}>()));

//--- standalone-factories.cpp
#include <cstdint>

#include "hal/move/factories.h"
#include "hal/rwc/addr_mod.h"

namespace mv  = hal::move;
namespace rwc = hal::rwc;

// True when a planned sequence encodes exactly the given single transfers, in order.
template <hal::Operation... Ops, typename... Expected>
constexpr bool encodes(hal::Sequence<Ops...>, const Expected... expected)
{
    return sizeof...(Ops) == sizeof...(Expected) && ((Ops == expected) && ...);
}

constexpr auto hold    = rwc::addr_mod<1>;
constexpr auto advance = mv::Modifiers {.intermediate = rwc::addr_mod<1>, .final = rwc::addr_mod<0>};

// Each factory encodes the same instructions as the single transfers it plans.
static_assert(encodes(
    mv::operation::copy_rows<mv::SrcA {mv::face<1>()}, mv::Dest {32, mv::DestAccess::Low32}, mv::rows::Eight, hold>(),
    mv::operation::transfer<mv::Transfer<mv::SrcA, mv::Dest> {
        .from = {16u}, .to = {32u, mv::DestAccess::Low32}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<1>}>()));

static_assert(encodes(
    mv::operation::copy_face<mv::Dest {16, mv::DestAccess::Normal32}, mv::SrcA {0}, advance>(),
    mv::operation::transfer<mv::Transfer<mv::Dest, mv::SrcA> {
        .from = {16u, mv::DestAccess::Normal32}, .to = {0u}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<1>}>(),
    mv::operation::transfer<mv::Transfer<mv::Dest, mv::SrcA> {
        .from = {24u, mv::DestAccess::Normal32}, .to = {8u}, .rows = mv::rows::Eight, .address_modifier = rwc::addr_mod<0>}>()));

static_assert(encodes(
    mv::operation::broadcast_row<mv::SrcB {3}, mv::Dest {mv::relative_row<-8>()}, mv::rows::Face, advance>(),
    mv::operation::transfer<mv::Transfer<mv::SrcB, mv::Dest> {
        .from             = {3u},
        .to               = {mv::relative_row<-8>()},
        .rows             = mv::rows::Eight,
        .address_modifier = rwc::addr_mod<1>,
        .options          = {.broadcast = mv::Broadcast::Row},
    }>(),
    mv::operation::transfer<mv::Transfer<mv::SrcB, mv::Dest> {
        .from             = {3u},
        .to               = {mv::relative_row<0>()},
        .rows             = mv::rows::Eight,
        .address_modifier = rwc::addr_mod<0>,
        .options          = {.broadcast = mv::Broadcast::Row},
    }>()));

static_assert(mv::operation::copy_face<mv::SrcB {16}, mv::SrcA {0}, mv::Modifiers {rwc::addr_mod<1>, rwc::addr_mod<2>}>().count == 2u);
static_assert(mv::operation::broadcast_column0<mv::SrcB {0}, mv::Dest {0, mv::DestAccess::Low32}, mv::rows::Face, hold>().count == 2u);
static_assert(mv::operation::broadcast_scalar<mv::SrcB {5}, mv::Dest {32}, mv::rows::Face, hold>().count == 2u);
static_assert(mv::operation::transpose_face<mv::Dest {0, mv::DestAccess::Low32}, mv::SrcB {16}, advance>().count == 2u);

// Count a heterogeneous sequence of single transfers and planned moves, even beyond replay capacity.
constexpr auto one_op =
    mv::operation::transfer<mv::Transfer<mv::SrcA, mv::Dest> {.from = {0u}, .to = {0u}, .rows = mv::rows::Eight, .address_modifier = hold}>();
constexpr auto read_4   = mv::operation::transpose_rows<mv::Dest {0}, mv::SrcB {0}, mv::rows::faces<4>(), hold>();
constexpr auto write_f0 = mv::operation::copy_face<mv::SrcB {0}, mv::Dest {0}, hold>();
constexpr auto write_f1 = mv::operation::copy_face<mv::SrcB {16}, mv::Dest {32}, hold>();
constexpr auto write_f2 = mv::operation::copy_face<mv::SrcB {32}, mv::Dest {16}, hold>();
constexpr auto write_f3 = mv::operation::copy_face<mv::SrcB {48}, mv::Dest {48}, hold>();
static_assert(hal::sequence<read_4, write_f0, write_f1, write_f2, write_f3>.count == 16u);
static_assert(hal::sequence<read_4, write_f0, write_f1, write_f2, write_f3, read_4, write_f0, write_f1, write_f2, write_f3, one_op>.count == 33u);

//--- face-no-implicit-int.cpp
#include <cstdint>

#include "hal/move/types.h"

std::uint32_t probe()
{
    return hal::move::face<2>();
}

//--- face-private-ctor.cpp
#include "hal/move/types.h"

void probe()
{
    (void)hal::move::FaceIndex {0x10000000u};
}

//--- relative-row-low.cpp
#include "hal/move/types.h"

void probe()
{
    (void)hal::move::relative_row<-513>();
}

//--- relative-row-high.cpp
#include "hal/move/types.h"

void probe()
{
    (void)hal::move::relative_row<512>();
}

//--- transfer-omit-rows.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {.from = {0u}, .to = {0u}, .address_modifier = hal::rwc::AddrModId {0u}}>();
}

//--- transfer-omit-addrmod.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {.from = {0u}, .to = {0u}, .rows = hal::move::rows::Eight}>();
}

//--- transfer-forged-addrmod.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {
        .from = {0u}, .to = {0u}, .rows = hal::move::rows::Eight, .address_modifier = hal::rwc::AddrModId {8u}}>();
}

//--- transfer-forged-bcast.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcB, hal::move::Dest> {
        .from             = {0u},
        .to               = {0u},
        .rows             = hal::move::rows::Eight,
        .address_modifier = hal::rwc::AddrModId {0u},
        .options          = {.broadcast = static_cast<hal::move::Broadcast>(4u)},
    }>();
}

//--- transfer-forged-access.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {
        .from             = {0u},
        .to               = {0u, static_cast<hal::move::DestAccess>(3u)},
        .rows             = hal::move::rows::Eight,
        .address_modifier = hal::rwc::AddrModId {0u},
    }>();
}

//--- transfer-rows-2.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {
        .from = {0u}, .to = {0u}, .rows = hal::move::RowCount {2u}, .address_modifier = hal::rwc::AddrModId {0u}}>();
}

//--- transfer-rows-16.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {
        .from = {0u}, .to = {0u}, .rows = hal::move::rows::Face, .address_modifier = hal::rwc::AddrModId {0u}}>();
}

//--- movb2d-row-bcast-1.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcB, hal::move::Dest> {
        .from             = {0u},
        .to               = {0u},
        .rows             = hal::move::rows::One,
        .address_modifier = hal::rwc::AddrModId {0u},
        .options          = {.broadcast = hal::move::Broadcast::Row},
    }>();
}

//--- movb2d-scalar-bcast-1.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcB, hal::move::Dest> {
        .from             = {0u},
        .to               = {0u},
        .rows             = hal::move::rows::One,
        .address_modifier = hal::rwc::AddrModId {0u},
        .options          = {.broadcast = hal::move::Broadcast::Scalar},
    }>();
}

//--- transfer-unaligned-from.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {
        .from = {4u}, .to = {0u}, .rows = hal::move::rows::Eight, .address_modifier = hal::rwc::AddrModId {0u}}>();
}

//--- movb2d-odd-dest-nonbcast.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcB, hal::move::Dest> {
        .from = {0u}, .to = {1u}, .rows = hal::move::rows::Four, .address_modifier = hal::rwc::AddrModId {0u}}>();
}

//--- transfer-src-oob.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {
        .from = {64u}, .to = {0u}, .rows = hal::move::rows::One, .address_modifier = hal::rwc::AddrModId {0u}}>();
}

//--- movb2a-src-oob-64.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcB, hal::move::SrcA> {
        .from = {64u}, .to = {0u}, .rows = hal::move::rows::One, .address_modifier = hal::rwc::AddrModId {0u}}>();
}

//--- transfer-dest-oob.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {
        .from = {0u}, .to = {1024u}, .rows = hal::move::rows::One, .address_modifier = hal::rwc::AddrModId {0u}}>();
}

//--- transfer-dest32-low-oob.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {
        .from             = {0u},
        .to               = {512u, hal::move::DestAccess::Low32},
        .rows             = hal::move::rows::One,
        .address_modifier = hal::rwc::AddrModId {0u},
    }>();
}

//--- transfer-dest32-norm-oob.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::Dest, hal::move::SrcA> {
        .from             = {512u, hal::move::DestAccess::Normal32},
        .to               = {0u},
        .rows             = hal::move::rows::One,
        .address_modifier = hal::rwc::AddrModId {0u},
    }>();
}

//--- transfer-count-invalid.cpp
#include "hal/move/transfer.h"

void probe()
{
    (void)hal::move::operation::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {
        .from = {0u}, .to = {1024u}, .rows = hal::move::rows::One, .address_modifier = hal::rwc::AddrModId {0u}}>();
}

//--- span-invalid-desc.cpp
#include "hal/move/factories.h"

void probe()
{
    hal::move::copy_rows<hal::move::SrcA {0u}, hal::move::Dest {0u}, hal::move::RowCount {0u}, hal::rwc::AddrModId {0u}>();
}

//--- span-forged-final-mod.cpp
#include "hal/move/factories.h"

void probe()
{
    hal::move::copy_rows<
        hal::move::SrcA {0u},
        hal::move::Dest {0u},
        hal::move::rows::Face,
        hal::move::Modifiers {hal::rwc::AddrModId {0u}, hal::rwc::AddrModId {8u}}>();
}

//--- span-forged-access.cpp
#include "hal/move/factories.h"

void probe()
{
    hal::move::copy_rows<hal::move::SrcA {0u}, hal::move::Dest {0u, static_cast<hal::move::DestAccess>(3u)}, hal::move::rows::Face, hal::rwc::AddrModId {0u}>();
}

//--- span-src-overflow.cpp
#include "hal/move/factories.h"

void probe()
{
    hal::move::copy_rows<hal::move::SrcA {60u}, hal::move::Dest {0u}, hal::move::rows::Eight, hal::rwc::AddrModId {0u}>();
}

//--- span-dest-overflow.cpp
#include "hal/move/factories.h"

void probe()
{
    hal::move::copy_rows<hal::move::SrcA {0u}, hal::move::Dest {1016u}, hal::move::rows::Face, hal::rwc::AddrModId {0u}>();
}

//--- span-dest-overflow-count.cpp
#include "hal/move/factories.h"

void probe()
{
    (void)hal::move::operation::copy_rows<hal::move::SrcA {0u}, hal::move::Dest {1016u}, hal::move::rows::Face, hal::rwc::AddrModId {0u}>().count;
}

//--- span-dest32-overflow.cpp
#include "hal/move/factories.h"

void probe()
{
    hal::move::copy_rows<hal::move::SrcA {0u}, hal::move::Dest {504u, hal::move::DestAccess::Low32}, hal::move::rows::Face, hal::rwc::AddrModId {0u}>();
}

//--- span-transpose-cross-box.cpp
#include "hal/move/factories.h"

void probe()
{
    hal::move::transpose_rows<hal::move::Dest {0u}, hal::move::SrcB {12u}, hal::move::rows::Eight, hal::rwc::AddrModId {0u}>();
}

//--- span-transpose-multi-unaligned.cpp
#include "hal/move/factories.h"

void probe()
{
    hal::move::transpose_rows<hal::move::Dest {0u}, hal::move::SrcB {8u}, hal::move::rows::faces<2>(), hal::rwc::AddrModId {0u}>();
}

//--- span-transpose-multi-nonface.cpp
#include "hal/move/factories.h"

void probe()
{
    hal::move::transpose_rows<hal::move::Dest {0u}, hal::move::SrcB {0u}, hal::move::RowCount {24u}, hal::rwc::AddrModId {0u}>();
}

//--- operation-oob.cpp
#include "hal/move/transfer.h"

void probe()
{
    (void)hal::move::operation::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {
        .from = {64u}, .to = {0u}, .rows = hal::move::rows::One, .address_modifier = hal::rwc::AddrModId {0u}}>();
}

//--- debug-operation-unaligned.cpp
#include "hal/move/transfer.h"

void probe()
{
    (void)hal::move::debug::operation::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {
        .from = {4u}, .to = {0u}, .rows = hal::move::rows::Eight, .address_modifier = hal::rwc::AddrModId {0u}}>();
}

//--- debug-transfer-bad-mod.cpp
#include "hal/move/transfer.h"

void probe()
{
    hal::move::debug::transfer<hal::move::Transfer<hal::move::SrcB, hal::move::Dest> {
        .from = {0u}, .to = {0u}, .rows = hal::move::rows::One, .address_modifier = hal::rwc::AddrModId {8u}}>();
}

//--- retired-api.cpp
#include "hal/move/factories.h"

namespace mv = hal::move;

void probe(mv::Transfer<mv::SrcB, mv::Dest> desc, std::int32_t offset)
{
    mv::transfer(desc);
    (void)desc.operation();
    (void)mv::operation::transfer(desc);
    mv::debug::transfer(desc);
    (void)mv::debug::operation::transfer(desc);
    (void)mv::relative_row(offset);
    (void)mv::rows::faces(offset);
    (void)mv::face(offset);
    (void)mv::face<0>().row(offset);

    constexpr mv::Transfer<mv::SrcA, mv::Dest> step {.rows = mv::rows::One, .address_modifier = hal::rwc::AddrModId {0u}};
    mv::transfer<step, step>();
    (void)mv::instruction_count<step>();
    (void)mv::copy_face(mv::SrcA {0}, mv::Dest {0}, hal::rwc::AddrModId {0u});
}

//--- dynamic-config.cpp
#include "hal/move/factories.h"

namespace mv = hal::move;

void probe(mv::RowCount width, hal::rwc::AddrModId mod, mv::DestAccess access, mv::Broadcast broadcast, std::uint32_t row)
{
    constexpr hal::rwc::AddrModId hold {0u};
    mv::transfer<mv::Transfer<mv::SrcA, mv::Dest> {.rows = width, .address_modifier = hold}>();
    (void)mv::operation::transfer<mv::Transfer<mv::SrcA, mv::Dest> {.rows = mv::rows::Four, .address_modifier = mod}>();
    mv::debug::transfer<mv::Transfer<mv::SrcA, mv::Dest> {.to = {0u, access}, .rows = mv::rows::Four, .address_modifier = hold}>();
    (void)mv::debug::operation::transfer<mv::Transfer<mv::SrcB, mv::Dest> {
        .rows = mv::rows::Four, .address_modifier = hold, .options = {.broadcast = broadcast}}>();
    mv::transpose_rows<mv::Dest {}, mv::SrcB {}, width, hold>();
    (void)mv::operation::transfer<mv::Transfer<mv::SrcA, mv::Dest> {.from = {row}, .rows = mv::rows::One, .address_modifier = hold}>();
}

//--- invalid-faces.cpp
#include "hal/move/types.h"

void probe()
{
    (void)hal::move::rows::faces<65>();
    (void)hal::move::face<64>();
    (void)hal::move::face<0>().row<16>();
}

//--- factory-invalid-route.cpp
#include "hal/move/factories.h"
#include "hal/rwc/addr_mod.h"

void probe()
{
    (void)hal::move::operation::copy_rows<hal::move::SrcA {0}, hal::move::SrcB {0}, hal::move::rows::Face, hal::rwc::addr_mod<0>>();
}

//--- factory-same-endpoint.cpp
#include "hal/move/factories.h"
#include "hal/rwc/addr_mod.h"

void probe()
{
    (void)hal::move::operation::copy_face<hal::move::Dest {0}, hal::move::Dest {16}, hal::rwc::addr_mod<0>>();
}

//--- factory-raw-int-mod.cpp
#include "hal/move/factories.h"

void probe()
{
    (void)hal::move::operation::copy_face<hal::move::SrcA {0}, hal::move::Dest {0}, 1u>();
}

//--- factory-broadcast-wrong-src.cpp
#include "hal/move/factories.h"
#include "hal/rwc/addr_mod.h"

void probe()
{
    (void)hal::move::operation::broadcast_row<hal::move::SrcA {0}, hal::move::Dest {0}, hal::move::rows::Face, hal::rwc::addr_mod<0>>();
}

//--- factory-transpose-wrong-dst.cpp
#include "hal/move/factories.h"
#include "hal/rwc/addr_mod.h"

void probe()
{
    (void)hal::move::operation::transpose_face<hal::move::Dest {0}, hal::move::SrcA {0}, hal::rwc::addr_mod<0>>();
}

//--- factory-missing-intermediate.cpp
#include "hal/move/factories.h"
#include "hal/rwc/addr_mod.h"

void probe()
{
    constexpr auto bad = hal::move::operation::copy_face<hal::move::SrcA {0}, hal::move::Dest {0}, hal::move::Modifiers {.final = hal::rwc::addr_mod<0>}>();
    hal::run(bad);
}

//--- transfer-empty.cpp
#include "hal/move/factories.h"

void probe()
{
    hal::move::transfer<>();
}

//--- sequence-bad-step.cpp
#include "hal/move/factories.h"
#include "hal/rwc/addr_mod.h"

void probe()
{
    constexpr auto good = hal::move::operation::copy_face<hal::move::SrcA {0}, hal::move::Dest {0}, hal::rwc::addr_mod<0>>();
    hal::run(hal::sequence<good, 42>);
}

//--- sequence-invalid-span.cpp
#include "hal/move/factories.h"
#include "hal/rwc/addr_mod.h"

void probe()
{
    constexpr auto good = hal::move::operation::copy_face<hal::move::SrcA {0}, hal::move::Dest {0}, hal::rwc::addr_mod<1>>();
    constexpr auto bad  = hal::move::operation::copy_face<hal::move::SrcA {0}, hal::move::Dest {504, hal::move::DestAccess::Low32}, hal::rwc::addr_mod<1>>();
    hal::run(hal::sequence<good, bad>);
}

//--- sequence-invalid-transfer-count.cpp
#include "hal/move/factories.h"
#include "hal/rwc/addr_mod.h"

void probe()
{
    constexpr auto good = hal::move::operation::copy_face<hal::move::SrcA {0}, hal::move::Dest {0}, hal::rwc::addr_mod<1>>();
    constexpr hal::move::Transfer<hal::move::SrcA, hal::move::Dest> bad {
        .from = {64u}, .to = {0u}, .rows = hal::move::rows::One, .address_modifier = hal::rwc::addr_mod<0>};
    (void)hal::sequence<good, hal::move::operation::transfer<bad>()>.count;
}

//--- span-rel-dest16-overflow.cpp
#include "hal/move/factories.h"

void probe()
{
    hal::move::broadcast_row<
        hal::move::SrcB {0u},
        hal::move::Dest {hal::move::relative_row<-8>(), hal::move::DestAccess::Normal16},
        hal::move::RowCount {1032u},
        hal::rwc::AddrModId {0u}>();
}

//--- span-rel-dest32-overflow.cpp
#include "hal/move/factories.h"

void probe()
{
    hal::move::broadcast_row<
        hal::move::SrcB {0u},
        hal::move::Dest {hal::move::relative_row<-8>(), hal::move::DestAccess::Low32},
        hal::move::RowCount {520u},
        hal::rwc::AddrModId {0u}>();
}

//--- span-rel-dest32-faces33.cpp
#include "hal/move/factories.h"
#include "hal/rwc/addr_mod.h"

void probe()
{
    constexpr auto bad = hal::move::operation::broadcast_row<
        hal::move::SrcB {0},
        hal::move::Dest {hal::move::relative_row<0>(), hal::move::DestAccess::Normal32},
        hal::move::rows::faces<33>(),
        hal::rwc::addr_mod<0>>();
    hal::run(bad);
}

//--- dest-row-private-ctor.cpp
#include "hal/move/types.h"

void probe()
{
    (void)hal::move::DestRow {992u, true};
}

//--- span-forged-final-mod-255.cpp
#include "hal/move/factories.h"

void probe()
{
    hal::move::copy_rows<
        hal::move::SrcA {0u},
        hal::move::Dest {0u},
        hal::move::rows::Face,
        hal::move::Modifiers {hal::rwc::AddrModId {2u}, hal::rwc::AddrModId {255u}}>();
}

//--- factory-forged-final-mod-255.cpp
#include "hal/move/factories.h"
#include "hal/rwc/addr_mod.h"

void probe()
{
    constexpr auto bad =
        hal::move::operation::copy_face<hal::move::SrcA {0}, hal::move::Dest {0}, hal::move::Modifiers {hal::rwc::addr_mod<2>, hal::rwc::AddrModId {255u}}>();
    hal::run(bad);
}

//--- four-row-variant.cpp
#include "hal/move.h"
#include "hal/rwc/addr_mod.h"

namespace mv  = hal::move;
namespace rwc = hal::rwc;

static_assert(mv::MAX_TRANSFER_ROWS == 4u);

constexpr auto hold = rwc::addr_mod<1>;

// Single 16-row face transpose uses four 4-row MOVD2B ops on 4-row FPU variants.
constexpr auto face_trnsp = mv::operation::transpose_face<mv::Dest {0}, mv::SrcB {0}, hold>();
static_assert(face_trnsp.count == 4u);

// Full 4-face transpose-dest (read + 4 face writes) uses 32 four-row ops (exact Math replay capacity).
constexpr auto read_4   = mv::operation::transpose_rows<mv::Dest {0}, mv::SrcB {0}, mv::rows::faces<4>(), hold>();
constexpr auto write_f0 = mv::operation::copy_face<mv::SrcB {0}, mv::Dest {0}, hold>();
constexpr auto write_f1 = mv::operation::copy_face<mv::SrcB {16}, mv::Dest {32}, hold>();
constexpr auto write_f2 = mv::operation::copy_face<mv::SrcB {32}, mv::Dest {16}, hold>();
constexpr auto write_f3 = mv::operation::copy_face<mv::SrcB {48}, mv::Dest {48}, hold>();
static_assert(hal::sequence<read_4, write_f0, write_f1, write_f2, write_f3>.count == 32u);

// Full 16-bit Dest broadcast (1024 rows) uses 256 four-row ops; 6-row broadcast lowers to 4 + 1 + 1.
constexpr auto full_dest_bcast = mv::operation::broadcast_row<mv::SrcB {0}, mv::Dest {0}, mv::rows::faces<64>(), hold>();
static_assert(full_dest_bcast.count == 256u);

constexpr auto six_row_bcast = mv::operation::broadcast_row<mv::SrcB {3}, mv::Dest {0}, mv::RowCount {6u}, hold>();
static_assert(six_row_bcast.count == 3u);

//--- four-row-reject-8.cpp
#include "hal/move/transfer.h"
#include "hal/rwc/addr_mod.h"

void probe()
{
    hal::move::transfer<hal::move::Transfer<hal::move::SrcA, hal::move::Dest> {
        .from = {0u}, .to = {0u}, .rows = hal::move::rows::Eight, .address_modifier = hal::rwc::addr_mod<0>}>();
}
