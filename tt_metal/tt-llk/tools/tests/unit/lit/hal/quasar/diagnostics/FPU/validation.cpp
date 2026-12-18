// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT
// RUN: %split-file %s %t
//
// Standalone inclusion of every sub-header and umbrella + bit-exact constexpr parity (Quasar & Trinity):
// RUN: %{diagnose} %t/standalone-types.cpp
// RUN: %{diagnose} %t/standalone-eltwise.cpp
// RUN: %{diagnose} %t/standalone-matmul.cpp
// RUN: %{diagnose} %t/standalone-pool.cpp
// RUN: %{diagnose} %t/standalone-shift.cpp
// RUN: %{diagnose} %t/standalone.cpp
// RUN: %{diagnose} -iquote %{tt_llk_root}/tt_llk_quasar/arch/trinity -I %{tt_llk_root}/tt_llk_quasar %t/four-row-variant.cpp
//
// Eltwise negative diagnostics:
// RUN: not %{diagnose} %t/eltwise-unset-op.cpp 2>&1 | FileCheck %s --check-prefix=ELW_OP
// RUN: not %{diagnose} %t/eltwise-forged-op.cpp 2>&1 | FileCheck %s --check-prefix=ELW_OP
// RUN: not %{diagnose} %t/eltwise-forged-bcast.cpp 2>&1 | FileCheck %s --check-prefix=ELW_BCAST
// RUN: not %{diagnose} %t/eltwise-forged-write.cpp 2>&1 | FileCheck %s --check-prefix=ELW_WRITE
// RUN: not %{diagnose} %t/eltwise-unset-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/eltwise-forged-mod-8.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/eltwise-forged-mod-255.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/eltwise-dst-oob.cpp 2>&1 | FileCheck %s --check-prefix=COUNTER_DST_OOB
// RUN: not %{diagnose} %t/eltwise-forged-clr.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CLR
//
// EltwiseDi negative diagnostics:
// RUN: not %{diagnose} %t/eltwisedi-unset-op.cpp 2>&1 | FileCheck %s --check-prefix=ELW_OP
// RUN: not %{diagnose} %t/eltwisedi-forged-op.cpp 2>&1 | FileCheck %s --check-prefix=ELW_OP
// RUN: not %{diagnose} %t/eltwisedi-forged-bcast.cpp 2>&1 | FileCheck %s --check-prefix=ELW_BCAST
// RUN: not %{diagnose} %t/eltwisedi-forged-write.cpp 2>&1 | FileCheck %s --check-prefix=ELW_WRITE
// RUN: not %{diagnose} %t/eltwisedi-unset-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/eltwisedi-forged-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/eltwisedi-srca-oob.cpp 2>&1 | FileCheck %s --check-prefix=DI_SRCA_OOB
// RUN: not %{diagnose} %t/eltwisedi-srca-oob-61.cpp 2>&1 | FileCheck %s --check-prefix=DI_SRCA_OOB
// RUN: not %{diagnose} %t/eltwisedi-srca-unaligned-1.cpp 2>&1 | FileCheck %s --check-prefix=DI_SRCA_ALIGN
// RUN: not %{diagnose} %t/eltwisedi-srca-unaligned-2.cpp 2>&1 | FileCheck %s --check-prefix=DI_SRCA_ALIGN
// RUN: not %{diagnose} %t/eltwisedi-srca-unaligned-3.cpp 2>&1 | FileCheck %s --check-prefix=DI_SRCA_ALIGN
// RUN: not %{diagnose} %t/eltwisedi-srcb-oob.cpp 2>&1 | FileCheck %s --check-prefix=DI_SRCB_OOB
// RUN: not %{diagnose} %t/eltwisedi-srcb-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=DI_SRCB_ALIGN
// RUN: not %{diagnose} %t/eltwisedi-dst-oob.cpp 2>&1 | FileCheck %s --check-prefix=DI_DST_OOB
// RUN: not %{diagnose} %t/eltwisedi-dst-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=DI_DST_ALIGN
// RUN: not %{diagnose} %t/eltwisedi-forged-clr.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CLR
//
// Matmul negative diagnostics:
// RUN: not %{diagnose} %t/matmul-forged-mode.cpp 2>&1 | FileCheck %s --check-prefix=MM_MODE
// RUN: not %{diagnose} %t/matmul-unset-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/matmul-forged-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/matmul-dst-oob.cpp 2>&1 | FileCheck %s --check-prefix=COUNTER_DST_OOB
// RUN: not %{diagnose} %t/matmul-forged-clr.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CLR
//
// MatmulDi negative diagnostics:
// RUN: not %{diagnose} %t/matmuldi-forged-mode.cpp 2>&1 | FileCheck %s --check-prefix=MM_MODE
// RUN: not %{diagnose} %t/matmuldi-unset-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/matmuldi-forged-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/matmuldi-srca-oob.cpp 2>&1 | FileCheck %s --check-prefix=DI_SRCA_OOB
// RUN: not %{diagnose} %t/matmuldi-srca-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=DI_SRCA_ALIGN
// RUN: not %{diagnose} %t/matmuldi-srcb-oob.cpp 2>&1 | FileCheck %s --check-prefix=DI_SRCB_OOB
// RUN: not %{diagnose} %t/matmuldi-srcb-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=DI_SRCB_ALIGN
// RUN: not %{diagnose} %t/matmuldi-dst-oob.cpp 2>&1 | FileCheck %s --check-prefix=DI_DST_OOB
// RUN: not %{diagnose} %t/matmuldi-dst-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=DI_DST_ALIGN
// RUN: not %{diagnose} %t/matmuldi-forged-clr.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CLR
//
// Pool negative diagnostics:
// RUN: not %{diagnose} %t/pool-unset-fn.cpp 2>&1 | FileCheck %s --check-prefix=POOL_FN
// RUN: not %{diagnose} %t/pool-forged-fn.cpp 2>&1 | FileCheck %s --check-prefix=POOL_FN
// RUN: not %{diagnose} %t/pool-forged-mode.cpp 2>&1 | FileCheck %s --check-prefix=POOL_MODE
// RUN: not %{diagnose} %t/pool-unset-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/pool-forged-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/pool-dst-oob.cpp 2>&1 | FileCheck %s --check-prefix=COUNTER_DST_OOB
// RUN: not %{diagnose} %t/pool-forged-clr.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CLR
//
// ShiftSrcB negative diagnostics:
// RUN: not %{diagnose} %t/shift-forged-mode.cpp 2>&1 | FileCheck %s --check-prefix=SHIFT_MODE
// RUN: not %{diagnose} %t/shift-unset-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/shift-forged-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/shift-row-oob.cpp 2>&1 | FileCheck %s --check-prefix=SHIFT_ROW
//
// Multi-invalid-field tests (independent errors reported; dependent checks suppressed across full output):
// RUN: not %{diagnose} %t/multi-invalid-eltwise.cpp > %t/multi-invalid-eltwise.err 2>&1
// RUN: FileCheck %s --check-prefix=MULTI_ELW < %t/multi-invalid-eltwise.err
// RUN: FileCheck %s --check-prefix=NO_TRAP < %t/multi-invalid-eltwise.err
// RUN: not %{diagnose} %t/multi-invalid-eltwisedi.cpp > %t/multi-invalid-eltwisedi.err 2>&1
// RUN: FileCheck %s --check-prefix=MULTI_ELWDI < %t/multi-invalid-eltwisedi.err
// RUN: FileCheck %s --check-prefix=MULTI_ELWDI_NOT < %t/multi-invalid-eltwisedi.err
// RUN: not %{diagnose} %t/multi-invalid-matmuldi.cpp > %t/multi-invalid-matmuldi.err 2>&1
// RUN: FileCheck %s --check-prefix=MULTI_MMDI < %t/multi-invalid-matmuldi.err
// RUN: FileCheck %s --check-prefix=NO_TRAP < %t/multi-invalid-matmuldi.err
//
// Sequence validation, direct-issuer rejection, and dynamic/runtime API rejection:
// RUN: not %{diagnose} %t/sequence-invalid-desc.cpp 2>&1 | FileCheck %s --check-prefix=DI_DST_ALIGN
// RUN: not %{diagnose} %t/direct-issuer-invalid.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/dynamic-nttp.cpp 2>&1 | FileCheck %s --check-prefix=DYNAMIC
// RUN: not %{diagnose} %t/runtime-calls.cpp 2>&1 | FileCheck %s --check-prefix=RUNTIME_CALL

// ELW_OP: error: static assertion failed: FPU eltwise operation must be Add, Subtract, or Multiply
// ELW_OP-NOT: __builtin_trap
// ELW_BCAST: error: static assertion failed: FPU eltwise broadcast must be None, Column0, Row, or Scalar
// ELW_WRITE: error: static assertion failed: FPU eltwise dest_write must be Overwrite or Accumulate
// MM_MODE: error: static assertion failed: FPU matmul mode must be FullBandwidth, OneFourthBandwidth, or Sparse
// POOL_FN: error: static assertion failed: FPU pool function must be Sum or Maximum
// POOL_MODE: error: static assertion failed: FPU pool mode must be SingleRow or Face16x16
// SHIFT_MODE: error: static assertion failed: FPU SHIFTXB mode must be Rotate or ZeroFill
// BAD_MOD: error: static assertion failed: FPU address_modifier must be a valid hal::rwc::AddrModId in [0, 7]
// BAD_MOD-NOT: __builtin_trap
// COUNTER_DST_OOB: error: static assertion failed: FPU dest_row_offset must be in [0, 1023]
// DI_SRCA_OOB: error: static assertion failed: FPU direct-indexed src_a_row_offset must be in [0, 60]
// DI_SRCA_OOB-NOT: multiple of 4 rows
// DI_SRCA_ALIGN: error: static assertion failed: FPU direct-indexed src_a_row_offset must be a multiple of 4 rows
// DI_SRCB_OOB: error: static assertion failed: FPU direct-indexed src_b_row_offset must be in [0, 60]
// DI_SRCB_ALIGN: error: static assertion failed: FPU direct-indexed src_b_row_offset must be a multiple of 4 rows
// DI_DST_OOB: error: static assertion failed: FPU direct-indexed dest_row_offset must be in [0, 1020]
// DI_DST_ALIGN: error: static assertion failed: FPU direct-indexed dest_row_offset must be a multiple of 4 rows
// SHIFT_ROW: error: static assertion failed: FPU SHIFTXB src_b_row_offset must be in [0, 63]
// BAD_CLR: error: static assertion failed: FPU clear_dvalid must be None, SrcA, SrcB, or Both
//
// MULTI_ELW-DAG: error: static assertion failed: FPU eltwise operation must be Add, Subtract, or Multiply
// MULTI_ELW-DAG: error: static assertion failed: FPU eltwise broadcast must be None, Column0, Row, or Scalar
// MULTI_ELW-DAG: error: static assertion failed: FPU eltwise dest_write must be Overwrite or Accumulate
// MULTI_ELW-DAG: error: static assertion failed: FPU address_modifier must be a valid hal::rwc::AddrModId in [0, 7]
// MULTI_ELW-DAG: error: static assertion failed: FPU dest_row_offset must be in [0, 1023]
// MULTI_ELW-DAG: error: static assertion failed: FPU clear_dvalid must be None, SrcA, SrcB, or Both
//
// MULTI_ELWDI-DAG: error: static assertion failed: FPU address_modifier must be a valid hal::rwc::AddrModId in [0, 7]
// MULTI_ELWDI-DAG: error: static assertion failed: FPU direct-indexed src_a_row_offset must be in [0, 60]
// MULTI_ELWDI-DAG: error: static assertion failed: FPU direct-indexed src_b_row_offset must be in [0, 60]
// MULTI_ELWDI-DAG: error: static assertion failed: FPU direct-indexed dest_row_offset must be in [0, 1020]
// MULTI_ELWDI-DAG: error: static assertion failed: FPU clear_dvalid must be None, SrcA, SrcB, or Both
// MULTI_ELWDI_NOT-NOT: multiple of 4 rows
// MULTI_ELWDI_NOT-NOT: __builtin_trap
//
// MULTI_MMDI-DAG: error: static assertion failed: FPU direct-indexed src_a_row_offset must be a multiple of 4 rows
// MULTI_MMDI-DAG: error: static assertion failed: FPU direct-indexed src_b_row_offset must be in [0, 60]
// MULTI_MMDI-DAG: error: static assertion failed: FPU direct-indexed dest_row_offset must be a multiple of 4 rows
// MULTI_MMDI-DAG: error: static assertion failed: FPU clear_dvalid must be None, SrcA, SrcB, or Both
//
// NO_TRAP-NOT: __builtin_trap
//
// DYNAMIC: error: {{.*}}'op' is not a constant expression
// DYNAMIC: error: {{.*}}'src_a' is not a constant expression
// DYNAMIC: error: {{.*}}'mode' is not a constant expression
// DYNAMIC: error: {{.*}}'dest' is not a constant expression
// DYNAMIC: error: {{.*}}'fn' is not a constant expression
// DYNAMIC: error: {{.*}}'row' is not a constant expression
//
// RUNTIME_CALL: error: no matching function for call to 'eltwise(
// RUNTIME_CALL: error: no matching function for call to 'eltwise(
// RUNTIME_CALL: error: no matching function for call to 'eltwise_di(
// RUNTIME_CALL: error: no matching function for call to 'eltwise_di(
// RUNTIME_CALL: error: no matching function for call to 'matmul(
// RUNTIME_CALL: error: no matching function for call to 'matmul(
// RUNTIME_CALL: error: no matching function for call to 'matmul_di(
// RUNTIME_CALL: error: no matching function for call to 'matmul_di(
// RUNTIME_CALL: error: no matching function for call to 'pool(
// RUNTIME_CALL: error: no matching function for call to 'pool(
// RUNTIME_CALL: error: no matching function for call to 'shift_srcb(
// RUNTIME_CALL: error: no matching function for call to 'shift_srcb(
// clang-format on

//--- standalone-types.cpp
#include "hal/fpu/types.h"

static_assert(hal::fpu::DEST_ROW_MAX == 1023u);
static_assert(hal::fpu::SRC_ROW_MAX == 63u);
static_assert(hal::fpu::DI_ROW_SHIFT == 2u);
static_assert(hal::fpu::DI_ROW_GRANULARITY == (1u << hal::fpu::DI_ROW_SHIFT));
static_assert(hal::fpu::DI_SRC_ROW_MAX == 60u);
static_assert(hal::fpu::DI_DEST_ROW_MAX == 1020u);
static_assert(hal::fpu::FPU_MATH_ROWS == 8u);

//--- standalone-eltwise.cpp
#include "hal/fpu/eltwise.h"

static_assert(
    hal::fpu::operation::eltwise<hal::fpu::Eltwise {.operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}}>() ==
    TT_OP_ELWADD(0u, 0u, 0u, 0u, 0u));

//--- standalone-matmul.cpp
#include "hal/fpu/matmul.h"

static_assert(hal::fpu::operation::matmul<hal::fpu::Matmul {.address_modifier = hal::rwc::AddrModId {0}}>() == TT_OP_MVMUL(0u, 0u, 0u, 0u));

//--- standalone-pool.cpp
#include "hal/fpu/pool.h"

static_assert(
    hal::fpu::operation::pool<hal::fpu::Pool {.function = hal::fpu::PoolFunction::Sum, .address_modifier = hal::rwc::AddrModId {0}}>() ==
    TT_OP_GAPOOL(0u, 1u, 0u, 0u, 0u));

//--- standalone-shift.cpp
#include "hal/fpu/shift.h"

static_assert(hal::fpu::operation::shift_srcb<hal::fpu::ShiftSrcB {.address_modifier = hal::rwc::AddrModId {0}}>() == TT_OP_SHIFTXB(0u, 0u, 0u));

//--- standalone.cpp
#include "hal/fpu.h"
#include "hal/sequence.h"

namespace fpu = hal::fpu;
namespace rwc = hal::rwc;

// Bit-exact encoding parity for all 11 Quasar FPU opcodes.
static_assert(
    fpu::operation::eltwise<fpu::Eltwise {.operation = fpu::EltwiseOperation::Add, .address_modifier = rwc::AddrModId {0}}>() ==
    TT_OP_ELWADD(0u, 0u, 0u, 0u, 0u));
static_assert(
    fpu::operation::eltwise<fpu::Eltwise {
        .operation        = fpu::EltwiseOperation::Subtract,
        .broadcast        = fpu::Broadcast::Column0,
        .dest_write       = fpu::DestWriteMode::Accumulate,
        .address_modifier = rwc::AddrModId {5},
        .dest_row_offset  = 1023u,
        .clear_dvalid     = rwc::ClearDvalid::SrcA,
    }>() == TT_OP_ELWSUB(1u, 1u, 1u, 5u, 1023u));
static_assert(
    fpu::operation::eltwise<fpu::Eltwise {
        .operation        = fpu::EltwiseOperation::Multiply,
        .broadcast        = fpu::Broadcast::Row,
        .dest_write       = fpu::DestWriteMode::Overwrite,
        .address_modifier = rwc::AddrModId {3},
        .dest_row_offset  = 16u,
        .clear_dvalid     = rwc::ClearDvalid::SrcB,
    }>() == TT_OP_ELWMUL(2u, 0u, 2u, 3u, 16u));
static_assert(
    fpu::operation::eltwise<fpu::Eltwise {
        .operation        = fpu::EltwiseOperation::Multiply,
        .broadcast        = fpu::Broadcast::Scalar,
        .dest_write       = fpu::DestWriteMode::Accumulate,
        .address_modifier = rwc::AddrModId {7},
        .dest_row_offset  = 1023u,
        .clear_dvalid     = rwc::ClearDvalid::Both,
    }>() == TT_OP_ELWMUL(3u, 1u, 3u, 7u, 1023u));

static_assert(
    fpu::operation::eltwise_di<fpu::EltwiseDi {
        .operation        = fpu::EltwiseOperation::Add,
        .broadcast        = fpu::Broadcast::None,
        .dest_write       = fpu::DestWriteMode::Overwrite,
        .address_modifier = rwc::AddrModId {0},
        .src_a_row_offset = 0u,
        .src_b_row_offset = 32u,
        .dest_row_offset  = 0u,
        .clear_dvalid     = rwc::ClearDvalid::None,
    }>() == TT_OP_ELWADDDI(0u, 0u, 8u, 0u, 0u, 0u));
static_assert(
    fpu::operation::eltwise_di<fpu::EltwiseDi {
        .operation        = fpu::EltwiseOperation::Subtract,
        .broadcast        = fpu::Broadcast::Row,
        .dest_write       = fpu::DestWriteMode::Accumulate,
        .address_modifier = rwc::AddrModId {4},
        .src_a_row_offset = 12u,
        .src_b_row_offset = 60u,
        .dest_row_offset  = 1020u,
        .clear_dvalid     = rwc::ClearDvalid::SrcB,
    }>() == TT_OP_ELWSUBDI(2u, 6u, 15u, 3u, 4u, 255u));
static_assert(
    fpu::operation::eltwise_di<fpu::EltwiseDi {
        .operation        = fpu::EltwiseOperation::Multiply,
        .broadcast        = fpu::Broadcast::Scalar,
        .dest_write       = fpu::DestWriteMode::Accumulate,
        .address_modifier = rwc::AddrModId {7},
        .src_a_row_offset = 60u,
        .src_b_row_offset = 4u,
        .dest_row_offset  = 1020u,
        .clear_dvalid     = rwc::ClearDvalid::Both,
    }>() == TT_OP_ELWMULDI(3u, 7u, 1u, 15u, 7u, 255u));

static_assert(fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::AddrModId {0}}>() == TT_OP_MVMUL(0u, 0u, 0u, 0u));
static_assert(
    fpu::operation::matmul<fpu::Matmul {
        .mode             = fpu::MatmulMode::OneFourthBandwidth,
        .address_modifier = rwc::AddrModId {2},
        .dest_row_offset  = 5u,
        .clear_dvalid     = rwc::ClearDvalid::SrcA,
    }>() == TT_OP_MVMUL(1u, 1u, 2u, 5u));
static_assert(
    fpu::operation::matmul<fpu::Matmul {
        .mode             = fpu::MatmulMode::Sparse,
        .address_modifier = rwc::AddrModId {7},
        .dest_row_offset  = 1023u,
        .clear_dvalid     = rwc::ClearDvalid::Both,
    }>() == TT_OP_MVMUL(3u, 2u, 7u, 1023u));

static_assert(
    fpu::operation::matmul_di<fpu::MatmulDi {
        .mode             = fpu::MatmulMode::FullBandwidth,
        .address_modifier = rwc::AddrModId {1},
        .src_a_row_offset = 16u,
        .src_b_row_offset = 32u,
        .dest_row_offset  = 48u,
        .clear_dvalid     = rwc::ClearDvalid::None,
    }>() == TT_OP_MVMULDI(0u, 0u, 8u, 4u, 1u, 12u));
static_assert(
    fpu::operation::matmul_di<fpu::MatmulDi {
        .mode             = fpu::MatmulMode::Sparse,
        .address_modifier = rwc::AddrModId {7},
        .src_a_row_offset = 60u,
        .src_b_row_offset = 60u,
        .dest_row_offset  = 1020u,
        .clear_dvalid     = rwc::ClearDvalid::Both,
    }>() == TT_OP_MVMULDI(3u, 2u, 15u, 15u, 7u, 255u));

static_assert(
    fpu::operation::pool<fpu::Pool {.function = fpu::PoolFunction::Sum, .address_modifier = rwc::AddrModId {0}}>() == TT_OP_GAPOOL(0u, 1u, 0u, 0u, 0u));
static_assert(
    fpu::operation::pool<fpu::Pool {
        .function         = fpu::PoolFunction::Sum,
        .mode             = fpu::PoolMode::SingleRow,
        .address_modifier = rwc::AddrModId {3},
        .dest_row_offset  = 8u,
        .clear_dvalid     = rwc::ClearDvalid::SrcA,
    }>() == TT_OP_GAPOOL(1u, 0u, 3u, 0u, 8u));
static_assert(
    fpu::operation::pool<fpu::Pool {
        .function         = fpu::PoolFunction::Maximum,
        .mode             = fpu::PoolMode::Face16x16,
        .address_modifier = rwc::AddrModId {7},
        .dest_row_offset  = 1023u,
        .clear_dvalid     = rwc::ClearDvalid::Both,
    }>() == TT_OP_GMPOOL(3u, 1u, 7u, 0u, 1023u));

static_assert(fpu::operation::shift_srcb<fpu::ShiftSrcB {.address_modifier = rwc::AddrModId {0}}>() == TT_OP_SHIFTXB(0u, 0u, 0u));
static_assert(
    fpu::operation::shift_srcb<fpu::ShiftSrcB {.mode = fpu::ShiftMode::ZeroFill, .address_modifier = rwc::AddrModId {7}, .src_b_row_offset = 63u}>() ==
    TT_OP_SHIFTXB(7u, 1u, 63u));

constexpr auto all_six = hal::sequence<
    fpu::operation::eltwise<fpu::Eltwise {.operation = fpu::EltwiseOperation::Add, .address_modifier = rwc::AddrModId {0}}>(),
    fpu::operation::eltwise_di<fpu::EltwiseDi {
        .operation        = fpu::EltwiseOperation::Multiply,
        .address_modifier = rwc::AddrModId {1},
        .src_a_row_offset = 4u,
        .src_b_row_offset = 8u,
        .dest_row_offset  = 12u,
    }>(),
    fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::AddrModId {2}}>(),
    fpu::operation::matmul_di<fpu::MatmulDi {
        .address_modifier = rwc::AddrModId {3}, .src_a_row_offset = 16u, .src_b_row_offset = 32u, .dest_row_offset = 48u}>(),
    fpu::operation::pool<fpu::Pool {.function = fpu::PoolFunction::Maximum, .address_modifier = rwc::AddrModId {4}}>(),
    fpu::operation::shift_srcb<fpu::ShiftSrcB {.address_modifier = rwc::AddrModId {5}, .src_b_row_offset = 16u}>()>;
static_assert(decltype(all_six)::count == 6u);

//--- four-row-variant.cpp
#include "hal/fpu.h"

namespace fpu = hal::fpu;
namespace rwc = hal::rwc;

static_assert(fpu::FPU_MATH_ROWS == 4u);
static_assert(
    fpu::operation::matmul_di<fpu::MatmulDi {
        .address_modifier = rwc::AddrModId {0},
        .src_a_row_offset = 4u,
        .src_b_row_offset = 4u,
        .dest_row_offset  = 4u,
    }>() == TT_OP_MVMULDI(0u, 0u, 1u, 1u, 0u, 1u));
static_assert(
    fpu::operation::eltwise_di<fpu::EltwiseDi {
        .operation        = fpu::EltwiseOperation::Add,
        .address_modifier = rwc::AddrModId {1},
        .src_a_row_offset = 12u,
        .src_b_row_offset = 12u,
        .dest_row_offset  = 12u,
    }>() == TT_OP_ELWADDDI(0u, 0u, 3u, 3u, 1u, 3u));

//--- eltwise-unset-op.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise<hal::fpu::Eltwise {.address_modifier = hal::rwc::AddrModId {0}}>();

//--- eltwise-forged-op.cpp
#include "hal/fpu.h"
constexpr auto bad =
    hal::fpu::operation::eltwise<hal::fpu::Eltwise {.operation = static_cast<hal::fpu::EltwiseOperation>(3u), .address_modifier = hal::rwc::AddrModId {0}}>();

//--- eltwise-forged-bcast.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise<hal::fpu::Eltwise {
    .operation = hal::fpu::EltwiseOperation::Add, .broadcast = static_cast<hal::fpu::Broadcast>(4u), .address_modifier = hal::rwc::AddrModId {0}}>();

//--- eltwise-forged-write.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise<hal::fpu::Eltwise {
    .operation = hal::fpu::EltwiseOperation::Add, .dest_write = static_cast<hal::fpu::DestWriteMode>(2u), .address_modifier = hal::rwc::AddrModId {0}}>();

//--- eltwise-unset-mod.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise<hal::fpu::Eltwise {.operation = hal::fpu::EltwiseOperation::Add}>();

//--- eltwise-forged-mod-8.cpp
#include "hal/fpu.h"
constexpr auto bad =
    hal::fpu::operation::eltwise<hal::fpu::Eltwise {.operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {8}}>();

//--- eltwise-forged-mod-255.cpp
#include "hal/fpu.h"
constexpr auto bad =
    hal::fpu::operation::eltwise<hal::fpu::Eltwise {.operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {255}}>();

//--- eltwise-dst-oob.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise<hal::fpu::Eltwise {
    .operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}, .dest_row_offset = 1024u}>();

//--- eltwise-forged-clr.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise<hal::fpu::Eltwise {
    .operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}, .clear_dvalid = hal::rwc::ClearDvalid {4}}>();

//--- eltwisedi-unset-op.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {.address_modifier = hal::rwc::AddrModId {0}}>();

//--- eltwisedi-forged-op.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation = static_cast<hal::fpu::EltwiseOperation>(3u), .address_modifier = hal::rwc::AddrModId {0}}>();

//--- eltwisedi-forged-bcast.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation = hal::fpu::EltwiseOperation::Add, .broadcast = static_cast<hal::fpu::Broadcast>(4u), .address_modifier = hal::rwc::AddrModId {0}}>();

//--- eltwisedi-forged-write.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation = hal::fpu::EltwiseOperation::Add, .dest_write = static_cast<hal::fpu::DestWriteMode>(2u), .address_modifier = hal::rwc::AddrModId {0}}>();

//--- eltwisedi-unset-mod.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {.operation = hal::fpu::EltwiseOperation::Add}>();

//--- eltwisedi-forged-mod.cpp
#include "hal/fpu.h"
constexpr auto bad =
    hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {.operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {8}}>();

//--- eltwisedi-srca-oob.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}, .src_a_row_offset = 64u}>();

//--- eltwisedi-srca-oob-61.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}, .src_a_row_offset = 61u}>();

//--- eltwisedi-srca-unaligned-1.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}, .src_a_row_offset = 1u}>();

//--- eltwisedi-srca-unaligned-2.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}, .src_a_row_offset = 2u}>();

//--- eltwisedi-srca-unaligned-3.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}, .src_a_row_offset = 3u}>();

//--- eltwisedi-srcb-oob.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}, .src_b_row_offset = 64u}>();

//--- eltwisedi-srcb-unaligned.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}, .src_b_row_offset = 6u}>();

//--- eltwisedi-dst-oob.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}, .dest_row_offset = 1024u}>();

//--- eltwisedi-dst-unaligned.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}, .dest_row_offset = 6u}>();

//--- eltwisedi-forged-clr.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}, .clear_dvalid = hal::rwc::ClearDvalid {4}}>();

//--- matmul-forged-mode.cpp
#include "hal/fpu.h"
constexpr auto bad =
    hal::fpu::operation::matmul<hal::fpu::Matmul {.mode = static_cast<hal::fpu::MatmulMode>(3u), .address_modifier = hal::rwc::AddrModId {0}}>();

//--- matmul-unset-mod.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::matmul<hal::fpu::Matmul {}>();

//--- matmul-forged-mod.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::matmul<hal::fpu::Matmul {.address_modifier = hal::rwc::AddrModId {8}}>();

//--- matmul-dst-oob.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::matmul<hal::fpu::Matmul {.address_modifier = hal::rwc::AddrModId {0}, .dest_row_offset = 1024u}>();

//--- matmul-forged-clr.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::matmul<hal::fpu::Matmul {.address_modifier = hal::rwc::AddrModId {0}, .clear_dvalid = hal::rwc::ClearDvalid {4}}>();

//--- matmuldi-forged-mode.cpp
#include "hal/fpu.h"
constexpr auto bad =
    hal::fpu::operation::matmul_di<hal::fpu::MatmulDi {.mode = static_cast<hal::fpu::MatmulMode>(3u), .address_modifier = hal::rwc::AddrModId {0}}>();

//--- matmuldi-unset-mod.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::matmul_di<hal::fpu::MatmulDi {}>();

//--- matmuldi-forged-mod.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::matmul_di<hal::fpu::MatmulDi {.address_modifier = hal::rwc::AddrModId {8}}>();

//--- matmuldi-srca-oob.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::matmul_di<hal::fpu::MatmulDi {.address_modifier = hal::rwc::AddrModId {0}, .src_a_row_offset = 64u}>();

//--- matmuldi-srca-unaligned.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::matmul_di<hal::fpu::MatmulDi {.address_modifier = hal::rwc::AddrModId {0}, .src_a_row_offset = 1u}>();

//--- matmuldi-srcb-oob.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::matmul_di<hal::fpu::MatmulDi {.address_modifier = hal::rwc::AddrModId {0}, .src_b_row_offset = 64u}>();

//--- matmuldi-srcb-unaligned.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::matmul_di<hal::fpu::MatmulDi {.address_modifier = hal::rwc::AddrModId {0}, .src_b_row_offset = 3u}>();

//--- matmuldi-dst-oob.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::matmul_di<hal::fpu::MatmulDi {.address_modifier = hal::rwc::AddrModId {0}, .dest_row_offset = 1024u}>();

//--- matmuldi-dst-unaligned.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::matmul_di<hal::fpu::MatmulDi {.address_modifier = hal::rwc::AddrModId {0}, .dest_row_offset = 2u}>();

//--- matmuldi-forged-clr.cpp
#include "hal/fpu.h"
constexpr auto bad =
    hal::fpu::operation::matmul_di<hal::fpu::MatmulDi {.address_modifier = hal::rwc::AddrModId {0}, .clear_dvalid = hal::rwc::ClearDvalid {4}}>();

//--- pool-unset-fn.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::pool<hal::fpu::Pool {.address_modifier = hal::rwc::AddrModId {0}}>();

//--- pool-forged-fn.cpp
#include "hal/fpu.h"
constexpr auto bad =
    hal::fpu::operation::pool<hal::fpu::Pool {.function = static_cast<hal::fpu::PoolFunction>(2u), .address_modifier = hal::rwc::AddrModId {0}}>();

//--- pool-forged-mode.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::pool<hal::fpu::Pool {
    .function = hal::fpu::PoolFunction::Sum, .mode = static_cast<hal::fpu::PoolMode>(2u), .address_modifier = hal::rwc::AddrModId {0}}>();

//--- pool-unset-mod.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::pool<hal::fpu::Pool {.function = hal::fpu::PoolFunction::Sum}>();

//--- pool-forged-mod.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::pool<hal::fpu::Pool {.function = hal::fpu::PoolFunction::Maximum, .address_modifier = hal::rwc::AddrModId {8}}>();

//--- pool-dst-oob.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::pool<hal::fpu::Pool {
    .function = hal::fpu::PoolFunction::Sum, .address_modifier = hal::rwc::AddrModId {0}, .dest_row_offset = 1024u}>();

//--- pool-forged-clr.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::pool<hal::fpu::Pool {
    .function = hal::fpu::PoolFunction::Sum, .address_modifier = hal::rwc::AddrModId {0}, .clear_dvalid = hal::rwc::ClearDvalid {4}}>();

//--- shift-forged-mode.cpp
#include "hal/fpu.h"
constexpr auto bad =
    hal::fpu::operation::shift_srcb<hal::fpu::ShiftSrcB {.mode = static_cast<hal::fpu::ShiftMode>(2u), .address_modifier = hal::rwc::AddrModId {0}}>();

//--- shift-unset-mod.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::shift_srcb<hal::fpu::ShiftSrcB {}>();

//--- shift-forged-mod.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::shift_srcb<hal::fpu::ShiftSrcB {.address_modifier = hal::rwc::AddrModId {8}}>();

//--- shift-row-oob.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::shift_srcb<hal::fpu::ShiftSrcB {.address_modifier = hal::rwc::AddrModId {0}, .src_b_row_offset = 64u}>();

//--- multi-invalid-eltwise.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise<hal::fpu::Eltwise {
    .operation        = static_cast<hal::fpu::EltwiseOperation>(9u),
    .broadcast        = static_cast<hal::fpu::Broadcast>(9u),
    .dest_write       = static_cast<hal::fpu::DestWriteMode>(9u),
    .address_modifier = hal::rwc::AddrModId {9},
    .dest_row_offset  = 2048u,
    .clear_dvalid     = hal::rwc::ClearDvalid {9},
}>();

//--- multi-invalid-eltwisedi.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::eltwise_di<hal::fpu::EltwiseDi {
    .operation        = hal::fpu::EltwiseOperation::Add,
    .address_modifier = hal::rwc::AddrModId {8},
    .src_a_row_offset = 63u,
    .src_b_row_offset = 65u,
    .dest_row_offset  = 1022u,
    .clear_dvalid     = hal::rwc::ClearDvalid {5},
}>();

//--- multi-invalid-matmuldi.cpp
#include "hal/fpu.h"
constexpr auto bad = hal::fpu::operation::matmul_di<hal::fpu::MatmulDi {
    .mode             = hal::fpu::MatmulMode::FullBandwidth,
    .address_modifier = hal::rwc::AddrModId {0},
    .src_a_row_offset = 2u,
    .src_b_row_offset = 64u,
    .dest_row_offset  = 6u,
    .clear_dvalid     = hal::rwc::ClearDvalid {4},
}>();

//--- sequence-invalid-desc.cpp
#include "hal/fpu.h"
#include "hal/sequence.h"
constexpr auto bad = hal::sequence<
    hal::fpu::operation::matmul<hal::fpu::Matmul {.address_modifier = hal::rwc::AddrModId {0}}>(),
    hal::fpu::operation::matmul_di<hal::fpu::MatmulDi {.address_modifier = hal::rwc::AddrModId {1}, .dest_row_offset = 6u}>()>;

//--- direct-issuer-invalid.cpp
#include "hal/fpu.h"

void bad_issue()
{
    hal::fpu::eltwise<hal::fpu::Eltwise {.operation = hal::fpu::EltwiseOperation::Add}>();
}

//--- dynamic-nttp.cpp
#include <cstdint>

#include "hal/fpu.h"

void reject_dynamic(
    const hal::fpu::EltwiseOperation op,
    const std::uint32_t src_a,
    const hal::fpu::MatmulMode mode,
    const std::uint32_t dest,
    const hal::fpu::PoolFunction fn,
    const std::uint32_t row)
{
    hal::fpu::eltwise<hal::fpu::Eltwise {.operation = op, .address_modifier = hal::rwc::AddrModId {0}}>();
    hal::fpu::eltwise_di<hal::fpu::EltwiseDi {
        .operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}, .src_a_row_offset = src_a}>();
    hal::fpu::matmul<hal::fpu::Matmul {.mode = mode, .address_modifier = hal::rwc::AddrModId {0}}>();
    hal::fpu::matmul_di<hal::fpu::MatmulDi {.address_modifier = hal::rwc::AddrModId {0}, .dest_row_offset = dest}>();
    hal::fpu::pool<hal::fpu::Pool {.function = fn, .address_modifier = hal::rwc::AddrModId {0}}>();
    hal::fpu::shift_srcb<hal::fpu::ShiftSrcB {.address_modifier = hal::rwc::AddrModId {0}, .src_b_row_offset = row}>();
}

//--- runtime-calls.cpp
#include "hal/fpu.h"

void reject_runtime_overloads()
{
    constexpr hal::fpu::Eltwise elw {.operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}};
    constexpr hal::fpu::EltwiseDi elw_di {.operation = hal::fpu::EltwiseOperation::Add, .address_modifier = hal::rwc::AddrModId {0}};
    constexpr hal::fpu::Matmul mm {.address_modifier = hal::rwc::AddrModId {0}};
    constexpr hal::fpu::MatmulDi mm_di {.address_modifier = hal::rwc::AddrModId {0}};
    constexpr hal::fpu::Pool pl {.function = hal::fpu::PoolFunction::Sum, .address_modifier = hal::rwc::AddrModId {0}};
    constexpr hal::fpu::ShiftSrcB sh {.address_modifier = hal::rwc::AddrModId {0}};

    hal::fpu::eltwise(elw);
    (void)hal::fpu::operation::eltwise(elw);
    hal::fpu::eltwise_di(elw_di);
    (void)hal::fpu::operation::eltwise_di(elw_di);
    hal::fpu::matmul(mm);
    (void)hal::fpu::operation::matmul(mm);
    hal::fpu::matmul_di(mm_di);
    (void)hal::fpu::operation::matmul_di(mm_di);
    hal::fpu::pool(pl);
    (void)hal::fpu::operation::pool(pl);
    hal::fpu::shift_srcb(sh);
    (void)hal::fpu::operation::shift_srcb(sh);
}
