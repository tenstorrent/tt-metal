// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/faces-zero.cpp 2>&1 | FileCheck %s --check-prefix=CONSTANT
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/faces-overflow.cpp 2>&1 | FileCheck %s --check-prefix=CONSTANT
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/face-overflow.cpp 2>&1 | FileCheck %s --check-prefix=CONSTANT
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/face-row-overflow.cpp 2>&1 | FileCheck %s --check-prefix=CONSTANT
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/relative-row-low.cpp 2>&1 | FileCheck %s --check-prefix=RELATIVE_ROW
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/relative-row-high.cpp 2>&1 | FileCheck %s --check-prefix=RELATIVE_ROW
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/srca-default.cpp 2>&1 | FileCheck %s --check-prefix=TRANSFER
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/srca-odd-modifier.cpp 2>&1 | FileCheck %s --check-prefix=EXPERIMENTAL
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/experimental-rows.cpp 2>&1 | FileCheck %s --check-prefix=EXPERIMENTAL_ROWS
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/experimental-runtime-constant.cpp 2>&1 | FileCheck %s --check-prefix=CONSTANT
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/srca-source-row.cpp 2>&1 | FileCheck %s --check-prefix=TRANSFER
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/srca-zeroed-row.cpp 2>&1 | FileCheck %s --check-prefix=TRANSFER
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/srcb-eight-rows.cpp 2>&1 | FileCheck %s --check-prefix=TRANSFER
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/srcb-row-broadcast-one.cpp 2>&1 | FileCheck %s --check-prefix=TRANSFER
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/srcb-broadcast-value.cpp 2>&1 | FileCheck %s --check-prefix=TRANSFER
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/dst-to-srca-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=TRANSFER
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/dst-to-srcb-dst-row.cpp 2>&1 | FileCheck %s --check-prefix=TRANSFER
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/dst-to-srcb-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=TRANSFER
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/srcb-to-srca-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=TRANSFER
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/address-modifier.cpp 2>&1 | FileCheck %s --check-prefix=TRANSFER
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/span-zero-rows.cpp 2>&1 | FileCheck %s --check-prefix=SPAN
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/span-partial-block.cpp 2>&1 | FileCheck %s --check-prefix=SPAN
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/span-instruction-limit.cpp 2>&1 | FileCheck %s --check-prefix=SPAN
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/span-past-srcb.cpp 2>&1 | FileCheck %s --check-prefix=SPAN
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/span-odd-final-modifier.cpp 2>&1 | FileCheck %s --check-prefix=SPAN
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/span-odd-first-modifier.cpp 2>&1 | FileCheck %s --check-prefix=SPAN
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/operation-span.cpp 2>&1 | FileCheck %s --check-prefix=OPERATION_SPAN
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/operation-invalid.cpp 2>&1 | FileCheck %s --check-prefix=TRANSFER
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/runtime-operation-constant.cpp 2>&1 | FileCheck %s --check-prefix=CONSTANT
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/not-a-move.cpp 2>&1 | FileCheck %s --check-prefix=NOT_A_MOVE
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/unsupported-pair.cpp 2>&1 | FileCheck %s --check-prefix=UNSUPPORTED_PAIR
// clang-format on

// Match an actual compiler error, not the echoed static_assert source text.
// An invalid value checked by hal::detail::require in a constant expression is rejected by a trap.
// CONSTANT: error: '__builtin_trap()' is not a constant expression
// RELATIVE_ROW: error: static assertion failed: counter-relative row offset must fit ten signed bits
// TRANSFER: error: static assertion failed: invalid move transfer
// EXPERIMENTAL: error: static assertion failed: one-row MOVA2D with an odd address modifier is experimental: use hal::fpu::experimental::transfer
// EXPERIMENTAL_ROWS: error: static assertion failed: invalid MOVA2D transfer
// SPAN: error: static assertion failed: invalid move span
// OPERATION_SPAN: error: static assertion failed: operation().transfer() encodes one hal::move::Transfer; issue a Span with MatrixUnit.transfer()
// NOT_A_MOVE: error: static assertion failed: transfer() takes a hal::move::Transfer or hal::move::Span
// UNSUPPORTED_PAIR: error: variable {{.*}}hal::move::Transfer<hal::move::Dst, hal::move::Dst> transfer' has initializer but incomplete type

//--- common.h
#pragma once

#include <cstdint>

#include "hal/fpu.h"

namespace fpu = hal::fpu;
namespace mv  = hal::move;

using hal::AddressModifier;

//--- faces-zero.cpp
#include "common.h"

constexpr mv::RowCount rows = mv::rows::faces(0);

//--- faces-overflow.cpp
#include "common.h"

constexpr mv::RowCount rows = mv::rows::faces(65);

//--- face-overflow.cpp
#include "common.h"

constexpr std::uint32_t row = mv::face(64);

//--- face-row-overflow.cpp
#include "common.h"

constexpr std::uint32_t row = mv::face(1).row(16);

//--- relative-row-low.cpp
#include "common.h"

constexpr std::uint32_t row = mv::relative_row<-513>();

//--- relative-row-high.cpp
#include "common.h"

constexpr std::uint32_t row = mv::relative_row<512>();

//--- srca-default.cpp
#include "common.h"

// A Transfer has no default row count.
void probe()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcA, mv::Dst> {}>();
}

//--- srca-odd-modifier.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcA, mv::Dst> {.number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod1}>();
}

//--- experimental-rows.cpp
#include "common.h"

void probe()
{
    fpu::experimental::transfer<mv::Transfer<mv::SrcA, mv::Dst> {.number_of_rows = mv::rows::Four, .address_modifier = AddressModifier::AddrMod1}>();
}

//--- experimental-runtime-constant.cpp
#include "common.h"

constexpr hal::Operation operation = fpu::experimental::transfer_operation(mv::Transfer<mv::SrcA, mv::Dst> {.number_of_rows = mv::rows::Four});

//--- srca-source-row.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 64, .number_of_rows = mv::rows::Eight}>();
}

//--- srca-zeroed-row.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 16, .number_of_rows = mv::rows::One}>();
}

//--- srcb-eight-rows.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcB, mv::Dst> {.number_of_rows = mv::rows::Eight}>();
}

//--- srcb-row-broadcast-one.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcB, mv::Dst> {.number_of_rows = mv::rows::One, .broadcast = mv::Broadcast::Row}>();
}

//--- srcb-broadcast-value.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcB, mv::Dst> {.number_of_rows = mv::rows::One, .broadcast = static_cast<mv::Broadcast>(4)}>();
}

//--- dst-to-srca-unaligned.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::Dst, mv::SrcA> {.to_row = 2, .number_of_rows = mv::rows::Four}>();
}

//--- dst-to-srcb-unaligned.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::Dst, mv::SrcB> {.to_row = 2, .number_of_rows = mv::rows::Four}>();
}

//--- dst-to-srcb-dst-row.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::Dst, mv::SrcB> {.from_row = 1024, .number_of_rows = mv::rows::One}>();
}

//--- srcb-to-srca-unaligned.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcB, mv::SrcA> {.to_row = 6, .number_of_rows = mv::rows::Four}>();
}

//--- address-modifier.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::Dst, mv::SrcB> {.number_of_rows = mv::rows::One, .address_modifier = static_cast<AddressModifier>(8)}>();
}

//--- span-zero-rows.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::Dst, mv::SrcB> {}>();
}

//--- span-partial-block.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::SrcB, mv::Dst> {.rows = {12}, .broadcast = mv::Broadcast::Row}>();
}

//--- span-instruction-limit.cpp
#include "common.h"

// One-row blocks: 17 instructions.
void probe()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::SrcB, mv::SrcA> {.rows = {17}}>();
}

//--- span-past-srcb.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::Dst, mv::SrcB> {.to_row = 4, .rows = mv::rows::faces(4)}>();
}

//--- span-odd-final-modifier.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::SrcA, mv::Dst> {.rows = {2}, .final_address_modifier = AddressModifier::AddrMod3}>();
}

//--- span-odd-first-modifier.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::SrcA, mv::Dst> {
        .rows = {2}, .address_modifier = AddressModifier::AddrMod1, .final_address_modifier = AddressModifier::AddrMod0}>();
}

//--- operation-span.cpp
#include "common.h"

constexpr hal::Operation operation = fpu::MatrixUnit.operation().transfer<mv::Span<mv::Dst, mv::SrcB> {.rows = mv::rows::Face}>();

//--- operation-invalid.cpp
#include "common.h"

constexpr hal::Operation operation = fpu::MatrixUnit.operation().transfer<mv::Transfer<mv::Dst, mv::SrcB> {.number_of_rows = mv::rows::Eight}>();

//--- runtime-operation-constant.cpp
#include "common.h"

constexpr hal::Operation operation = fpu::MatrixUnit.operation().transfer(mv::Transfer<mv::Dst, mv::SrcB> {.number_of_rows = mv::rows::Eight});

//--- not-a-move.cpp
#include "common.h"

void probe()
{
    fpu::MatrixUnit.transfer<mv::rows::Face>();
}

//--- unsupported-pair.cpp
#include "common.h"

constexpr mv::Transfer<mv::Dst, mv::Dst> transfer {};
