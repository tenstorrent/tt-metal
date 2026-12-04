// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: %split-file %s %t
// RUN: %{blackhole_tensix_compile} %{blackhole_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{blackhole_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{blackhole_compare_codegen} %t/codegen.dump
// RUN: %{blackhole_tensix_compile} %{blackhole_math_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{blackhole_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
// RUN: %{blackhole_tensix_compile} %{blackhole_math_thread} -DENABLE_LLK_ASSERT -c %t/compile_time.cpp -o %t/compile_time.o
// RUN: %{blackhole_objdump} -d %t/compile_time.o | FileCheck %s

// MOVB2D: SrcB rows to Dst rows, with optional broadcast.
// Compare each runtime HAL function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.
// codegen.cpp is compiled without LLK_ASSERT so runtime paths contain only the
// issued instructions; asserts.cpp checks the runtime asserts.

//--- common.h
#pragma once

#include <cstdint>

#include "hal/fpu.h"

namespace fpu = hal::fpu;
namespace mv  = hal::move;

using hal::AddressModifier;

//--- compile_time.cpp
#include "common.h"

template <mv::Broadcast Broadcast, std::uint16_t Rows>
constexpr mv::Transfer<mv::SrcB, mv::Dst> shape {
    .from_row = 5, .to_row = 32, .number_of_rows = {Rows}, .broadcast = Broadcast, .address_modifier = AddressModifier::AddrMod1};

// Objdump prints MOVB2D as dest_32b_lo,src,addr_mode,movb2d_instr_mod,dst.
// The modifier ORs 4 for four rows, 2 for row broadcast (eight rows) and 1 for column broadcast.
extern "C" __attribute__((noinline, used)) void srcb_one_and_four_rows()
{
    fpu::MatrixUnit.transfer<shape<mv::Broadcast::None, 1>>();
    fpu::MatrixUnit.transfer<shape<mv::Broadcast::Column0, 1>>();
    fpu::MatrixUnit.transfer<shape<mv::Broadcast::None, 4>>();
    fpu::MatrixUnit.transfer<shape<mv::Broadcast::Column0, 4>>();
}

// CHECK-LABEL: <srcb_one_and_four_rows>:
// CHECK-NEXT: ttmovb2d 0,5,1,0,32{{$}}
// CHECK-NEXT: ttmovb2d 0,5,1,1,32{{$}}
// CHECK-NEXT: ttmovb2d 0,5,1,4,32{{$}}
// CHECK-NEXT: ttmovb2d 0,5,1,5,32{{$}}
// CHECK-NEXT: ret

extern "C" __attribute__((noinline, used)) void srcb_row_broadcasts()
{
    fpu::MatrixUnit.transfer<shape<mv::Broadcast::Row, 8>>();
    fpu::MatrixUnit.transfer<shape<mv::Broadcast::Scalar, 8>>();
}

// CHECK-LABEL: <srcb_row_broadcasts>:
// CHECK-NEXT: ttmovb2d 0,5,1,2,32{{$}}
// CHECK-NEXT: ttmovb2d 0,5,1,3,32{{$}}
// CHECK-NEXT: ret

extern "C" __attribute__((noinline, used)) void srcb_32bit_low()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcB, mv::Dst> {
        .from_row = 63, .to_row = 1023, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod7, .destination_32bit_low = true}>();
}

// CHECK-LABEL: <srcb_32bit_low>:
// CHECK-NEXT: ttmovb2d 1,63,7,0,1023{{$}}
// CHECK-NEXT: ret

// Without row broadcast a span moves four rows per instruction and steps both rows.
extern "C" __attribute__((noinline, used)) void srcb_face_span()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::SrcB, mv::Dst> {
        .from_row = mv::face(1), .to_row = mv::face(8), .rows = mv::rows::Face, .final_address_modifier = AddressModifier::AddrMod3}>();
}

// CHECK-LABEL: <srcb_face_span>:
// CHECK-NEXT: ttmovb2d 0,16,0,4,128{{$}}
// CHECK-NEXT: ttmovb2d 0,20,0,4,132{{$}}
// CHECK-NEXT: ttmovb2d 0,24,0,4,136{{$}}
// CHECK-NEXT: ttmovb2d 0,28,3,4,140{{$}}
// CHECK-NEXT: ret

extern "C" __attribute__((noinline, used)) void srcb_column_span()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::SrcB, mv::Dst> {
        .from_row               = 0,
        .to_row                 = 0,
        .rows                   = mv::rows::faces(2),
        .broadcast              = mv::Broadcast::Column0,
        .address_modifier       = AddressModifier::AddrMod2,
        .final_address_modifier = AddressModifier::AddrMod6}>();
}

// CHECK-LABEL: <srcb_column_span>:
// CHECK-NEXT: ttmovb2d 0,0,2,5,0{{$}}
// CHECK-NEXT: ttmovb2d 0,4,2,5,4{{$}}
// CHECK-NEXT: ttmovb2d 0,8,2,5,8{{$}}
// CHECK-NEXT: ttmovb2d 0,12,2,5,12{{$}}
// CHECK-NEXT: ttmovb2d 0,16,2,5,16{{$}}
// CHECK-NEXT: ttmovb2d 0,20,2,5,20{{$}}
// CHECK-NEXT: ttmovb2d 0,24,2,5,24{{$}}
// CHECK-NEXT: ttmovb2d 0,28,6,5,28{{$}}
// CHECK-NEXT: ret

// A row broadcast reads the same SrcB row for every eight-row block.
extern "C" __attribute__((noinline, used)) void srcb_row_broadcast_span()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::SrcB, mv::Dst> {.from_row = 63, .to_row = mv::face(4), .rows = mv::rows::Face, .broadcast = mv::Broadcast::Row}>();
    fpu::MatrixUnit.transfer<mv::Span<mv::SrcB, mv::Dst> {
        .from_row = 7, .to_row = 0, .rows = mv::rows::Face, .broadcast = mv::Broadcast::Scalar, .address_modifier = AddressModifier::AddrMod1}>();
}

// CHECK-LABEL: <srcb_row_broadcast_span>:
// CHECK-NEXT: ttmovb2d 0,63,0,2,64{{$}}
// CHECK-NEXT: ttmovb2d 0,63,0,2,72{{$}}
// CHECK-NEXT: ttmovb2d 0,7,1,3,0{{$}}
// CHECK-NEXT: ttmovb2d 0,7,1,3,8{{$}}
// CHECK-NEXT: ret

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) std::uint32_t encode_srcb()
{
    return fpu::MatrixUnit.operation()
        .transfer<mv::Transfer<mv::SrcB, mv::Dst> {
            .from_row         = 4,
            .to_row           = 12,
            .number_of_rows   = mv::rows::Four,
            .broadcast        = mv::Broadcast::Column0,
            .address_modifier = AddressModifier::AddrMod3}>();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_encode_srcb()
{
    return TT_OP_MOVB2D(0 /*dest_32b_lo*/, 4 /*src*/, 3 /*addr_mode*/, 5 /*movb2d_instr_mod*/, 12 /*dst*/);
}

extern "C" __attribute__((noinline, used)) std::uint32_t encode_srcb_runtime(const std::uint32_t from_row)
{
    return fpu::MatrixUnit.operation().transfer(
        mv::Transfer<mv::SrcB, mv::Dst> {.from_row = from_row, .to_row = 0, .number_of_rows = mv::rows::Eight, .broadcast = mv::Broadcast::Scalar});
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_encode_srcb_runtime(const std::uint32_t from_row)
{
    return TT_OP_MOVB2D(0 /*dest_32b_lo*/, from_row, 0 /*addr_mode*/, 3 /*movb2d_instr_mod*/, 0 /*dst*/);
}

extern "C" __attribute__((noinline, used)) void srcb_runtime_rows(const std::uint32_t from_row, const std::uint32_t to_row)
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::SrcB, mv::Dst> {
        .from_row = from_row, .to_row = to_row, .number_of_rows = mv::rows::Four, .address_modifier = AddressModifier::AddrMod1});
}

extern "C" __attribute__((noinline, used)) void reference_srcb_runtime_rows(const std::uint32_t from_row, const std::uint32_t to_row)
{
    TT_MOVB2D(0 /*dest_32b_lo*/, from_row, 1 /*addr_mode*/, 4 /*movb2d_instr_mod*/, to_row);
}

extern "C" __attribute__((noinline, used)) void srcb_runtime_row_broadcast_span(const std::uint32_t from_row)
{
    fpu::MatrixUnit.transfer(mv::Span<mv::SrcB, mv::Dst> {
        .from_row = from_row, .to_row = 0, .rows = mv::rows::Face, .broadcast = mv::Broadcast::Row, .final_address_modifier = AddressModifier::AddrMod3});
}

extern "C" __attribute__((noinline, used)) void reference_srcb_runtime_row_broadcast_span(const std::uint32_t from_row)
{
    TT_MOVB2D(0 /*dest_32b_lo*/, from_row, 0 /*addr_mode*/, 2 /*movb2d_instr_mod*/, 0 /*dst*/);
    TT_MOVB2D(0 /*dest_32b_lo*/, from_row, 3 /*addr_mode*/, 2 /*movb2d_instr_mod*/, 8 /*dst*/);
}

//--- asserts.cpp
#include "common.h"

// Invalid runtime descriptors must trap before the instruction is issued;
// valid boundaries must not trap.

extern "C" __attribute__((noinline, used)) void srcb_eight_rows_scalar_valid()
{
    fpu::MatrixUnit.transfer(
        mv::Transfer<mv::SrcB, mv::Dst> {.from_row = 63, .to_row = 1016, .number_of_rows = mv::rows::Eight, .broadcast = mv::Broadcast::Scalar});
}

// ASSERT-LABEL: <srcb_eight_rows_scalar_valid>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void srcb_eight_rows_without_row_broadcast_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::SrcB, mv::Dst> {.from_row = 0, .to_row = 0, .number_of_rows = mv::rows::Eight});
}

// ASSERT-LABEL: <srcb_eight_rows_without_row_broadcast_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srcb_row_broadcast_one_row_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::SrcB, mv::Dst> {.from_row = 0, .to_row = 0, .number_of_rows = mv::rows::One, .broadcast = mv::Broadcast::Row});
}

// ASSERT-LABEL: <srcb_row_broadcast_one_row_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srcb_broadcast_value_invalid()
{
    fpu::MatrixUnit.transfer(
        mv::Transfer<mv::SrcB, mv::Dst> {.from_row = 0, .to_row = 0, .number_of_rows = mv::rows::One, .broadcast = static_cast<mv::Broadcast>(4)});
}

// ASSERT-LABEL: <srcb_broadcast_value_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srcb_address_modifier_invalid()
{
    fpu::MatrixUnit.transfer(
        mv::Transfer<mv::SrcB, mv::Dst> {.from_row = 0, .to_row = 0, .number_of_rows = mv::rows::One, .address_modifier = static_cast<AddressModifier>(8)});
}

// ASSERT-LABEL: <srcb_address_modifier_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

// A row-broadcast span issues one instruction per eight rows, so 128 rows is the 16-instruction limit.
extern "C" __attribute__((noinline, used)) void srcb_span_instruction_limit_valid()
{
    fpu::MatrixUnit.transfer(mv::Span<mv::SrcB, mv::Dst> {.from_row = 0, .to_row = 0, .rows = mv::rows::faces(8), .broadcast = mv::Broadcast::Row});
}

// ASSERT-LABEL: <srcb_span_instruction_limit_valid>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void srcb_span_instruction_limit_invalid()
{
    fpu::MatrixUnit.transfer(mv::Span<mv::SrcB, mv::Dst> {.from_row = 0, .to_row = 0, .rows = mv::rows::faces(9), .broadcast = mv::Broadcast::Row});
}

// ASSERT-LABEL: <srcb_span_instruction_limit_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srcb_span_partial_block_invalid()
{
    fpu::MatrixUnit.transfer(mv::Span<mv::SrcB, mv::Dst> {.from_row = 0, .to_row = 0, .rows = {12}, .broadcast = mv::Broadcast::Row});
}

// ASSERT-LABEL: <srcb_span_partial_block_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srcb_span_final_modifier_invalid()
{
    fpu::MatrixUnit.transfer(
        mv::Span<mv::SrcB, mv::Dst> {.from_row = 0, .to_row = 0, .rows = mv::rows::Face, .final_address_modifier = static_cast<AddressModifier>(8)});
}

// ASSERT-LABEL: <srcb_span_final_modifier_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak
