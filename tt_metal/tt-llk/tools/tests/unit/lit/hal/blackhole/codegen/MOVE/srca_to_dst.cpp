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

// MOVA2D: SrcA rows to Dst rows.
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

// Objdump prints MOVA2D as dest_32b_lo,src,addr_mode,instr_mod,dst; instr_mod 2 moves eight rows.
extern "C" __attribute__((noinline, used)) void srca_transfers()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcA, mv::Dst> {
        .from_row = 3, .to_row = 17, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod6}>();
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcA, mv::Dst> {
        .from_row = 56, .to_row = 1016, .number_of_rows = mv::rows::Eight, .address_modifier = AddressModifier::AddrMod7, .destination_32bit_low = true}>();
}

// CHECK-LABEL: <srca_transfers>:
// CHECK-NEXT: ttmova2d 0,3,6,0,17{{$}}
// CHECK-NEXT: ttmova2d 1,56,7,2,1016{{$}}
// CHECK-NEXT: ret

// A span moves eight rows per instruction when eight divides it, one row otherwise.
extern "C" __attribute__((noinline, used)) void srca_face_span()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::SrcA, mv::Dst> {
        .from_row               = mv::face(1),
        .to_row                 = mv::face(2),
        .rows                   = mv::rows::Face,
        .address_modifier       = AddressModifier::AddrMod2,
        .final_address_modifier = AddressModifier::AddrMod3}>();
}

// CHECK-LABEL: <srca_face_span>:
// CHECK-NEXT: ttmova2d 0,16,2,2,32{{$}}
// CHECK-NEXT: ttmova2d 0,24,3,2,40{{$}}
// CHECK-NEXT: ret

extern "C" __attribute__((noinline, used)) void srca_single_row_span()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::SrcA, mv::Dst> {.from_row = mv::face(0).row(5), .to_row = 100, .rows = {3}}>();
}

// CHECK-LABEL: <srca_single_row_span>:
// CHECK-NEXT: ttmova2d 0,5,0,0,100{{$}}
// CHECK-NEXT: ttmova2d 0,6,0,0,101{{$}}
// CHECK-NEXT: ttmova2d 0,7,0,0,102{{$}}
// CHECK-NEXT: ret

extern "C" __attribute__((noinline, used)) void srca_counter_relative()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcA, mv::Dst> {
        .from_row = 0, .to_row = mv::relative_row<-8>(), .number_of_rows = mv::rows::Eight, .address_modifier = AddressModifier::AddrMod1}>();
}

// CHECK-LABEL: <srca_counter_relative>:
// CHECK-NEXT: ttmova2d 0,0,1,2,1016{{$}}
// CHECK-NEXT: ret

// The experimental form also issues a one-row MOVA2D with an odd address modifier,
// which on Blackhole moves the aligned four-row group.
extern "C" __attribute__((noinline, used)) void srca_experimental_four_row_mode()
{
    fpu::experimental::transfer<mv::Transfer<mv::SrcA, mv::Dst> {
        .from_row = 8, .to_row = 32, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod7}>();
    fpu::experimental::transfer<mv::Transfer<mv::SrcA, mv::Dst> {
        .from_row = 0, .to_row = 64, .number_of_rows = mv::rows::Eight, .address_modifier = AddressModifier::AddrMod1}>();
}

// CHECK-LABEL: <srca_experimental_four_row_mode>:
// CHECK-NEXT: ttmova2d 0,8,7,0,32{{$}}
// CHECK-NEXT: ttmova2d 0,0,1,2,64{{$}}
// CHECK-NEXT: ret

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) std::uint32_t encode_srca()
{
    return fpu::MatrixUnit.operation()
        .transfer<mv::Transfer<mv::SrcA, mv::Dst> {
            .from_row = 8, .to_row = 64, .number_of_rows = mv::rows::Eight, .address_modifier = AddressModifier::AddrMod5}>();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_encode_srca()
{
    return TT_OP_MOVA2D(0 /*dest_32b_lo*/, 8 /*src*/, 5 /*addr_mode*/, 2 /*instr_mod*/, 64 /*dst*/);
}

extern "C" __attribute__((noinline, used)) void srca_runtime_rows(const std::uint32_t from_row, const std::uint32_t to_row)
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::SrcA, mv::Dst> {
        .from_row = from_row, .to_row = to_row, .number_of_rows = mv::rows::Eight, .address_modifier = AddressModifier::AddrMod2});
}

extern "C" __attribute__((noinline, used)) void reference_srca_runtime_rows(const std::uint32_t from_row, const std::uint32_t to_row)
{
    TT_MOVA2D(0 /*dest_32b_lo*/, from_row, 2 /*addr_mode*/, 2 /*instr_mod*/, to_row);
}

extern "C" __attribute__((noinline, used)) void srca_runtime_span(const std::uint32_t to_row)
{
    fpu::MatrixUnit.transfer(mv::Span<mv::SrcA, mv::Dst> {
        .from_row               = 0,
        .to_row                 = to_row,
        .rows                   = mv::rows::Face,
        .address_modifier       = AddressModifier::AddrMod0,
        .final_address_modifier = AddressModifier::AddrMod3});
}

extern "C" __attribute__((noinline, used)) void reference_srca_runtime_span(const std::uint32_t to_row)
{
    TT_MOVA2D(0 /*dest_32b_lo*/, 0 /*src*/, 0 /*addr_mode*/, 2 /*instr_mod*/, to_row);
    TT_MOVA2D(0 /*dest_32b_lo*/, 8 /*src*/, 3 /*addr_mode*/, 2 /*instr_mod*/, to_row + 8);
}

extern "C" __attribute__((noinline, used)) std::uint32_t encode_srca_experimental()
{
    return fpu::experimental::transfer_operation<mv::Transfer<mv::SrcA, mv::Dst> {
        .from_row = 8, .to_row = 4, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod3}>();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_encode_srca_experimental()
{
    return TT_OP_MOVA2D(0 /*dest_32b_lo*/, 8 /*src*/, 3 /*addr_mode*/, 0 /*instr_mod*/, 4 /*dst*/);
}

extern "C" __attribute__((noinline, used)) void srca_experimental_runtime_rows(const std::uint32_t to_row)
{
    fpu::experimental::transfer(
        mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 8, .to_row = to_row, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod7});
}

extern "C" __attribute__((noinline, used)) void reference_srca_experimental_runtime_rows(const std::uint32_t to_row)
{
    TT_MOVA2D(0 /*dest_32b_lo*/, 8 /*src*/, 7 /*addr_mode*/, 0 /*instr_mod*/, to_row);
}

//--- asserts.cpp
#include "common.h"

// Invalid runtime descriptors must trap before the instruction is issued;
// valid boundaries must not trap.

extern "C" __attribute__((noinline, used)) void srca_one_row_even_modifier_valid()
{
    fpu::MatrixUnit.transfer(
        mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 47, .to_row = 1023, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod6});
}

// ASSERT-LABEL: <srca_one_row_even_modifier_valid>:
// ASSERT-NOT: ebreak
// ASSERT: ret

// A one-row MOVA2D moves SrcA rows 16-31 and 48-63 as zeros.
extern "C" __attribute__((noinline, used)) void srca_one_row_zeroed_row_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 16, .to_row = 0, .number_of_rows = mv::rows::One});
}

// ASSERT-LABEL: <srca_one_row_zeroed_row_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

// A stepped Dst row wraps to ten bits, so a span may cross a counter-relative row 0.
extern "C" __attribute__((noinline, used)) void srca_span_crossing_counter_valid()
{
    fpu::MatrixUnit.transfer(mv::Span<mv::SrcA, mv::Dst> {.from_row = 0, .to_row = mv::relative_row(-8), .rows = mv::rows::Face});
}

// ASSERT-LABEL: <srca_span_crossing_counter_valid>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void srca_one_row_odd_modifier_invalid()
{
    fpu::MatrixUnit.transfer(
        mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 0, .to_row = 0, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod7});
}

// ASSERT-LABEL: <srca_one_row_odd_modifier_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srca_four_rows_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 0, .to_row = 0, .number_of_rows = mv::rows::Four});
}

// ASSERT-LABEL: <srca_four_rows_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srca_source_row_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 64, .to_row = 0, .number_of_rows = mv::rows::Eight});
}

// ASSERT-LABEL: <srca_source_row_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srca_destination_row_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 0, .to_row = 1024, .number_of_rows = mv::rows::Eight});
}

// ASSERT-LABEL: <srca_destination_row_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srca_single_row_span_even_final_valid()
{
    fpu::MatrixUnit.transfer(mv::Span<mv::SrcA, mv::Dst> {
        .from_row = 0, .to_row = 0, .rows = {2}, .address_modifier = AddressModifier::AddrMod0, .final_address_modifier = AddressModifier::AddrMod2});
}

// ASSERT-LABEL: <srca_single_row_span_even_final_valid>:
// ASSERT-NOT: ebreak
// ASSERT: ret

// The last instruction of a one-row span is a one-row MOVA2D, so its final address modifier must be even too.
extern "C" __attribute__((noinline, used)) void srca_single_row_span_odd_final_invalid()
{
    fpu::MatrixUnit.transfer(mv::Span<mv::SrcA, mv::Dst> {
        .from_row = 0, .to_row = 0, .rows = {2}, .address_modifier = AddressModifier::AddrMod0, .final_address_modifier = AddressModifier::AddrMod3});
}

// ASSERT-LABEL: <srca_single_row_span_odd_final_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

// The first instruction of a one-row span is a one-row MOVA2D too, so an odd address modifier is rejected there as well.
extern "C" __attribute__((noinline, used)) void srca_single_row_span_odd_first_invalid()
{
    fpu::MatrixUnit.transfer(mv::Span<mv::SrcA, mv::Dst> {
        .from_row = 0, .to_row = 0, .rows = {2}, .address_modifier = AddressModifier::AddrMod1, .final_address_modifier = AddressModifier::AddrMod0});
}

// ASSERT-LABEL: <srca_single_row_span_odd_first_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srca_span_last_source_row_valid()
{
    fpu::MatrixUnit.transfer(mv::Span<mv::SrcA, mv::Dst> {.from_row = mv::face(2), .to_row = 0, .rows = mv::rows::faces(2)});
}

// ASSERT-LABEL: <srca_span_last_source_row_valid>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void srca_span_past_srca_invalid()
{
    fpu::MatrixUnit.transfer(mv::Span<mv::SrcA, mv::Dst> {.from_row = mv::face(2).row(8), .to_row = 0, .rows = mv::rows::faces(2)});
}

// ASSERT-LABEL: <srca_span_past_srca_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srca_experimental_odd_modifier_valid()
{
    fpu::experimental::transfer(
        mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 63, .to_row = 1023, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod7});
}

// ASSERT-LABEL: <srca_experimental_odd_modifier_valid>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void srca_experimental_four_rows_invalid()
{
    fpu::experimental::transfer(
        mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 0, .to_row = 0, .number_of_rows = mv::rows::Four, .address_modifier = AddressModifier::AddrMod1});
}

// ASSERT-LABEL: <srca_experimental_four_rows_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srca_experimental_source_row_invalid()
{
    fpu::experimental::transfer(
        mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 64, .to_row = 0, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod1});
}

// ASSERT-LABEL: <srca_experimental_source_row_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak
