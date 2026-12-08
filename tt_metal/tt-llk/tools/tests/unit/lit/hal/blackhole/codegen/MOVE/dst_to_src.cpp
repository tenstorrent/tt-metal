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

// MOVD2A and MOVD2B: Dst rows to SrcA or SrcB rows.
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

// Objdump prints MOVD2A and MOVD2B as dest_32b_lo,src,addr_mode,instr_mod,dst, where src is the
// SrcA or SrcB row and dst the Dst row; instr_mod 2 moves four rows.
extern "C" __attribute__((noinline, used)) void dst_transfers()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::Dst, mv::SrcA> {
        .from_row = 1023, .to_row = 63, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod7, .source_32bit_low = true}>();
    fpu::MatrixUnit.transfer<mv::Transfer<mv::Dst, mv::SrcA> {
        .from_row = 32, .to_row = 4, .number_of_rows = mv::rows::Four, .address_modifier = AddressModifier::AddrMod1}>();
    fpu::MatrixUnit.transfer<mv::Transfer<mv::Dst, mv::SrcB> {.from_row = mv::face(1), .to_row = mv::face(2), .number_of_rows = mv::rows::Four}>();
    fpu::MatrixUnit.transfer<mv::Transfer<mv::Dst, mv::SrcB> {
        .from_row = mv::face(1).row(3), .to_row = 9, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod2}>();
}

// CHECK-LABEL: <dst_transfers>:
// CHECK-NEXT: ttmovd2a 1,63,7,0,1023{{$}}
// CHECK-NEXT: ttmovd2a 0,4,1,2,32{{$}}
// CHECK-NEXT: ttmovd2b 0,32,0,2,16{{$}}
// CHECK-NEXT: ttmovd2b 0,9,2,0,19{{$}}
// CHECK-NEXT: ret

extern "C" __attribute__((noinline, used)) void dst_to_srca_face_span()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::Dst, mv::SrcA> {
        .from_row = mv::face(3), .to_row = 0, .rows = mv::rows::Face, .final_address_modifier = AddressModifier::AddrMod3}>();
}

// CHECK-LABEL: <dst_to_srca_face_span>:
// CHECK-NEXT: ttmovd2a 0,0,0,2,48{{$}}
// CHECK-NEXT: ttmovd2a 0,4,0,2,52{{$}}
// CHECK-NEXT: ttmovd2a 0,8,0,2,56{{$}}
// CHECK-NEXT: ttmovd2a 0,12,3,2,60{{$}}
// CHECK-NEXT: ret

extern "C" __attribute__((noinline, used)) void dst_to_srca_single_row_span()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::Dst, mv::SrcA> {.from_row = 100, .to_row = 10, .rows = {2}}>();
}

// CHECK-LABEL: <dst_to_srca_single_row_span>:
// CHECK-NEXT: ttmovd2a 0,10,0,0,100{{$}}
// CHECK-NEXT: ttmovd2a 0,11,0,0,101{{$}}
// CHECK-NEXT: ret

// Four faces fill SrcB with the 16-instruction maximum.
extern "C" __attribute__((noinline, used)) void dst_to_srcb_four_face_span()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::Dst, mv::SrcB> {
        .from_row = mv::face(4), .to_row = 0, .rows = mv::rows::faces(4), .address_modifier = AddressModifier::AddrMod4}>();
}

// CHECK-LABEL: <dst_to_srcb_four_face_span>:
// CHECK-NEXT: ttmovd2b 0,0,4,2,64{{$}}
// CHECK-NEXT: ttmovd2b 0,4,4,2,68{{$}}
// CHECK-NEXT: ttmovd2b 0,8,4,2,72{{$}}
// CHECK-NEXT: ttmovd2b 0,12,4,2,76{{$}}
// CHECK-NEXT: ttmovd2b 0,16,4,2,80{{$}}
// CHECK-NEXT: ttmovd2b 0,20,4,2,84{{$}}
// CHECK-NEXT: ttmovd2b 0,24,4,2,88{{$}}
// CHECK-NEXT: ttmovd2b 0,28,4,2,92{{$}}
// CHECK-NEXT: ttmovd2b 0,32,4,2,96{{$}}
// CHECK-NEXT: ttmovd2b 0,36,4,2,100{{$}}
// CHECK-NEXT: ttmovd2b 0,40,4,2,104{{$}}
// CHECK-NEXT: ttmovd2b 0,44,4,2,108{{$}}
// CHECK-NEXT: ttmovd2b 0,48,4,2,112{{$}}
// CHECK-NEXT: ttmovd2b 0,52,4,2,116{{$}}
// CHECK-NEXT: ttmovd2b 0,56,4,2,120{{$}}
// CHECK-NEXT: ttmovd2b 0,60,4,2,124{{$}}
// CHECK-NEXT: ret

// A Dst row relative to the Dst counter.
extern "C" __attribute__((noinline, used)) void dst_counter_relative()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::Dst, mv::SrcB> {.from_row = mv::relative_row<511>(), .to_row = 0, .number_of_rows = mv::rows::Four}>();
}

// CHECK-LABEL: <dst_counter_relative>:
// CHECK-NEXT: ttmovd2b 0,0,0,2,511{{$}}
// CHECK-NEXT: ret

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) std::uint32_t encode_dst_to_srca()
{
    return fpu::MatrixUnit.operation()
        .transfer<mv::Transfer<mv::Dst, mv::SrcA> {
            .from_row = 200, .to_row = 8, .number_of_rows = mv::rows::Four, .address_modifier = AddressModifier::AddrMod2}>();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_encode_dst_to_srca()
{
    return TT_OP_MOVD2A(0 /*dest_32b_lo*/, 8 /*src*/, 2 /*addr_mode*/, 2 /*instr_mod*/, 200 /*dst*/);
}

extern "C" __attribute__((noinline, used)) void dst_to_srca_runtime_rows(const std::uint32_t from_row)
{
    fpu::MatrixUnit.transfer(
        mv::Transfer<mv::Dst, mv::SrcA> {.from_row = from_row, .to_row = 12, .number_of_rows = mv::rows::Four, .address_modifier = AddressModifier::AddrMod1});
}

extern "C" __attribute__((noinline, used)) void reference_dst_to_srca_runtime_rows(const std::uint32_t from_row)
{
    TT_MOVD2A(0 /*dest_32b_lo*/, 12 /*src*/, 1 /*addr_mode*/, 2 /*instr_mod*/, from_row);
}

extern "C" __attribute__((noinline, used)) void dst_to_srcb_runtime_rows(const std::uint32_t to_row)
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::Dst, mv::SrcB> {.from_row = 300, .to_row = to_row, .number_of_rows = mv::rows::One, .source_32bit_low = true});
}

extern "C" __attribute__((noinline, used)) void reference_dst_to_srcb_runtime_rows(const std::uint32_t to_row)
{
    TT_MOVD2B(1 /*dest_32b_lo*/, to_row, 0 /*addr_mode*/, 0 /*instr_mod*/, 300 /*dst*/);
}

extern "C" __attribute__((noinline, used)) void dst_to_srcb_runtime_span(const std::uint32_t from_row)
{
    fpu::MatrixUnit.transfer(mv::Span<mv::Dst, mv::SrcB> {
        .from_row = from_row, .to_row = 16, .rows = {8}, .address_modifier = AddressModifier::AddrMod1, .final_address_modifier = AddressModifier::AddrMod2});
}

extern "C" __attribute__((noinline, used)) void reference_dst_to_srcb_runtime_span(const std::uint32_t from_row)
{
    TT_MOVD2B(0 /*dest_32b_lo*/, 16 /*src*/, 1 /*addr_mode*/, 2 /*instr_mod*/, from_row);
    TT_MOVD2B(0 /*dest_32b_lo*/, 20 /*src*/, 2 /*addr_mode*/, 2 /*instr_mod*/, from_row + 4);
}

//--- asserts.cpp
#include "common.h"

// Invalid runtime descriptors must trap before the instruction is issued;
// valid boundaries must not trap.

extern "C" __attribute__((noinline, used)) void dst_to_srca_aligned_four_rows_valid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::Dst, mv::SrcA> {.from_row = 1020, .to_row = 60, .number_of_rows = mv::rows::Four});
}

// ASSERT-LABEL: <dst_to_srca_aligned_four_rows_valid>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void dst_to_srca_unaligned_four_rows_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::Dst, mv::SrcA> {.from_row = 0, .to_row = 2, .number_of_rows = mv::rows::Four});
}

// ASSERT-LABEL: <dst_to_srca_unaligned_four_rows_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void dst_to_srca_unaligned_one_row_valid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::Dst, mv::SrcA> {.from_row = 0, .to_row = 63, .number_of_rows = mv::rows::One});
}

// ASSERT-LABEL: <dst_to_srca_unaligned_one_row_valid>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void dst_to_srcb_unaligned_four_rows_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::Dst, mv::SrcB> {.from_row = 0, .to_row = 2, .number_of_rows = mv::rows::Four});
}

// ASSERT-LABEL: <dst_to_srcb_unaligned_four_rows_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void dst_to_srcb_eight_rows_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::Dst, mv::SrcB> {.from_row = 0, .to_row = 0, .number_of_rows = mv::rows::Eight});
}

// ASSERT-LABEL: <dst_to_srcb_eight_rows_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void dst_to_srcb_srcb_row_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::Dst, mv::SrcB> {.from_row = 0, .to_row = 64, .number_of_rows = mv::rows::One});
}

// ASSERT-LABEL: <dst_to_srcb_srcb_row_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void dst_to_srcb_dst_row_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::Dst, mv::SrcB> {.from_row = 1024, .to_row = 0, .number_of_rows = mv::rows::One});
}

// ASSERT-LABEL: <dst_to_srcb_dst_row_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void dst_to_srcb_span_past_srcb_invalid()
{
    fpu::MatrixUnit.transfer(mv::Span<mv::Dst, mv::SrcB> {.from_row = 0, .to_row = 4, .rows = mv::rows::faces(4)});
}

// ASSERT-LABEL: <dst_to_srcb_span_past_srcb_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak
