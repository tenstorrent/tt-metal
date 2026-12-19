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

// MOVB2A: SrcB rows to SrcA rows.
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

// Objdump prints MOVB2A as srca,addr_mode,instr_mod,srcb; instr_mod 2 moves four rows.
extern "C" __attribute__((noinline, used)) void srcb_to_srca_transfers()
{
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcB, mv::SrcA> {
        .from_row = 5, .to_row = 63, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod7}>();
    fpu::MatrixUnit.transfer<mv::Transfer<mv::SrcB, mv::SrcA> {
        .from_row = mv::face(1), .to_row = 4, .number_of_rows = mv::rows::Four, .address_modifier = AddressModifier::AddrMod1}>();
}

// CHECK-LABEL: <srcb_to_srca_transfers>:
// CHECK-NEXT: ttmovb2a 63,7,0,5{{$}}
// CHECK-NEXT: ttmovb2a 4,1,2,16{{$}}
// CHECK-NEXT: ret

extern "C" __attribute__((noinline, used)) void srcb_to_srca_eight_row_span()
{
    fpu::MatrixUnit.transfer<mv::Span<mv::SrcB, mv::SrcA> {
        .from_row = mv::face(1).row(4), .to_row = 0, .rows = mv::rows::Eight, .final_address_modifier = AddressModifier::AddrMod3}>();
}

// CHECK-LABEL: <srcb_to_srca_eight_row_span>:
// CHECK-NEXT: ttmovb2a 0,0,2,20{{$}}
// CHECK-NEXT: ttmovb2a 4,3,2,24{{$}}
// CHECK-NEXT: ret

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) std::uint32_t encode_srcb_to_srca()
{
    return fpu::MatrixUnit.operation()
        .transfer<mv::Transfer<mv::SrcB, mv::SrcA> {
            .from_row = 12, .to_row = 8, .number_of_rows = mv::rows::Four, .address_modifier = AddressModifier::AddrMod6}>();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_encode_srcb_to_srca()
{
    return TT_OP_MOVB2A(8 /*srca*/, 6 /*addr_mode*/, 2 /*instr_mod*/, 12 /*srcb*/);
}

extern "C" __attribute__((noinline, used)) void srcb_to_srca_runtime_rows(const std::uint32_t from_row)
{
    fpu::MatrixUnit.transfer(
        mv::Transfer<mv::SrcB, mv::SrcA> {.from_row = from_row, .to_row = 33, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod1});
}

extern "C" __attribute__((noinline, used)) void reference_srcb_to_srca_runtime_rows(const std::uint32_t from_row)
{
    TT_MOVB2A(33 /*srca*/, 1 /*addr_mode*/, 0 /*instr_mod*/, from_row);
}

extern "C" __attribute__((noinline, used)) void srcb_to_srca_runtime_span(const std::uint32_t from_row)
{
    fpu::MatrixUnit.transfer(mv::Span<mv::SrcB, mv::SrcA> {.from_row = from_row, .to_row = 0, .rows = mv::rows::Eight});
}

extern "C" __attribute__((noinline, used)) void reference_srcb_to_srca_runtime_span(const std::uint32_t from_row)
{
    TT_MOVB2A(0 /*srca*/, 0 /*addr_mode*/, 2 /*instr_mod*/, from_row);
    TT_MOVB2A(4 /*srca*/, 0 /*addr_mode*/, 2 /*instr_mod*/, from_row + 4);
}

//--- asserts.cpp
#include "common.h"

// Invalid runtime descriptors must trap before the instruction is issued;
// valid boundaries must not trap.

extern "C" __attribute__((noinline, used)) void srcb_to_srca_four_rows_valid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::SrcB, mv::SrcA> {.from_row = 2, .to_row = 60, .number_of_rows = mv::rows::Four});
}

// ASSERT-LABEL: <srcb_to_srca_four_rows_valid>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void srcb_to_srca_unaligned_four_rows_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::SrcB, mv::SrcA> {.from_row = 0, .to_row = 6, .number_of_rows = mv::rows::Four});
}

// ASSERT-LABEL: <srcb_to_srca_unaligned_four_rows_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srcb_to_srca_srcb_row_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::SrcB, mv::SrcA> {.from_row = 64, .to_row = 0, .number_of_rows = mv::rows::One});
}

// ASSERT-LABEL: <srcb_to_srca_srcb_row_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void srcb_to_srca_eight_rows_invalid()
{
    fpu::MatrixUnit.transfer(mv::Transfer<mv::SrcB, mv::SrcA> {.from_row = 0, .to_row = 0, .number_of_rows = mv::rows::Eight});
}

// ASSERT-LABEL: <srcb_to_srca_eight_rows_invalid>:
// ASSERT-NOT: {{[[:space:]]tt}}
// ASSERT: ebreak
