// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -c %t/compile_time.cpp -o %t/compile_time.o
// RUN: %{quasar_objdump} -d %t/compile_time.o | FileCheck %s
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump

// Compare each HAL function in codegen.cpp with its adjacent reference_
// function. Disable identical-code folding so both bodies are emitted
// independently.

//--- common.h
#pragma once

#include <cstdint>

#include "hal/nop.h"

namespace nop = hal::nop;

//--- compile_time.cpp
#include "common.h"

static_assert(nop::operation::thread() == TT_OP_NOP);
static_assert(nop::operation::scalar() == TT_OP_DMANOP);
static_assert(nop::operation::vector() == static_cast<std::uint32_t>(TT_OP_SFPNOP(0, 0, 0)));
static_assert(nop::operation::unpacker<hal::unpack::Engine::Unpacker0>() == TT_OP_UNPACR_NOP(0, 0, 0, 0, 0, 1));
static_assert(nop::operation::unpacker<hal::unpack::Engine::Unpacker1>() == TT_OP_UNPACR_NOP(1, 0, 0, 0, 0, 1));

extern "C" __attribute__((noinline, used)) void issue_every_nop()
{
    nop::thread();
    nop::scalar();
    nop::vector();
    nop::unpacker<hal::unpack::Engine::Unpacker0>();
    nop::unpacker<hal::unpack::Engine::Unpacker1>();
}

// CHECK-LABEL: <issue_every_nop>:
// CHECK-NEXT: ttnop{{$}}
// CHECK-NEXT: ttdmanop{{$}}
// CHECK-NEXT: sfpnop{{$}}
// CHECK-NEXT: ttunpacr_nop 0,0,0,0,0,1{{$}}
// CHECK-NEXT: ttunpacr_nop 1,0,0,0,0,1{{$}}
// CHECK-NEXT: ret

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void store_encoded_nops(std::uint32_t* words)
{
    words[0] = nop::operation::thread().word;
    words[1] = nop::operation::scalar().word;
    words[2] = nop::operation::vector().word;
    words[3] = nop::operation::unpacker<hal::unpack::Engine::Unpacker0>().word;
    words[4] = nop::operation::unpacker<hal::unpack::Engine::Unpacker1>().word;
}

extern "C" __attribute__((noinline, used)) void reference_store_encoded_nops(std::uint32_t* words)
{
    words[0] = TT_OP_NOP;
    words[1] = TT_OP_DMANOP;
    words[2] = static_cast<std::uint32_t>(TT_OP_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/));
    words[3] = TT_OP_UNPACR_NOP(0 /*Unpacker_Select*/, 0 /*Set_Dvalid*/, 0 /*Stall_Cntrl*/, 0 /*Bank_Clr_Ctrl*/, 0 /*Src_ClrVal_Ctrl*/, 1 /*Nop_type*/);
    words[4] = TT_OP_UNPACR_NOP(1 /*Unpacker_Select*/, 0 /*Set_Dvalid*/, 0 /*Stall_Cntrl*/, 0 /*Bank_Clr_Ctrl*/, 0 /*Src_ClrVal_Ctrl*/, 1 /*Nop_type*/);
}
