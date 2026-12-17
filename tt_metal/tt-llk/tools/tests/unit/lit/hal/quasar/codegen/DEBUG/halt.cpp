// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/compile_time.cpp -o %t/compile_time.o
// RUN: %{quasar_objdump} -d %t/compile_time.o | FileCheck %s
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// clang-format on

// Compare each HAL function in codegen.cpp with its adjacent reference_
// function. Disable identical-code folding so both bodies are emitted
// independently.

//--- common.h
#pragma once

#include <cstdint>

#include "hal/debug.h"

namespace debug = hal::debug;

//--- compile_time.cpp
#include "common.h"

static_assert(debug::operation::halt() == TT_OP_HALT);
static_assert(static_cast<std::uint32_t>(debug::operation::halt()) == (0x23u << 24));

extern "C" __attribute__((noinline, used)) void issue_halt()
{
    debug::halt();
}

// CHECK-LABEL: <issue_halt>:
// CHECK-NEXT: tthalt{{$}}
// CHECK-NEXT: ret

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void emit_halt()
{
    debug::halt();
}

extern "C" __attribute__((noinline, used)) void reference_emit_halt()
{
    TTI_HALT;
}

extern "C" __attribute__((noinline, used)) void run_encoded_halt()
{
    hal::run(debug::operation::halt());
}

extern "C" __attribute__((noinline, used)) void reference_run_encoded_halt()
{
    TTI_HALT;
}

extern "C" __attribute__((noinline, used)) void store_encoded_halt(std::uint32_t *words)
{
    words[0] = debug::operation::halt().word;
}

extern "C" __attribute__((noinline, used)) void reference_store_encoded_halt(std::uint32_t *words)
{
    words[0] = TT_OP_HALT;
}
