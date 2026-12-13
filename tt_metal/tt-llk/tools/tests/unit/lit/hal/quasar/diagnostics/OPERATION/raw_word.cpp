// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread}
// RUN: %split-file %s %t
// RUN: not %{diagnose} %t/run-raw-word.cpp 2>&1 | FileCheck %s --check-prefix=RUN_RAW
// RUN: not %{diagnose} %t/construct-from-word.cpp 2>&1 | FileCheck %s --check-prefix=CONSTRUCT
// RUN: not %{diagnose} %t/table-of-words.cpp 2>&1 | FileCheck %s --check-prefix=TABLE
// RUN: not %{diagnose} -Werror=unused-result %t/discard.cpp 2>&1 | FileCheck %s --check-prefix=DISCARD

// RUN_RAW: error: could not convert '{{.*}}' from 'unsigned int' to 'hal::Operation'
// CONSTRUCT: error: 'constexpr hal::Operation::Operation(uint32_t)' is private within this context
// TABLE: error: could not convert '{{.*}}' from 'unsigned int' to 'const hal::Operation'
// DISCARD: error: ignoring returned value of type 'hal::Operation', declared with attribute 'nodiscard'
// clang-format on

//--- run-raw-word.cpp
#include "hal/utils/operation.h"

void test()
{
    hal::run(0x12345678u);
}

//--- construct-from-word.cpp
#include "hal/utils/operation.h"

constexpr hal::Operation operation {0x12345678u};

//--- table-of-words.cpp
#include "hal/utils/operation.h"

constexpr hal::Operation table[] = {0x12345678u};

//--- discard.cpp
#include "hal/utils/operation.h"

// The return type alone must diagnose a discarded instruction.
hal::Operation encode();

void test()
{
    encode();
}
