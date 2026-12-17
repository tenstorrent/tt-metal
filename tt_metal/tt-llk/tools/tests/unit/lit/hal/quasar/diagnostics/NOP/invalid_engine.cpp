// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_unpack_thread}
// RUN: %split-file %s %t
// RUN: not %{diagnose} %t/unpacker2-op.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ENGINE
// RUN: not %{diagnose} %t/unpacker2-call.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ENGINE
// RUN: not %{diagnose} %t/out-of-range-op.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ENGINE

// INVALID_ENGINE: error: static assertion failed: UNPACR_NOP engine must be Unpacker0 or Unpacker1
// clang-format on

//--- unpacker2-op.cpp
#include "hal/nop.h"

constexpr auto operation = hal::nop::operation::unpacker<hal::unpack::Engine::Unpacker2>();

//--- unpacker2-call.cpp
#include "hal/nop.h"

void test()
{
    hal::nop::unpacker<hal::unpack::Engine::Unpacker2>();
}

//--- out-of-range-op.cpp
#include "hal/nop.h"

constexpr auto operation = hal::nop::operation::unpacker<static_cast<hal::unpack::Engine>(3)>();
