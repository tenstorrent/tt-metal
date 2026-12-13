// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread}
// RUN: %split-file %s %t
// RUN: %{diagnose} %t/valid.cpp
// RUN: not %{diagnose} %t/mutex-acquire.cpp 2>&1 | FileCheck %s --check-prefix=MUTEX
// RUN: not %{diagnose} %t/mutex-release-operation.cpp 2>&1 | FileCheck %s --check-prefix=MUTEX

// Match an actual compiler error, not the echoed static_assert source text.
// MUTEX: error: static assertion failed: Quasar mutex index must be in [0, 5]
// clang-format on

//--- common.h
#pragma once

#include <cstdint>

#include "hal/sync.h"

namespace sync = hal::sync;

//--- valid.cpp
#include "common.h"

// Absolute instruction words, including boundary values.
static_assert(sync::mutex<0>.operation().acquire() == 0xa0000000u);
static_assert(sync::mutex<5>.operation().acquire() == 0xa0000005u);
static_assert(sync::mutex<3>.operation().release() == 0xa1000003u);

//--- mutex-acquire.cpp
#include "common.h"

void probe()
{
    sync::mutex<6>.acquire();
}

//--- mutex-release-operation.cpp
#include "common.h"

constexpr std::uint32_t operation = sync::mutex<6>.operation().release();
