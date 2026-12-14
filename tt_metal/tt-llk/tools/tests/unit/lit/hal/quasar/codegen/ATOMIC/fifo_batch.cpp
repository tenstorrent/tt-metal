// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/release.cpp -o %t/release.o
// RUN: %{quasar_objdump} -drz %t/release.o > %t/release.dump
// RUN: %{quasar_compare_codegen} %t/release.dump
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
// clang-format on

//--- common.h
#pragma once

#include <cstdint>

#include "hal/atomic.h"

namespace ha = hal::atomic;

//--- release.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void batch_compile_time()
{
    ha::fifo<4>(hal::gpr<1>()).pop(hal::gpr<2>(), 1u);
    ha::fifo<4>(hal::gpr<1>()).push(hal::gpr<3>(), 2u);
    ha::fifo<14>(hal::gpr<63>()).pop(hal::gpr<62>(), 14u);
    ha::fifo<14>(hal::gpr<63>()).push(hal::gpr<61>(), 14u);
}

extern "C" __attribute__((noinline, used)) void reference_batch_compile_time()
{
    TTI_ATINCGETPTR(0, 1, 5, 0, 2, 1);
    TTI_ATINCGETPTR(0, 2, 5, 1, 3, 1);
    TTI_ATINCGETPTR(0, 14, 15, 0, 62, 63);
    TTI_ATINCGETPTR(0, 14, 15, 1, 61, 63);
}

extern "C" __attribute__((noinline, used)) void batch_runtime(const std::uint8_t inc)
{
    ha::fifo<6>(hal::gpr<4>()).pop(hal::gpr<5>(), inc);
    ha::fifo<6>(hal::gpr<4>()).push(hal::gpr<6>(), inc);
}

extern "C" __attribute__((noinline, used)) void reference_batch_runtime(const std::uint8_t inc)
{
    TT_ATINCGETPTR(0, static_cast<std::uint32_t>(inc) & 0xfu, 7, 0, 5, 4);
    TT_ATINCGETPTR(0, static_cast<std::uint32_t>(inc) & 0xfu, 7, 1, 6, 4);
}

//--- asserts.cpp
#include "common.h"

extern "C" void single_slot_no_batch_check()
{
    ha::fifo<4>(hal::gpr<1>()).pop(hal::gpr<2>());
    ha::fifo<4>(hal::gpr<1>()).push(hal::gpr<3>());
}

// ASSERT-LABEL: <single_slot_no_batch_check>:
// ASSERT-NOT: csrr
// ASSERT-NOT: fence
// ASSERT-NOT: ebreak
// ASSERT: ttatincgetptr
// ASSERT: ttatincgetptr
// ASSERT: ret

extern "C" void batch_pop_checks_before_issue()
{
    ha::fifo<4>(hal::gpr<1>()).pop(hal::gpr<2>(), 2u);
}

// ASSERT-LABEL: <batch_pop_checks_before_issue>:
// ASSERT: lui {{.*}}0x810
// ASSERT: fence
// ASSERT: csrr {{.*}}0xbc1
// ASSERT: lui {{.*}}0x80d
// ASSERT: lw {{.*}}4(
// ASSERT: fence
// ASSERT-DAG: ebreak
// ASSERT-DAG: ttatincgetptr 0,2,5,0,2,1

extern "C" void batch_push_checks_before_issue()
{
    ha::fifo<4>(hal::gpr<3>()).push(hal::gpr<4>(), 1u);
}

// ASSERT-LABEL: <batch_push_checks_before_issue>:
// ASSERT: lui {{.*}}0x810
// ASSERT: fence
// ASSERT: csrr {{.*}}0xbc1
// ASSERT: lui {{.*}}0x80d
// ASSERT: lw {{.*}}12(
// ASSERT: fence
// ASSERT-DAG: ebreak
// ASSERT-DAG: ttatincgetptr 0,1,5,1,4,3

extern "C" void batch_runtime_checks_and_issues(const std::uint8_t inc)
{
    ha::fifo<6>(hal::gpr<4>()).pop(hal::gpr<5>(), inc);
}

// ASSERT-LABEL: <batch_runtime_checks_and_issues>:
// ASSERT: lui {{.*}}0x810
// ASSERT: fence
// ASSERT: csrr {{.*}}0xbc1
// ASSERT: lui {{.*}}0x80d
// ASSERT: lw {{.*}}16(
// ASSERT: fence
// ASSERT: ebreak
