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
    ha::fifo_slots<16>(hal::gpr<1>()).pop_batch<2>(hal::gpr<2>());
    ha::fifo_slots<16>(hal::gpr<1>()).push_batch<4>(hal::gpr<3>());
    ha::fifo_slots<16384>(hal::gpr<63>()).pop_batch<16384>(hal::gpr<62>());
    ha::fifo_slots<16384>(hal::gpr<63>()).push_batch<16384>(hal::gpr<61>());
}

extern "C" __attribute__((noinline, used)) void reference_batch_compile_time()
{
    TTI_ATINCGETPTR(0, 1, 5, 0, 2, 1);
    TTI_ATINCGETPTR(0, 2, 5, 1, 3, 1);
    TTI_ATINCGETPTR(0, 14, 15, 0, 62, 63);
    TTI_ATINCGETPTR(0, 14, 15, 1, 61, 63);
}

//--- asserts.cpp
#include "common.h"

extern "C" void single_slot_no_batch_check()
{
    ha::fifo_slots<16>(hal::gpr<1>()).pop(hal::gpr<2>());
    ha::fifo_slots<16>(hal::gpr<1>()).push(hal::gpr<3>());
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
    ha::fifo_slots<16>(hal::gpr<1>()).pop_batch<4>(hal::gpr<2>());
}

// ASSERT-LABEL: <batch_pop_checks_before_issue>:
// ASSERT: lui {{.*}}0x810
// ASSERT: fence
// ASSERT: csrr {{.*}}0xbc1
// ASSERT: lui {{.*}}0x80d
// ASSERT: lw {{.*}}4(
// ASSERT: fence
// Both counters must fit the 5-bit pointer mask (16 slots plus a wrap bit).
// ASSERT-DAG: lw {{.*}}0(
// ASSERT-DAG: lw {{.*}}4(
// ASSERT-DAG: {{(li|andi)}} {{.*}},31
// ASSERT-DAG: ebreak
// ASSERT-DAG: ttatincgetptr 0,2,5,0,2,1

extern "C" void batch_push_checks_before_issue()
{
    ha::fifo_slots<16>(hal::gpr<3>()).push_batch<2>(hal::gpr<4>());
}

// ASSERT-LABEL: <batch_push_checks_before_issue>:
// ASSERT: lui {{.*}}0x810
// ASSERT: fence
// ASSERT: csrr {{.*}}0xbc1
// ASSERT: lui {{.*}}0x80d
// ASSERT: lw {{.*}}12(
// ASSERT: fence
// ASSERT-DAG: lw {{.*}}0(
// ASSERT-DAG: lw {{.*}}4(
// ASSERT-DAG: {{(li|andi)}} {{.*}},31
// ASSERT-DAG: ebreak
// ASSERT-DAG: ttatincgetptr 0,1,5,1,4,3

extern "C" void encoded_batches_do_not_read_counters()
{
    const auto ops = ha::fifo_slots<64>(hal::gpr<4>()).operation();
    hal::run(ops.pop_batch<4>(hal::gpr<5>()));
    hal::run(ops.push_batch<8>(hal::gpr<6>()));
}

// ASSERT-LABEL: <encoded_batches_do_not_read_counters>:
// ASSERT-NOT: csrr
// ASSERT-NOT: fence
// ASSERT-NOT: ebreak
// ASSERT: ttatincgetptr 0,2,7,0,5,4
// ASSERT-NEXT: {{.*}}ttatincgetptr 0,3,7,1,6,4
// ASSERT-NEXT: {{.*}}ret
