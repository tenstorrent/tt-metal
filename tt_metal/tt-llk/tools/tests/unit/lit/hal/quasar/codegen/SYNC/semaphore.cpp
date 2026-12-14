// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
// clang-format on

//--- common.h
#pragma once

#include <cstdint>

#include "hal/sync.h"

namespace hs = hal::sync;

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void tensix_all_banks_compile_time()
{
    // Bank 0 (0..7)
    (hs::semaphore<0> | hs::semaphore<3>).init(1u /*initial*/, 2u /*maximum*/);
    (hs::semaphore<0> | hs::semaphore<7>).post();
    hs::semaphore<1>.get();

    // Bank 1 (8..15)
    (hs::semaphore<8> | hs::semaphore<15>).init(0u /*initial*/, 15u /*maximum*/);
    (hs::semaphore<9> | hs::semaphore<10>).post();
    hs::semaphore<14>.get();

    // Bank 2 (16..23)
    (hs::semaphore<16> | hs::semaphore<20>).init(2u /*initial*/, 4u /*maximum*/);
    hs::semaphore<17>.post();
    (hs::semaphore<22> | hs::semaphore<23>).get();

    // Bank 3 (24..31)
    (hs::semaphore<24> | hs::semaphore<31>).init(3u /*initial*/, 7u /*maximum*/);
    (hs::semaphore<25> | hs::semaphore<28>).post();
    hs::semaphore<31>.get();
}

extern "C" __attribute__((noinline, used)) void reference_tensix_all_banks_compile_time()
{
    TTI_SEMINIT(2u, 1u, 0u /*bank*/, 0x01u | 0x08u);
    TTI_SEMPOST(0u /*bank*/, 0x01u | 0x80u);
    TTI_SEMGET(0u /*bank*/, 0x02u);

    TTI_SEMINIT(15u, 0u, 1u /*bank*/, 0x01u | 0x80u);
    TTI_SEMPOST(1u /*bank*/, 0x02u | 0x04u);
    TTI_SEMGET(1u /*bank*/, 0x40u);

    TTI_SEMINIT(4u, 2u, 2u /*bank*/, 0x01u | 0x10u);
    TTI_SEMPOST(2u /*bank*/, 0x02u);
    TTI_SEMGET(2u /*bank*/, 0x40u | 0x80u);

    TTI_SEMINIT(7u, 3u, 3u /*bank*/, 0x01u | 0x80u);
    TTI_SEMPOST(3u /*bank*/, 0x02u | 0x10u);
    TTI_SEMGET(3u /*bank*/, 0x80u);
}

extern "C" __attribute__((noinline, used)) void mmio_post_get_compile_time()
{
    hs::semaphore<0>.mmio().post();
    hs::semaphore<31>.mmio().get();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_post_get_compile_time()
{
    ckernel::pc_buf_base[ckernel::PC_BUF_SEMAPHORE_BASE + 0u]  = 0u;
    ckernel::pc_buf_base[ckernel::PC_BUF_SEMAPHORE_BASE + 31u] = 1u;
}

extern "C" __attribute__((noinline, used)) std::uint32_t read_mmio_semaphores()
{
    const std::uint32_t a = hs::semaphore<0>.mmio().read();
    const std::uint32_t b = hs::semaphore<31>.mmio().read();
    return a + b;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_read_mmio_semaphores()
{
    const std::uint32_t a = static_cast<std::uint8_t>(hal::detail::load_blocking(&ckernel::pc_buf_base[ckernel::PC_BUF_SEMAPHORE_BASE + 0u]));
    const std::uint32_t b = static_cast<std::uint8_t>(hal::detail::load_blocking(&ckernel::pc_buf_base[ckernel::PC_BUF_SEMAPHORE_BASE + 31u]));
    return a + b;
}

extern "C" __attribute__((noinline, used)) void issue_encoded_operations()
{
    TTI_INSN(((hs::semaphore<9> | hs::semaphore<12>).operation().init(2u /*initial*/, 4u /*maximum*/)));
    TTI_INSN(((hs::semaphore<18> | hs::semaphore<19>).operation().post()));
    TTI_INSN(hs::semaphore<30>.operation().get());
}

extern "C" __attribute__((noinline, used)) void reference_issue_encoded_operations()
{
    TTI_SEMINIT(4u, 2u, 1u /*bank*/, 0x02u | 0x10u);
    TTI_SEMPOST(2u /*bank*/, 0x04u | 0x08u);
    TTI_SEMGET(3u /*bank*/, 0x40u);
}

// Runtime initial/maximum values encode through the instruction buffer. The reference
// adds the maximum value (bits 23:20) separately to avoid an incidental GCC reassociation
// difference from the HAL body.
extern "C" __attribute__((noinline, used)) void runtime_init_values(const std::uint32_t initial, const std::uint32_t maximum)
{
    (hs::semaphore<9> | hs::semaphore<12>).init(initial, maximum);
}

extern "C" __attribute__((noinline, used)) void reference_runtime_init_values(const std::uint32_t initial, const std::uint32_t maximum)
{
    TT_INSN(TT_OP_SEMINIT(0u, initial, 1u /*bank*/, 0x02u | 0x10u) + (maximum << 20u));
}

//--- asserts.cpp
#include "common.h"

extern "C" void reject_init_above_max(const std::uint32_t initial)
{
    hs::semaphore<4>.init(initial, 4u /*maximum*/);
}

// ASSERT-LABEL: <reject_init_above_max>:
// ASSERT: ebreak

extern "C" void reject_max_overflow(const std::uint32_t maximum)
{
    hs::semaphore<4>.init(0u /*initial*/, maximum);
}

// ASSERT-LABEL: <reject_max_overflow>:
// ASSERT: ebreak

extern "C" void reject_init_overflow(const std::uint32_t initial, const std::uint32_t maximum)
{
    hs::semaphore<4>.init(initial, maximum);
}

// ASSERT-LABEL: <reject_init_overflow>:
// ASSERT: ebreak

extern "C" void accept_valid_init()
{
    hs::semaphore<31>.init(3u /*initial*/, 15u /*maximum*/);
}

// ASSERT-LABEL: <accept_valid_init>:
// ASSERT-NOT: ebreak
// ASSERT: ret
