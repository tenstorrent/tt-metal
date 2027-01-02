// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
// clang-format on

//--- common.h
#pragma once

#include <cstdint>

#include "hal/atomic.h"

namespace ha = hal::atomic;

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void set_address_compile_time()
{
    ha::set_address(hal::gpr<0>(), 0x0u);
    ha::set_address(hal::gpr<4>(), 0x10020u);
    ha::set_address(hal::gpr<63>(), L1_SIZE_IN_BYTES - 16u);
    ha::counter<16>(hal::gpr<5>()).set_address(0x200040u);
    ha::fifo_slots<16>(hal::gpr<6>()).set_address(0x300080u);
    ha::lock(hal::gpr<7>()).set_address(0x3ffff0u);
}

extern "C" __attribute__((noinline, used)) void reference_set_address_compile_time()
{
    TTI_SETGPR(0, 0x0000u, 0, 0);
    TTI_SETGPR(0, 0x0000u, 0, 1);
    TTI_SETGPR(0, 0x1002u, 0, 8);
    TTI_SETGPR(0, 0x0000u, 0, 9);
    TTI_SETGPR(0, 0xffffu, 0, 126);
    TTI_SETGPR(0, 0x0003u, 0, 127);
    TTI_SETGPR(0, 0x0004u, 0, 10);
    TTI_SETGPR(0, 0x0002u, 0, 11);
    TTI_SETGPR(0, 0x0008u, 0, 12);
    TTI_SETGPR(0, 0x0003u, 0, 13);
    TTI_SETGPR(0, 0xffffu, 0, 14);
    TTI_SETGPR(0, 0x0003u, 0, 15);
}

extern "C" __attribute__((noinline, used)) void set_address_runtime(const std::uint32_t addr)
{
    const auto counter = ha::counter<8>(hal::gpr<2>(), ha::word<1>);
    counter.set_address(addr);
    counter.fetch_add(hal::gpr<6>());
}

extern "C" __attribute__((noinline, used)) void reference_set_address_runtime(const std::uint32_t addr)
{
    const std::uint32_t line = addr >> 4u;
    TT_SETGPR(0, line & 0xffffu, 0, 4);
    TT_SETGPR(0, line >> 16u, 0, 5);
    TTI_ATINCGET(7, 1, 6, 2);
}

extern "C" __attribute__((noinline, used)) void counter_ops()
{
    ha::counter<1>(hal::gpr<0>()).fetch_add(hal::gpr<1>());
    ha::counter<16>(hal::gpr<4>(), ha::word<2>).fetch_add(hal::gpr<17>());
    ha::counter<32>(hal::gpr<63>(), ha::word<3>).fetch_add(hal::gpr<62>());
}

extern "C" __attribute__((noinline, used)) void reference_counter_ops()
{
    TTI_ATINCGET(0, 0, 1, 0);
    TTI_ATINCGET(15, 2, 17, 4);
    TTI_ATINCGET(31, 3, 62, 63);
}

extern "C" __attribute__((noinline, used)) void fifo_capacity_sweep()
{
    ha::fifo_slots<1>(hal::gpr<1>()).pop(hal::gpr<2>());
    ha::fifo_slots<2>(hal::gpr<1>()).push(hal::gpr<3>());
    ha::fifo_slots<4>(hal::gpr<1>()).pop_batch<4>(hal::gpr<4>());
    ha::fifo_slots<8>(hal::gpr<1>()).push_batch<2>(hal::gpr<5>());
    ha::fifo_slots<16>(hal::gpr<1>()).pop(hal::gpr<6>());
    ha::fifo_slots<32>(hal::gpr<1>()).push_batch<8>(hal::gpr<7>());
    ha::fifo_slots<64>(hal::gpr<1>()).pop_batch<16>(hal::gpr<8>());
    ha::fifo_slots<128>(hal::gpr<1>()).push_batch<128>(hal::gpr<9>());
    ha::fifo_slots<256>(hal::gpr<1>()).pop_batch<32>(hal::gpr<10>());
    ha::fifo_slots<512>(hal::gpr<1>()).push(hal::gpr<11>());
    ha::fifo_slots<1024>(hal::gpr<1>()).pop_batch<64>(hal::gpr<12>());
    ha::fifo_slots<2048>(hal::gpr<1>()).push_batch<256>(hal::gpr<13>());
    ha::fifo_slots<4096>(hal::gpr<1>()).pop_batch<1024>(hal::gpr<14>());
    ha::fifo_slots<8192>(hal::gpr<1>()).push_batch<4096>(hal::gpr<15>());
    ha::fifo_slots<16384>(hal::gpr<63>()).pop_batch<16384>(hal::gpr<62>());
    ha::fifo_slots<16384>(hal::gpr<63>()).push_batch<16384>(hal::gpr<61>());
}

extern "C" __attribute__((noinline, used)) void reference_fifo_capacity_sweep()
{
    TTI_ATINCGETPTR(0, 0, 1, 0, 2, 1);
    TTI_ATINCGETPTR(0, 0, 2, 1, 3, 1);
    TTI_ATINCGETPTR(0, 2, 3, 0, 4, 1);
    TTI_ATINCGETPTR(0, 1, 4, 1, 5, 1);
    TTI_ATINCGETPTR(0, 0, 5, 0, 6, 1);
    TTI_ATINCGETPTR(0, 3, 6, 1, 7, 1);
    TTI_ATINCGETPTR(0, 4, 7, 0, 8, 1);
    TTI_ATINCGETPTR(0, 7, 8, 1, 9, 1);
    TTI_ATINCGETPTR(0, 5, 9, 0, 10, 1);
    TTI_ATINCGETPTR(0, 0, 10, 1, 11, 1);
    TTI_ATINCGETPTR(0, 6, 11, 0, 12, 1);
    TTI_ATINCGETPTR(0, 8, 12, 1, 13, 1);
    TTI_ATINCGETPTR(0, 10, 13, 0, 14, 1);
    TTI_ATINCGETPTR(0, 12, 14, 1, 15, 1);
    TTI_ATINCGETPTR(0, 14, 15, 0, 62, 63);
    TTI_ATINCGETPTR(0, 14, 15, 1, 61, 63);
}

extern "C" __attribute__((noinline, used)) void fifo_wait()
{
    ha::fifo_slots<1>(hal::gpr<1>()).wait_while<ha::FifoState::Empty>(hal::gpr<2>());
    ha::fifo_slots<128>(hal::gpr<3>()).wait_while<ha::FifoState::Full>(hal::gpr<4>());
    ha::fifo_slots<16384>(hal::gpr<62>()).wait_while<ha::FifoState::Empty>(hal::gpr<63>());
    ha::fifo_slots<16384>(hal::gpr<63>()).wait_while<ha::FifoState::Full>(hal::gpr<62>());
}

extern "C" __attribute__((noinline, used)) void reference_fifo_wait()
{
    TTI_ATINCGETPTR(1, 0, 1, 0, 2, 1);
    TTI_ATINCGETPTR(1, 0, 8, 1, 4, 3);
    TTI_ATINCGETPTR(1, 0, 15, 0, 63, 62);
    TTI_ATINCGETPTR(1, 0, 15, 1, 62, 63);
}

extern "C" __attribute__((noinline, used)) void lock_ops(const std::uint8_t cmp, const std::uint8_t set)
{
    ha::lock(hal::gpr<1>()).acquire();
    ha::lock(hal::gpr<1>(), ha::word<3>).release();
    ha::lock(hal::gpr<63>(), ha::word<2>).compare_set(0u, 15u);
    ha::lock(hal::gpr<5>(), ha::word<1>).compare_set(15u, 7u);
    ha::lock(hal::gpr<4>(), ha::word<2>).compare_set(cmp, set);
}

extern "C" __attribute__((noinline, used)) void reference_lock_ops(const std::uint8_t cmp, const std::uint8_t set)
{
    TTI_ATCAS(1, 0, 0, 1);
    TTI_ATCAS(0, 1, 3, 1);
    TTI_ATCAS(15, 0, 2, 63);
    TTI_ATCAS(7, 15, 1, 5);
    TT_ATCAS(static_cast<std::uint32_t>(set) & 0xfu, static_cast<std::uint32_t>(cmp) & 0xfu, 2, 4);
}

extern "C" __attribute__((noinline, used)) void store_masked_ops()
{
    ha::store_masked<0x00>(hal::gpr<0>(), hal::gpr<0>());
    ha::store_masked<0x5a>(hal::gpr<5>(), hal::gpr<8>());
    ha::store_masked<0xff>(hal::gpr<63>(), hal::gpr<60>());
}

extern "C" __attribute__((noinline, used)) void reference_store_masked_ops()
{
    TTI_ATSWAP(0x00u, 0, 0);
    TTI_ATSWAP(0x5au, 8, 5);
    TTI_ATSWAP(0xffu, 60, 63);
}

extern "C" __attribute__((noinline, used)) void issue_encoded_operations()
{
    hal::run(ha::counter<12>(hal::gpr<2>(), ha::word<1>).operation().fetch_add(hal::gpr<3>()));
    hal::run(ha::fifo_slots<64>(hal::gpr<4>()).operation().pop_batch<4>(hal::gpr<5>()));
    hal::run(ha::fifo_slots<64>(hal::gpr<4>()).operation().push_batch<8>(hal::gpr<6>()));
    hal::run(ha::fifo_slots<16384>(hal::gpr<4>()).operation().wait_while<ha::FifoState::Full>(hal::gpr<7>()));
    hal::run(ha::lock(hal::gpr<8>(), ha::word<2>).operation().acquire());
    hal::run(ha::lock(hal::gpr<8>(), ha::word<2>).operation().release());
    hal::run(ha::lock(hal::gpr<8>(), ha::word<3>).operation().compare_set(4u, 9u));
    hal::run(ha::operation::store_masked<0x3c>(hal::gpr<9>(), hal::gpr<16>()));
}

extern "C" __attribute__((noinline, used)) void reference_issue_encoded_operations()
{
    TTI_ATINCGET(11, 1, 3, 2);
    TTI_ATINCGETPTR(0, 2, 7, 0, 5, 4);
    TTI_ATINCGETPTR(0, 3, 7, 1, 6, 4);
    TTI_ATINCGETPTR(1, 0, 15, 1, 7, 4);
    TTI_ATCAS(1, 0, 2, 8);
    TTI_ATCAS(0, 1, 2, 8);
    TTI_ATCAS(9, 4, 3, 8);
    TTI_ATSWAP(0x3cu, 16, 9);
}

//--- asserts.cpp
#include "common.h"

extern "C" void reject_set_address(const std::uint32_t addr)
{
    ha::set_address(hal::gpr<1>(), addr);
}

// ASSERT-LABEL: <reject_set_address>:
// ASSERT: ebreak

extern "C" void reject_lock_compare_set(const std::uint8_t cmp, const std::uint8_t set)
{
    ha::lock(hal::gpr<1>()).compare_set(cmp, set);
}

// ASSERT-LABEL: <reject_lock_compare_set>:
// ASSERT: ebreak

extern "C" void accept_valid_boundaries()
{
    ha::set_address(hal::gpr<0>(), 0x0u);
    ha::set_address(hal::gpr<63>(), L1_SIZE_IN_BYTES - 16u);
    ha::counter<1>(hal::gpr<0>()).fetch_add(hal::gpr<1>());
    ha::counter<32>(hal::gpr<63>(), ha::word<3>).fetch_add(hal::gpr<62>());
    ha::fifo_slots<1>(hal::gpr<1>()).pop(hal::gpr<2>());
    ha::fifo_slots<16384>(hal::gpr<1>()).push(hal::gpr<3>());
    ha::fifo_slots<16384>(hal::gpr<1>()).wait_while<ha::FifoState::Empty>(hal::gpr<4>());
    ha::fifo_slots<16384>(hal::gpr<1>()).wait_while<ha::FifoState::Full>(hal::gpr<5>());
    ha::lock(hal::gpr<6>()).acquire();
    ha::lock(hal::gpr<6>(), ha::word<3>).release();
    ha::lock(hal::gpr<6>(), ha::word<2>).compare_set(0u, 15u);
    ha::store_masked<0x00>(hal::gpr<7>(), hal::gpr<0>());
    ha::store_masked<0xff>(hal::gpr<63>(), hal::gpr<60>());
}

// ASSERT-LABEL: <accept_valid_boundaries>:
// ASSERT-NOT: ebreak
// ASSERT: ret
