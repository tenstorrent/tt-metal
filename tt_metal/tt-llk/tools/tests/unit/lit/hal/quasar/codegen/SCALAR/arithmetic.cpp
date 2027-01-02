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

#include "hal/scalar.h"

namespace hs = hal::scalar;

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void binary_gpr_ops()
{
    hs::add(hal::gpr<3>(), hal::gpr<1>(), hal::gpr<2>());
    hs::subtract(hal::gpr<4>(), hal::gpr<5>(), hal::gpr<6>());
    hs::multiply_low_u16(hal::gpr<7>(), hal::gpr<8>(), hal::gpr<9>());
    hs::bit_and(hal::gpr<10>(), hal::gpr<11>(), hal::gpr<12>());
    hs::bit_or(hal::gpr<13>(), hal::gpr<14>(), hal::gpr<15>());
    hs::bit_xor(hal::gpr<16>(), hal::gpr<17>(), hal::gpr<18>());
    hs::shift_left(hal::gpr<19>(), hal::gpr<20>(), hal::gpr<21>());
    hs::shift_right(hal::gpr<22>(), hal::gpr<23>(), hal::gpr<24>());
    hs::compare<hs::Compare::GreaterThan>(hal::gpr<25>(), hal::gpr<26>(), hal::gpr<27>());
    hs::compare<hs::Compare::LessThan>(hal::gpr<28>(), hal::gpr<29>(), hal::gpr<30>());
    hs::compare<hs::Compare::Equal>(hal::gpr<31>(), hal::gpr<0>(), hal::gpr<63>());
}

extern "C" __attribute__((noinline, used)) void reference_binary_gpr_ops()
{
    TTI_ADDGPR(0, 3, 2, 1);
    TTI_SUBGPR(0, 4, 6, 5);
    TTI_MULGPR(0, 7, 9, 8);
    TTI_BITWOPGPR(0, 0, 10, 12, 11);
    TTI_BITWOPGPR(0, 1, 13, 15, 14);
    TTI_BITWOPGPR(0, 2, 16, 18, 17);
    TTI_SHIFTGPR(0, 0, 19, 21, 20);
    TTI_SHIFTGPR(0, 1, 22, 24, 23);
    TTI_CMPGPR(0, 0, 25, 27, 26);
    TTI_CMPGPR(0, 1, 28, 30, 29);
    TTI_CMPGPR(0, 2, 31, 63, 0);
}

extern "C" __attribute__((noinline, used)) void binary_const_immediate_ops()
{
    hs::add(hal::gpr<3>(), hal::gpr<1>(), hs::imm(63u));
    hs::subtract(hal::gpr<4>(), hal::gpr<5>(), hs::imm(1u));
    hs::multiply_low_u16(hal::gpr<7>(), hal::gpr<8>(), hs::imm(16u));
    hs::bit_and(hal::gpr<10>(), hal::gpr<11>(), hs::imm(0x1fu));
    hs::bit_or(hal::gpr<13>(), hal::gpr<14>(), hs::imm(0x20u));
    hs::bit_xor(hal::gpr<16>(), hal::gpr<17>(), hs::imm(0x3fu));
    hs::shift_left(hal::gpr<19>(), hal::gpr<20>(), hs::imm(31u));
    hs::shift_right(hal::gpr<22>(), hal::gpr<23>(), hs::imm(4u));
    hs::compare<hs::Compare::GreaterThan>(hal::gpr<25>(), hal::gpr<26>(), hs::imm(0u));
    hs::compare<hs::Compare::LessThan>(hal::gpr<28>(), hal::gpr<29>(), hs::imm(7u));
    hs::compare<hs::Compare::Equal>(hal::gpr<31>(), hal::gpr<0>(), hs::imm(63u));
}

extern "C" __attribute__((noinline, used)) void reference_binary_const_immediate_ops()
{
    TTI_ADDGPR(1, 3, 63, 1);
    TTI_SUBGPR(1, 4, 1, 5);
    TTI_MULGPR(1, 7, 16, 8);
    TTI_BITWOPGPR(1, 0, 10, 0x1f, 11);
    TTI_BITWOPGPR(1, 1, 13, 0x20, 14);
    TTI_BITWOPGPR(1, 2, 16, 0x3f, 17);
    TTI_SHIFTGPR(1, 0, 19, 31, 20);
    TTI_SHIFTGPR(1, 1, 22, 4, 23);
    TTI_CMPGPR(1, 0, 25, 0, 26);
    TTI_CMPGPR(1, 1, 28, 7, 29);
    TTI_CMPGPR(1, 2, 31, 63, 0);
}

extern "C" __attribute__((noinline, used)) void binary_runtime_immediate_ops(const std::uint32_t imm, const std::uint32_t shamt)
{
    hs::add(hal::gpr<2>(), hal::gpr<1>(), hs::imm(imm));
    hs::subtract(hal::gpr<3>(), hal::gpr<1>(), hs::imm(imm));
    hs::multiply_low_u16(hal::gpr<4>(), hal::gpr<1>(), hs::imm(imm));
    hs::bit_and(hal::gpr<5>(), hal::gpr<1>(), hs::imm(imm));
    hs::shift_left(hal::gpr<6>(), hal::gpr<1>(), hs::imm(shamt));
    hs::shift_right(hal::gpr<7>(), hal::gpr<1>(), hs::imm(shamt));
    hs::compare<hs::Compare::Equal>(hal::gpr<8>(), hal::gpr<1>(), hs::imm(imm));
}

extern "C" __attribute__((noinline, used)) void reference_binary_runtime_immediate_ops(const std::uint32_t imm, const std::uint32_t shamt)
{
    TT_ADDGPR(1, 2, imm, 1);
    TT_SUBGPR(1, 3, imm, 1);
    TT_MULGPR(1, 4, imm, 1);
    TT_BITWOPGPR(1, 0, 5, imm, 1);
    TT_SHIFTGPR(1, 0, 6, shamt, 1);
    TT_SHIFTGPR(1, 1, 7, shamt, 1);
    TT_CMPGPR(1, 2, 8, imm, 1);
}

extern "C" __attribute__((noinline, used)) void set_gpr_compile_time()
{
    hs::set(hal::gpr<5>(), 0x1234cdefu);
    hs::set(hal::gpr_low<6>(), 0xabcdU);
    hs::set(hal::gpr_high<63>(), 0xffffu);
}

extern "C" __attribute__((noinline, used)) void reference_set_gpr_compile_time()
{
    TTI_SETGPR(0, 0xcdefu, 0, 5 * 2 + 0);
    TTI_SETGPR(0, 0x1234u, 0, 5 * 2 + 1);
    TTI_SETGPR(0, 0xabcdu, 0, 6 * 2 + 0);
    TTI_SETGPR(0, 0xffffu, 0, 63 * 2 + 1);
}

extern "C" __attribute__((noinline, used)) void set_gpr_runtime(const std::uint32_t val32, const std::uint32_t val16)
{
    hs::set(hal::gpr<9>(), val32);
    hs::set(hal::gpr_low<10>(), val16);
    hs::set(hal::gpr_high<11>(), val16);
}

extern "C" __attribute__((noinline, used)) void reference_set_gpr_runtime(const std::uint32_t val32, const std::uint32_t val16)
{
    TT_SETGPR(0, val32 & 0xffffu, 0, 9 * 2 + 0);
    TT_SETGPR(0, val32 >> 16u, 0, 9 * 2 + 1);
    TT_SETGPR(0, val16, 0, 10 * 2 + 0);
    TT_SETGPR(0, val16, 0, 11 * 2 + 1);
}

extern "C" __attribute__((noinline, used)) void set_signal_ops()
{
    hs::set_signal<hs::Signal::Packer0MaxExp>(hal::gpr_low<0>());
    hs::set_signal<hs::Signal::Packer0MaxExp>(hal::gpr_high<5>());
    hs::set_signal<hs::Signal::Packer0MaxExp, hs::SignalWidth::Bits32>(hal::gpr<3>());
    hs::set_signal<hs::Signal::Packer0MinExp, hs::SignalWidth::Bits32>(hal::gpr<63>());
    hs::set_signal<hs::Signal::Packer0MaxExp, hs::SignalWidth::Bits128>(hal::gpr<0>());
    hs::set_signal<hs::Signal::Packer0MinExp, hs::SignalWidth::Bits128>(hal::gpr<4>());
    hs::set_signal<hs::Signal::Packer1MaxExp, hs::SignalWidth::Bits128>(hal::gpr<8>());
    hs::set_signal<hs::Signal::Packer1MinExp, hs::SignalWidth::Bits128>(hal::gpr<60>());
}

extern "C" __attribute__((noinline, used)) void reference_set_signal_ops()
{
    TTI_SETGPR(0, 0, 1, 0);
    TTI_SETGPR(0, 0, 1, 11);
    TTI_SETGPR(1, 0, 1, 6);
    TTI_SETGPR(1, 1, 1, 126);
    TTI_SETGPR(2, 0, 1, 0);
    TTI_SETGPR(2, 1, 1, 8);
    TTI_SETGPR(2, 2, 1, 16);
    TTI_SETGPR(2, 3, 1, 120);
}

extern "C" __attribute__((noinline, used)) std::uint32_t mmio_set_and_read(const std::uint32_t a, const std::uint32_t b)
{
    hs::mmio::set(hal::gpr<4>(), a);
    hs::mmio::set<hs::Completion::Wait>(hal::gpr<5>(), b);
    return hs::mmio::read(hal::gpr<6>());
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_mmio_set_and_read(const std::uint32_t a, const std::uint32_t b)
{
    ckernel::regfile[4] = a;
    std::uint32_t raw   = b;
    asm volatile(
        "sw %[raw], (%[ptr])\n\t"
        "lw %[raw], (%[ptr])\n\t"
        "and x0, x0, %[raw]"
        : [raw] "+r"(raw)
        : [ptr] "r"(&ckernel::regfile[5])
        : "memory");
    return ckernel::regfile[6];
}

extern "C" __attribute__((noinline, used)) void issue_encoded_operations()
{
    hal::run(hs::operation::set(hal::gpr_low<2>(), 0x55aau));
    hal::run(hs::operation::set(hal::gpr_high<2>(), 0xaa55u));
    hal::run(hs::operation::set_signal<hs::Signal::Packer0MinExp, hs::SignalWidth::Bits32>(hal::gpr<4>()));
    hal::run(hs::operation::set_signal<hs::Signal::Packer1MinExp, hs::SignalWidth::Bits128>(hal::gpr<8>()));
    hal::run(hs::operation::add(hal::gpr<3>(), hal::gpr<1>(), hal::gpr<2>()));
    hal::run(hs::operation::shift_right(hal::gpr<4>(), hal::gpr<3>(), hs::imm(5u)));
    hal::run(hs::operation::compare<hs::Compare::LessThan>(hal::gpr<5>(), hal::gpr<4>(), hs::imm(10u)));
}

extern "C" __attribute__((noinline, used)) void reference_issue_encoded_operations()
{
    TTI_SETGPR(0, 0x55aau, 0, 2 * 2 + 0);
    TTI_SETGPR(0, 0xaa55u, 0, 2 * 2 + 1);
    TTI_SETGPR(1, 1, 1, 4 * 2);
    TTI_SETGPR(2, 3, 1, 8 * 2);
    TTI_ADDGPR(0, 3, 2, 1);
    TTI_SHIFTGPR(1, 1, 4, 5, 3);
    TTI_CMPGPR(1, 1, 5, 10, 4);
}

//--- asserts.cpp
#include "common.h"

extern "C" void reject_alu_imm_oob(const std::uint32_t imm)
{
    hs::add(hal::gpr<1>(), hal::gpr<0>(), hs::imm(imm));
}

// ASSERT-LABEL: <reject_alu_imm_oob>:
// ASSERT: ebreak

extern "C" void reject_shift_imm_oob(const std::uint32_t shamt)
{
    hs::shift_left(hal::gpr<1>(), hal::gpr<0>(), hs::imm(shamt));
}

// ASSERT-LABEL: <reject_shift_imm_oob>:
// ASSERT: ebreak

extern "C" void reject_set_low_oob(const std::uint32_t val)
{
    hs::set(hal::gpr_low<1>(), val);
}

// ASSERT-LABEL: <reject_set_low_oob>:
// ASSERT: ebreak

extern "C" void reject_set_high_oob(const std::uint32_t val)
{
    hs::set(hal::gpr_high<1>(), val);
}

// ASSERT-LABEL: <reject_set_high_oob>:
// ASSERT: ebreak

extern "C" void accept_valid_boundaries()
{
    hs::add(hal::gpr<63>(), hal::gpr<0>(), hs::imm(63u));
    hs::shift_right(hal::gpr<63>(), hal::gpr<0>(), hs::imm(31u));
    hs::set(hal::gpr_low<63>(), 0xffffu);
    hs::set(hal::gpr_high<63>(), 0xffffu);
}

// ASSERT-LABEL: <accept_valid_boundaries>:
// ASSERT-NOT: ebreak
// ASSERT: ret
