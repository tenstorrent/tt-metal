// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread}
// RUN: %split-file %s %t
// RUN: %{diagnose} %t/valid.cpp
// RUN: %{diagnose} -DENABLE_LLK_ASSERT %t/valid.cpp
// RUN: not %{diagnose} %t/dest-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/lhs-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/rhs-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/gpr-low-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/gpr-high-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/mmio-set-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/mmio-read-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/bare-imm.cpp 2>&1 | FileCheck %s --check-prefix=BAD_RHS
// RUN: not %{diagnose} %t/bad-compare.cpp 2>&1 | FileCheck %s --check-prefix=BAD_CMP
// RUN: not %{diagnose} %t/bad-completion.cpp 2>&1 | FileCheck %s --check-prefix=BAD_COMP
// RUN: not %{diagnose} %t/bad-signal.cpp 2>&1 | FileCheck %s --check-prefix=BAD_SIG
// RUN: not %{diagnose} %t/bad-signal-half.cpp 2>&1 | FileCheck %s --check-prefix=BAD_SIG
// RUN: not %{diagnose} %t/bad-signal-width.cpp 2>&1 | FileCheck %s --check-prefix=BAD_WIDTH
// RUN: not %{diagnose} %t/sig-half-unsupported.cpp 2>&1 | FileCheck %s --check-prefix=HALF_SIG
// RUN: not %{diagnose} %t/sig-32-packer1.cpp 2>&1 | FileCheck %s --check-prefix=WORD_SIG
// RUN: not %{diagnose} %t/sig-128-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=ALIGN_128
// RUN: not %{diagnose} %t/alu-imm-oob.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/shift-imm-oob.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/set-low-oob.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/set-high-oob.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/runtime-lit-alu-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/runtime-lit-alu-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/runtime-lit-shift-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/runtime-lit-shift-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/runtime-lit-half-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/runtime-lit-half-oob.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR

// GPR_OOB: error: static assertion failed: GPR index must be in [0, 63]
// BAD_RHS: error: static assertion failed: Scalar-unit RHS operand must be hal::gpr<Index>() or hal::scalar::imm(value)
// BAD_CMP: error: static assertion failed: Scalar-unit comparison must be GreaterThan, LessThan, or Equal
// BAD_COMP: error: static assertion failed: Scalar-unit completion must be Deferred or Wait
// BAD_SIG: error: static assertion failed: Scalar-unit signal source must be Packer0/1 MaxExp or MinExp
// BAD_WIDTH: error: static assertion failed: Scalar-unit signal width must be Bits32 or Bits128
// HALF_SIG: error: static assertion failed: 16-bit SETGPR signal capture only supports Signal::Packer0MaxExp; use Bits32 or Bits128 on hal::Gpr
// WORD_SIG: error: static assertion failed: 32-bit SETGPR signal capture only supports Packer0 signals; use SignalWidth::Bits128 for Packer1
// ALIGN_128: error: static assertion failed: 128-bit SETGPR signal write destination must be four-word aligned
// TRAP: error: {{.*}}__builtin_trap(){{.*}} is not a constant expression
// CONST_ERR: error: {{.*}}HAL requirement violated by a compile-time constant
// clang-format on

//--- common.h
#include <cstdint>

#include "hal/scalar.h"

namespace hs = hal::scalar;

//--- valid.cpp
#include "common.h"

// Absolute instruction words for immediate-mode SETGPR (including bits [15:14] spanning Payload_SigSelSize).
static_assert(hs::set_operation(hal::gpr_low<0>(), 0x0000u) == 0x45000000u);
static_assert(hs::set_operation(hal::gpr_low<5>(), 0xcdefu) == 0x45cdef0au);
static_assert(hs::set_operation(hal::gpr_high<63>(), 0xffffu) == 0x45ffff7fu);

// Absolute instruction words for all supported signal-mode SETGPR combinations.
static_assert(hs::set_signal_operation<hs::Signal::Packer0MaxExp>(hal::gpr_low<0>()) == 0x45000080u);
static_assert(hs::set_signal_operation<hs::Signal::Packer0MaxExp>(hal::gpr_high<5>()) == 0x4500008bu);
static_assert(hs::set_signal_operation<hs::Signal::Packer0MaxExp, hs::SignalWidth::Bits32>(hal::gpr<3>()) == 0x45400086u);
static_assert(hs::set_signal_operation<hs::Signal::Packer0MinExp, hs::SignalWidth::Bits32>(hal::gpr<63>()) == 0x454001feu);
static_assert(hs::set_signal_operation<hs::Signal::Packer0MaxExp, hs::SignalWidth::Bits128>(hal::gpr<0>()) == 0x45800080u);
static_assert(hs::set_signal_operation<hs::Signal::Packer0MinExp, hs::SignalWidth::Bits128>(hal::gpr<4>()) == 0x45800188u);
static_assert(hs::set_signal_operation<hs::Signal::Packer1MaxExp, hs::SignalWidth::Bits128>(hal::gpr<8>()) == 0x45800290u);
static_assert(hs::set_signal_operation<hs::Signal::Packer1MinExp, hs::SignalWidth::Bits128>(hal::gpr<60>()) == 0x458003f8u);

// Absolute instruction words for all 6 binary GPR ALU opcodes in GPR and immediate modes.
static_assert(hs::add_operation(hal::gpr<3>(), hal::gpr<1>(), hal::gpr<2>()) == 0x58003081u);
static_assert(hs::add_operation(hal::gpr<63>(), hal::gpr<0>(), hs::imm(63u)) == 0x5883ffc0u);
static_assert(hs::subtract_operation(hal::gpr<4>(), hal::gpr<6>(), hal::gpr<5>()) == 0x59004146u);
static_assert(hs::multiply_low_u16_operation(hal::gpr<7>(), hal::gpr<8>(), hs::imm(10u)) == 0x5a807288u);
static_assert(hs::bit_and_operation(hal::gpr<1>(), hal::gpr<2>(), hal::gpr<3>()) == 0x5b0010c2u);
static_assert(hs::bit_or_operation(hal::gpr<1>(), hal::gpr<2>(), hs::imm(0x3fu)) == 0x5b841fc2u);
static_assert(hs::bit_xor_operation(hal::gpr<1>(), hal::gpr<2>(), hal::gpr<3>()) == 0x5b0810c2u);
static_assert(hs::shift_left_operation(hal::gpr<2>(), hal::gpr<1>(), hs::imm(31u)) == 0x5c8027c1u);
static_assert(hs::shift_right_operation(hal::gpr<2>(), hal::gpr<1>(), hal::gpr<3>()) == 0x5c0420c1u);
static_assert(hs::compare_operation<hs::Compare::GreaterThan>(hal::gpr<4>(), hal::gpr<1>(), hal::gpr<2>()) == 0x5d004081u);
static_assert(hs::compare_operation<hs::Compare::LessThan>(hal::gpr<4>(), hal::gpr<1>(), hs::imm(7u)) == 0x5d8441c1u);
static_assert(hs::compare_operation<hs::Compare::Equal>(hal::gpr<4>(), hal::gpr<1>(), hs::imm(0u)) == 0x5d884001u);

void valid_calls()
{
    hs::set(hal::gpr<0>(), 0xdeadbeefu);
    hs::set(hal::gpr_low<1>(), 0x1234u);
    hs::set(hal::gpr_high<1>(), 0x5678u);
    hs::set_signal<hs::Signal::Packer0MaxExp>(hal::gpr_low<2>());
    hs::set_signal<hs::Signal::Packer0MinExp, hs::SignalWidth::Bits32>(hal::gpr<3>());
    hs::set_signal<hs::Signal::Packer1MinExp, hs::SignalWidth::Bits128>(hal::gpr<4>());
    hs::mmio::set(hal::gpr<1>(), 42u);
    hs::mmio::set<hs::Completion::Wait>(hal::gpr<2>(), 99u);
    (void)hs::mmio::read(hal::gpr<63>());
}

//--- dest-oob.cpp
#include "common.h"

void f()
{
    hs::add(hal::gpr<64>(), hal::gpr<0>(), hal::gpr<1>());
}

//--- lhs-oob.cpp
#include "common.h"

void f()
{
    hs::subtract(hal::gpr<0>(), hal::gpr<64>(), hs::imm(1u));
}

//--- rhs-oob.cpp
#include "common.h"

void f()
{
    hs::bit_xor(hal::gpr<0>(), hal::gpr<1>(), hal::gpr<64>());
}

//--- gpr-low-oob.cpp
#include "common.h"

void f()
{
    hs::set(hal::gpr_low<64>(), 0u);
}

//--- gpr-high-oob.cpp
#include "common.h"

void f()
{
    hs::set(hal::gpr_high<64>(), 0u);
}

//--- mmio-set-oob.cpp
#include "common.h"

void f()
{
    hs::mmio::set(hal::gpr<64>(), 0u);
}

//--- mmio-read-oob.cpp
#include "common.h"

void f()
{
    (void)hs::mmio::read(hal::gpr<64>());
}

//--- bare-imm.cpp
#include "common.h"

void f()
{
    hs::add(hal::gpr<0>(), hal::gpr<1>(), 2u);
}

//--- bad-compare.cpp
#include "common.h"

void f()
{
    hs::compare<static_cast<hs::Compare>(3)>(hal::gpr<0>(), hal::gpr<1>(), hs::imm(0u));
}

//--- bad-completion.cpp
#include "common.h"

void f()
{
    hs::mmio::set<static_cast<hs::Completion>(2)>(hal::gpr<0>(), 0u);
}

//--- bad-signal.cpp
#include "common.h"

void f()
{
    hs::set_signal<static_cast<hs::Signal>(4), hs::SignalWidth::Bits128>(hal::gpr<0>());
}

//--- bad-signal-half.cpp
#include "common.h"

void f()
{
    hs::set_signal<static_cast<hs::Signal>(4)>(hal::gpr_low<0>());
}

//--- bad-signal-width.cpp
#include "common.h"

void f()
{
    hs::set_signal<hs::Signal::Packer0MaxExp, static_cast<hs::SignalWidth>(0)>(hal::gpr<0>());
}

//--- sig-half-unsupported.cpp
#include "common.h"

void f()
{
    hs::set_signal<hs::Signal::Packer0MinExp>(hal::gpr_low<0>());
}

//--- sig-32-packer1.cpp
#include "common.h"

void f()
{
    hs::set_signal<hs::Signal::Packer1MaxExp, hs::SignalWidth::Bits32>(hal::gpr<0>());
}

//--- sig-128-unaligned.cpp
#include "common.h"

void f()
{
    hs::set_signal<hs::Signal::Packer1MaxExp, hs::SignalWidth::Bits128>(hal::gpr<1>());
}

//--- alu-imm-oob.cpp
#include "common.h"

constexpr std::uint32_t bad = hs::add_operation(hal::gpr<0>(), hal::gpr<1>(), hs::imm(64u));

//--- shift-imm-oob.cpp
#include "common.h"

constexpr std::uint32_t bad = hs::shift_left_operation(hal::gpr<0>(), hal::gpr<1>(), hs::imm(32u));

//--- set-low-oob.cpp
#include "common.h"

constexpr std::uint32_t bad = hs::set_operation(hal::gpr_low<0>(), 0x10000u);

//--- set-high-oob.cpp
#include "common.h"

constexpr std::uint32_t bad = hs::set_operation(hal::gpr_high<0>(), 0x10000u);

//--- runtime-lit-alu-oob.cpp
#include "common.h"

void f()
{
    hs::add(hal::gpr<1>(), hal::gpr<0>(), hs::imm(64u));
}

//--- runtime-lit-shift-oob.cpp
#include "common.h"

void f()
{
    hs::shift_left(hal::gpr<1>(), hal::gpr<0>(), hs::imm(32u));
}

//--- runtime-lit-half-oob.cpp
#include "common.h"

void f()
{
    hs::set(hal::gpr_low<1>(), 0x12345u);
}
