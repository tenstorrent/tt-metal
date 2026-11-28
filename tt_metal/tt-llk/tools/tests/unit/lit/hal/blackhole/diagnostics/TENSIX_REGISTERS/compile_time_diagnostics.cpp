// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/valid-options.cpp
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/transpose-srca.cpp 2>&1 | FileCheck %s --check-prefix=TRANSPOSE
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/transpose-both.cpp 2>&1 | FileCheck %s --check-prefix=TRANSPOSE
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/gate-control-srcb.cpp 2>&1 | FileCheck %s --check-prefix=GATE_CONTROL
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/mark-invalid-index.cpp 2>&1 | FileCheck %s --check-prefix=MARK_INVALID
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/mark-invalid-unset-scope.cpp 2>&1 | FileCheck %s --check-prefix=MARK_INVALID
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/mark-valid-face.cpp 2>&1 | FileCheck %s --check-prefix=MARK_VALID
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/runtime-index.cpp 2>&1 | FileCheck %s --check-prefix=RUNTIME_INDEX
// RUN: not %{blackhole_tensix_diagnose} %{blackhole_math_thread} %t/runtime-face.cpp 2>&1 | FileCheck %s --check-prefix=RUNTIME_FACE
// clang-format on

// Match an actual compiler error, not the echoed static_assert source text.
// TRANSPOSE: error: static assertion failed: transpose targets SrcB
// GATE_CONTROL: error: static assertion failed: GATESRCRST resets both gate controls: issue it on SrcA | SrcB
// MARK_INVALID: error: static assertion failed: invalid ZEROACC mark-invalid options
// MARK_VALID: error: static assertion failed: invalid ZEROACC mark-valid options

//--- valid-options.cpp
#include "hal/tensix_registers.h"

namespace tr = hal::tensix_registers;

// The row selector is the 10-bit Imm10; a face index stays within one half: 32 faces with Bits16, 16 with Bits32.
static_assert(tr::is_valid(tr::DstMarkInvalid {.scope = tr::ZeroScope::SingleRow, .index = 1023, .address_modifier = hal::AddressModifier::AddrMod7}));
static_assert(!tr::is_valid(tr::DstMarkInvalid {.scope = tr::ZeroScope::SingleRow, .index = 1024}));
static_assert(tr::is_valid(tr::DstMarkInvalid {.scope = tr::ZeroScope::Face, .index = 31}));
static_assert(!tr::is_valid(tr::DstMarkInvalid {.scope = tr::ZeroScope::Face, .index = 32}));
static_assert(tr::is_valid(tr::DstMarkInvalid {.scope = tr::ZeroScope::Face, .index = 15, .width = tr::DestWidth::Bits32}));
static_assert(!tr::is_valid(tr::DstMarkInvalid {.scope = tr::ZeroScope::Face, .index = 16, .width = tr::DestWidth::Bits32}));
static_assert(tr::is_valid(tr::DstMarkInvalid {.scope = tr::ZeroScope::Half, .index = 1}));
static_assert(!tr::is_valid(tr::DstMarkInvalid {.scope = tr::ZeroScope::Half, .index = 2}));
static_assert(!tr::is_valid(tr::DstMarkInvalid {.scope = tr::ZeroScope::All, .index = 1}));
static_assert(!tr::is_valid(tr::DstMarkInvalid {.scope = tr::ZeroScope::All, .address_modifier = static_cast<hal::AddressModifier>(8)}));
static_assert(!tr::is_valid(tr::DstMarkInvalid {.scope = static_cast<tr::ZeroScope>(4)}));
// An omitted scope is ZeroScope::Unset.
static_assert(!tr::is_valid(tr::DstMarkInvalid {.index = 0}));
static_assert(tr::is_valid(tr::DstMarkValid {.face = 15, .address_modifier = hal::AddressModifier::AddrMod7}));
static_assert(!tr::is_valid(tr::DstMarkValid {.face = 16}));
static_assert(tr::is_valid(tr::DstMarkValid {.face = 31, .width = tr::DestWidth::Bits16, .address_modifier = hal::AddressModifier::AddrMod7}));
static_assert(!tr::is_valid(tr::DstMarkValid {.face = 32, .width = tr::DestWidth::Bits16}));
static_assert(!tr::is_valid(tr::DstMarkValid {.address_modifier = static_cast<hal::AddressModifier>(8)}));

// The runtime encoders are also usable in constant expressions.
static_assert(
    tr::Dst.operation().mark_invalid({.scope = tr::ZeroScope::Half, .index = 1, .width = tr::DestWidth::Bits32}) ==
    tr::Dst.operation().mark_invalid<tr::DstMarkInvalid {.scope = tr::ZeroScope::Half, .index = 1, .width = tr::DestWidth::Bits32}>());
static_assert(tr::Dst.operation().mark_valid({.face = 7}) == tr::Dst.operation().mark_valid<tr::DstMarkValid {.face = 7}>());

//--- transpose-srca.cpp
#include "hal/tensix_registers.h"

void f()
{
    hal::tensix_registers::SrcA.transpose();
}

//--- transpose-both.cpp
#include "hal/tensix_registers.h"

namespace tr = hal::tensix_registers;

void f()
{
    (tr::SrcA | tr::SrcB).transpose();
}

//--- gate-control-srcb.cpp
#include "hal/tensix_registers.h"

void f()
{
    hal::tensix_registers::SrcB.reset_gate_control();
}

//--- mark-invalid-index.cpp
#include "hal/tensix_registers.h"

namespace tr = hal::tensix_registers;

void f()
{
    tr::Dst.mark_invalid<tr::DstMarkInvalid {.scope = tr::ZeroScope::SingleRow, .index = 1024}>();
}

//--- mark-invalid-unset-scope.cpp
#include "hal/tensix_registers.h"

namespace tr = hal::tensix_registers;

void f()
{
    tr::Dst.mark_invalid<tr::DstMarkInvalid {.index = 0}>();
}

//--- mark-valid-face.cpp
#include "hal/tensix_registers.h"

namespace tr = hal::tensix_registers;

void f()
{
    tr::Dst.mark_valid<tr::DstMarkValid {.face = 16}>();
}

//--- runtime-index.cpp
#include "hal/tensix_registers.h"

namespace tr = hal::tensix_registers;

// Constant evaluation of a runtime encoder rejects invalid options without a static_assert.
constexpr auto operation = tr::Dst.operation().mark_invalid({.scope = tr::ZeroScope::All, .index = 1});
// RUNTIME_INDEX: in 'constexpr' expansion of 'hal::detail::require({{.*}}"ZEROACC index must be in [0, 1023] for SingleRow, below the faces per half{{.*}}"))'
// RUNTIME_INDEX: error: '__builtin_trap()' is not a constant expression

//--- runtime-face.cpp
#include "hal/tensix_registers.h"

namespace tr = hal::tensix_registers;

constexpr auto operation = tr::Dst.operation().mark_valid({.face = 16});
// RUNTIME_FACE: in 'constexpr' expansion of 'hal::detail::require({{.*}}"ZEROACC face must be below the faces per half: 32, or 16 for Bits32"))'
// RUNTIME_FACE: error: '__builtin_trap()' is not a constant expression
