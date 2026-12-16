// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Positive constexpr bit-level encoding parity across all 4 opcodes, 8 targets, hal::unpack::Engine, and 4 fields:
// RUN: %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/positive.cpp
//
// Forged enum and wrong target-type rejections (static_assert):
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/forged-target.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_TARGET
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/forged-field.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_FIELD
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/forged-target-inc.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_TARGET
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/forged-unpack-engine.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_UNPACK_ENGINE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/forged-unpack-dest.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_UNPACK_DEST
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/raw-int-target.cpp 2>&1 | FileCheck %s --check-prefix=WRONG_TARGET_TYPE
//
// Value width bounds (18-bit Tile, 11-bit Face/Row/All):
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/set-tile-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/set-face-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/set-row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/set-all-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/inc-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/dec-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/constexpr-face-oob.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_SET_OOB
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/constexpr-inc-oob.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_INC_OOB
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/constexpr-dec-oob.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_DEC_OOB

// INVALID_TARGET: error: static assertion failed: TDMA counter Target must be in [Unpacker0, All]
// INVALID_FIELD: error: static assertion failed: TDMA counter Field must be Tile, Face, Row, or All
// INVALID_UNPACK_ENGINE: error: static assertion failed: Unpack Engine must be Unpacker0, Unpacker1, or Unpacker2
// INVALID_UNPACK_DEST: error: static assertion failed: Unpack Destination must be SrcA, SrcB, SrcS, or Dest
// WRONG_TARGET_TYPE: error: static assertion failed: TDMA counter target must be hal::tdma::counters::Target, hal::unpack::Engine, or hal::unpack::Destination
// COMPILE_TIME_REQUIRE: error: call to '{{.*}}fail_compile_time{{.*}}' declared with attribute error: HAL requirement violated by a compile-time constant
// CONSTEXPR_SET_OOB: in 'constexpr' expansion of 'hal::detail::require({{.*}}"TDMA counter SET value exceeds hardware counter width (18b for Tile, 11b for Face/Row/All)"))'
// CONSTEXPR_SET_OOB: error: '__builtin_trap()' is not a constant expression
// CONSTEXPR_INC_OOB: in 'constexpr' expansion of 'hal::detail::require({{.*}}"TDMA tile counter increment must fit in 18 bits (<= TILE_IDX_MAX)"))'
// CONSTEXPR_INC_OOB: error: '__builtin_trap()' is not a constant expression
// CONSTEXPR_DEC_OOB: in 'constexpr' expansion of 'hal::detail::require({{.*}}"TDMA tile counter decrement must fit in 18 bits (<= TILE_IDX_MAX)"))'
// CONSTEXPR_DEC_OOB: error: '__builtin_trap()' is not a constant expression
// clang-format on

//--- positive.cpp
#include "hal/tdma/counters.h"

#include <cstdint>

namespace counters = hal::tdma::counters;

using Tgt = counters::Target;
using Unp = hal::unpack::Engine;
using Fld = counters::Field;

// Bit-level encoding:
//   [31:24] opcode (0x06 SET_SRC, 0x07 INC_SRC, 0x0d SET_DST, 0x0e INC_DST)
//   [22:21] Tile_Face_Row_Sel
//   [20:18] EngineSel
//   [17:0]  Value
constexpr std::uint32_t expected_word(const std::uint32_t opcode, const std::uint32_t field, const std::uint32_t engine, const std::uint32_t value)
{
    return (opcode << 24u) | (field << 21u) | (engine << 18u) | value;
}

static_assert(counters::TILE_IDX_MAX == 0x3ffffu);
static_assert(counters::FACE_ROW_IDX_MAX == 0x7ffu);
static_assert(counters::max_set_value(Fld::Tile) == 0x3ffffu);
static_assert(counters::max_set_value(Fld::Face) == 0x7ffu);
static_assert(counters::max_set_value(Fld::Row) == 0x7ffu);
static_assert(counters::max_set_value(Fld::All) == 0x7ffu);

// Direct hal::unpack::Engine acceptance + default Field::Tile + all 8 Targets / 4 Fields.
static_assert(static_cast<std::uint32_t>(counters::set_src_operation<Unp::Unpacker0>(0x3ffffu)) == expected_word(0x06u, 0u, 0u, 0x3ffffu));
static_assert(static_cast<std::uint32_t>(counters::set_src_operation<Unp::Unpacker1, Fld::Face>(0x7ffu)) == expected_word(0x06u, 1u, 1u, 0x7ffu));
static_assert(static_cast<std::uint32_t>(counters::set_src_operation<Unp::Unpacker2, Fld::Row>(0x7ffu)) == expected_word(0x06u, 2u, 2u, 0x7ffu));
static_assert(static_cast<std::uint32_t>(counters::set_src_operation<Tgt::Unpacker0>(0x3ffffu)) == expected_word(0x06u, 0u, 0u, 0x3ffffu));
static_assert(static_cast<std::uint32_t>(counters::set_src_operation<Tgt::Packer0, Fld::All>(0x7ffu)) == expected_word(0x06u, 3u, 3u, 0x7ffu));
static_assert(static_cast<std::uint32_t>(counters::set_dst_operation<Tgt::Packer1>(0x12345u)) == expected_word(0x0du, 0u, 4u, 0x12345u));
static_assert(static_cast<std::uint32_t>(counters::set_dst_operation<Tgt::AllUnpackers, Fld::Face>(42u)) == expected_word(0x0du, 1u, 5u, 42u));
static_assert(static_cast<std::uint32_t>(counters::set_dst_operation<Tgt::AllPackers, Fld::Row>(7u)) == expected_word(0x0du, 2u, 6u, 7u));
static_assert(static_cast<std::uint32_t>(counters::reset_dst_operation<Tgt::All>()) == expected_word(0x0du, 3u, 7u, 0u));
static_assert(static_cast<std::uint32_t>(counters::reset_src_operation<Unp::Unpacker2>()) == expected_word(0x06u, 3u, 2u, 0u));

// Direct hal::unpack::Destination acceptance (Dest must map to Unpacker0 = 0, never Packer0 = 3).
using Route = hal::unpack::Destination;
static_assert(static_cast<std::uint32_t>(counters::set_src_operation<Route::SrcA>(10u)) == expected_word(0x06u, 0u, 0u, 10u));
static_assert(static_cast<std::uint32_t>(counters::set_src_operation<Route::SrcB>(11u)) == expected_word(0x06u, 0u, 1u, 11u));
static_assert(static_cast<std::uint32_t>(counters::set_src_operation<Route::SrcS>(12u)) == expected_word(0x06u, 0u, 2u, 12u));
static_assert(static_cast<std::uint32_t>(counters::set_dst_operation<Route::Dest>(13u)) == expected_word(0x0du, 0u, 0u, 13u));
static_assert(static_cast<std::uint32_t>(counters::increment_dst_operation<Route::Dest>(1u)) == expected_word(0x0eu, 0u, 0u, 1u));

// Increment & modular 18-bit decrement (Tile only).
static_assert(static_cast<std::uint32_t>(counters::increment_src_operation<Unp::Unpacker0>(0x3ffffu)) == expected_word(0x07u, 0u, 0u, 0x3ffffu));
static_assert(static_cast<std::uint32_t>(counters::increment_dst_operation<Tgt::Packer0>(17u)) == expected_word(0x0eu, 0u, 3u, 17u));
static_assert(static_cast<std::uint32_t>(counters::decrement_src_operation<Unp::Unpacker0>(0u)) == expected_word(0x07u, 0u, 0u, 0u));
static_assert(static_cast<std::uint32_t>(counters::decrement_src_operation<Tgt::Unpacker0>(1u)) == expected_word(0x07u, 0u, 0u, 0x3ffffu));
static_assert(static_cast<std::uint32_t>(counters::decrement_dst_operation<Tgt::Packer1>(0x3ffffu)) == expected_word(0x0eu, 0u, 4u, 1u));

//--- forged-target.cpp
#include "hal/tdma/counters.h"

void probe()
{
    hal::tdma::counters::set_src<static_cast<hal::tdma::counters::Target>(8)>(0u);
}

//--- forged-field.cpp
#include "hal/tdma/counters.h"

void probe()
{
    hal::tdma::counters::set_src<hal::tdma::counters::Target::Unpacker0, static_cast<hal::tdma::counters::Field>(4)>(0u);
}

//--- forged-target-inc.cpp
#include "hal/tdma/counters.h"

void probe()
{
    hal::tdma::counters::increment_dst<static_cast<hal::tdma::counters::Target>(8)>(1u);
}

//--- forged-unpack-engine.cpp
#include "hal/tdma/counters.h"

void probe()
{
    hal::tdma::counters::set_src<static_cast<hal::unpack::Engine>(3)>(0u);
}

//--- forged-unpack-dest.cpp
#include "hal/tdma/counters.h"

void probe()
{
    hal::tdma::counters::set_dst<static_cast<hal::unpack::Destination>(4)>(0u);
}

//--- raw-int-target.cpp
#include "hal/tdma/counters.h"

void probe()
{
    hal::tdma::counters::set_src<0u>(0u);
}

//--- set-tile-oob.cpp
#include "hal/tdma/counters.h"

extern "C" void probe()
{
    hal::tdma::counters::set_src<hal::tdma::counters::Target::Unpacker0>(0x40000u);
}

//--- set-face-oob.cpp
#include "hal/tdma/counters.h"

extern "C" void probe()
{
    hal::tdma::counters::set_src<hal::unpack::Engine::Unpacker0, hal::tdma::counters::Field::Face>(0x800u);
}

//--- set-row-oob.cpp
#include "hal/tdma/counters.h"

extern "C" void probe()
{
    hal::tdma::counters::set_dst<hal::tdma::counters::Target::Packer0, hal::tdma::counters::Field::Row>(0x800u);
}

//--- set-all-oob.cpp
#include "hal/tdma/counters.h"

extern "C" void probe()
{
    hal::tdma::counters::set_dst<hal::tdma::counters::Target::Packer0, hal::tdma::counters::Field::All>(0x800u);
}

//--- inc-oob.cpp
#include "hal/tdma/counters.h"

extern "C" void probe()
{
    hal::tdma::counters::increment_src<hal::unpack::Engine::Unpacker0>(0x40000u);
}

//--- dec-oob.cpp
#include "hal/tdma/counters.h"

extern "C" void probe()
{
    hal::tdma::counters::decrement_dst<hal::tdma::counters::Target::Packer0>(0x40000u);
}

//--- constexpr-face-oob.cpp
#include "hal/tdma/counters.h"

constexpr auto bad = hal::tdma::counters::set_src_operation<hal::unpack::Engine::Unpacker0, hal::tdma::counters::Field::Face>(0x800u);

//--- constexpr-inc-oob.cpp
#include "hal/tdma/counters.h"

constexpr auto bad = hal::tdma::counters::increment_src_operation<hal::tdma::counters::Target::Unpacker0>(0x40000u);

//--- constexpr-dec-oob.cpp
#include "hal/tdma/counters.h"

constexpr auto bad = hal::tdma::counters::decrement_dst_operation<hal::tdma::counters::Target::Packer0>(0x40000u);
