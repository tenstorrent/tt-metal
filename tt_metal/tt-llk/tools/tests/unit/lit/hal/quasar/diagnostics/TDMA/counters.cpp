// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Positive constexpr bit-level encoding parity across all 4 opcodes, 8 targets, Handle<Target>, broadcast handles, and 4 fields:
// RUN: %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/positive.cpp
//
// Fixed targets and fields, both when issuing and when encoding:
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/forged-target.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_TARGET
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/forged-field.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_FIELD
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/nonconstant.cpp 2>&1 | FileCheck %s --check-prefix=NONCONSTANT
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
// NONCONSTANT: error: 'target' is not a constant expression
// NONCONSTANT: error: 'src' is not a constant expression
// NONCONSTANT: error: 'dst' is not a constant expression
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
static_assert(counters::max_set_value<Fld::Tile>() == 0x3ffffu);
static_assert(counters::max_set_value<Fld::Face>() == 0x7ffu);
static_assert(counters::max_set_value<Fld::Row>() == 0x7ffu);
static_assert(counters::max_set_value<Fld::All>() == 0x7ffu);

// Zero-size Handle<Target> & broadcast handle properties.
static_assert(sizeof(counters::handle<Tgt::Unpacker0>) == 1u);
static_assert(sizeof(counters::AllUnpackers) == 1u);
static_assert(sizeof(counters::AllPackers) == 1u);
static_assert(sizeof(counters::All) == 1u);
static_assert(counters::handle<Tgt::Packer1>.target() == Tgt::Packer1);
static_assert(counters::AllUnpackers.target() == Tgt::AllUnpackers);
static_assert(counters::AllPackers.target() == Tgt::AllPackers);
static_assert(counters::All.target() == Tgt::All);

// All 8 Targets / 4 Fields.
static_assert(static_cast<std::uint32_t>(counters::handle<Tgt::Unpacker0>.operation().set_src(0x3ffffu)) == expected_word(0x06u, 0u, 0u, 0x3ffffu));
static_assert(static_cast<std::uint32_t>(counters::handle<Tgt::Unpacker1>.operation().set_src<Fld::Face>(0x7ffu)) == expected_word(0x06u, 1u, 1u, 0x7ffu));
static_assert(static_cast<std::uint32_t>(counters::handle<Tgt::Unpacker2>.operation().set_src<Fld::Row>(0x7ffu)) == expected_word(0x06u, 2u, 2u, 0x7ffu));
static_assert(static_cast<std::uint32_t>(counters::handle<Tgt::Packer0>.operation().set_src<Fld::All>(0x7ffu)) == expected_word(0x06u, 3u, 3u, 0x7ffu));
static_assert(static_cast<std::uint32_t>(counters::handle<Tgt::Packer1>.operation().set_dst(0x12345u)) == expected_word(0x0du, 0u, 4u, 0x12345u));
static_assert(static_cast<std::uint32_t>(counters::AllUnpackers.operation().set_dst<Fld::Face>(42u)) == expected_word(0x0du, 1u, 5u, 42u));
static_assert(static_cast<std::uint32_t>(counters::AllPackers.operation().set_dst<Fld::Row>(7u)) == expected_word(0x0du, 2u, 6u, 7u));
static_assert(static_cast<std::uint32_t>(counters::All.operation().reset_dst()) == expected_word(0x0du, 3u, 7u, 0u));
static_assert(static_cast<std::uint32_t>(counters::handle<Tgt::Unpacker2>.operation().reset_src()) == expected_word(0x06u, 3u, 2u, 0u));
static_assert(static_cast<std::uint32_t>(counters::handle<Tgt::Packer0>.operation().reset_dst()) == expected_word(0x0du, 3u, 3u, 0u));

// Increment & modular 18-bit decrement (Tile only).
static_assert(static_cast<std::uint32_t>(counters::handle<Tgt::Unpacker0>.operation().increment_src(0x3ffffu)) == expected_word(0x07u, 0u, 0u, 0x3ffffu));
static_assert(static_cast<std::uint32_t>(counters::handle<Tgt::Packer0>.operation().increment_dst(17u)) == expected_word(0x0eu, 0u, 3u, 17u));
static_assert(static_cast<std::uint32_t>(counters::handle<Tgt::Unpacker0>.operation().decrement_src(0u)) == expected_word(0x07u, 0u, 0u, 0u));
static_assert(static_cast<std::uint32_t>(counters::handle<Tgt::Unpacker0>.operation().decrement_src(1u)) == expected_word(0x07u, 0u, 0u, 0x3ffffu));
static_assert(static_cast<std::uint32_t>(counters::handle<Tgt::Packer1>.operation().decrement_dst(0x3ffffu)) == expected_word(0x0eu, 0u, 4u, 1u));

//--- forged-target.cpp
#include "hal/tdma/counters.h"

void probe()
{
    (void)hal::tdma::counters::handle<static_cast<hal::tdma::counters::Target>(8)>;
}

//--- forged-field.cpp
#include "hal/tdma/counters.h"

void probe()
{
    hal::tdma::counters::handle<hal::tdma::counters::Target::Unpacker0>.set_src<static_cast<hal::tdma::counters::Field>(4)>(0u);
}

//--- nonconstant.cpp
#include "hal/tdma/counters.h"

namespace counters = hal::tdma::counters;

void probe(counters::Target target, counters::Field src, counters::Field dst, std::uint32_t value)
{
    counters::handle<target>.set_src(value);
    counters::AllUnpackers.set_src<src>(value);
    (void)counters::AllPackers.operation().set_dst<dst>(value);
}

//--- set-tile-oob.cpp
#include "hal/tdma/counters.h"

extern "C" void probe()
{
    hal::tdma::counters::handle<hal::tdma::counters::Target::Unpacker0>.set_src(0x40000u);
}

//--- set-face-oob.cpp
#include "hal/tdma/counters.h"

extern "C" void probe()
{
    hal::tdma::counters::handle<hal::tdma::counters::Target::Unpacker0>.set_src<hal::tdma::counters::Field::Face>(0x800u);
}

//--- set-row-oob.cpp
#include "hal/tdma/counters.h"

extern "C" void probe()
{
    hal::tdma::counters::handle<hal::tdma::counters::Target::Packer0>.set_dst<hal::tdma::counters::Field::Row>(0x800u);
}

//--- set-all-oob.cpp
#include "hal/tdma/counters.h"

extern "C" void probe()
{
    hal::tdma::counters::handle<hal::tdma::counters::Target::Packer0>.set_dst<hal::tdma::counters::Field::All>(0x800u);
}

//--- inc-oob.cpp
#include "hal/tdma/counters.h"

extern "C" void probe()
{
    hal::tdma::counters::handle<hal::tdma::counters::Target::Unpacker0>.increment_src(0x40000u);
}

//--- dec-oob.cpp
#include "hal/tdma/counters.h"

extern "C" void probe()
{
    hal::tdma::counters::handle<hal::tdma::counters::Target::Packer0>.decrement_dst(0x40000u);
}

//--- constexpr-face-oob.cpp
#include "hal/tdma/counters.h"

constexpr auto bad = hal::tdma::counters::handle<hal::tdma::counters::Target::Unpacker0>.operation().set_src<hal::tdma::counters::Field::Face>(0x800u);

//--- constexpr-inc-oob.cpp
#include "hal/tdma/counters.h"

constexpr auto bad = hal::tdma::counters::handle<hal::tdma::counters::Target::Unpacker0>.operation().increment_src(0x40000u);

//--- constexpr-dec-oob.cpp
#include "hal/tdma/counters.h"

constexpr auto bad = hal::tdma::counters::handle<hal::tdma::counters::Target::Packer0>.operation().decrement_dst(0x40000u);
