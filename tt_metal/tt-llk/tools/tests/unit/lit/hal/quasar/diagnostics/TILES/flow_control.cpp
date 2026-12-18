// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Positive standalone include + constexpr bit-level encoding parity across all 4 opcodes, boundary counters, counts, and masks:
// RUN: %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/positive.cpp
//
// Invalid template-parameter masks (static_assert):
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/invalid-stall-zero.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_WAIT_TILES_TARGET
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/invalid-stall-bit4.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_WAIT_FREE_TARGET
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/invalid-stall-wide.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_WAIT_TILES_TARGET
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/forged-packer-mask.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_PACKER_MASK
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/forged-unpacker-mask.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_UNPACKER_MASK
//
// Compile-time bounds rejections (Counter 0..31, 10-bit instruction num_tiles, 16-bit MMIO counts):
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/counter-factory-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/wait-tiles-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/wait-free-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/push-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/pop-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/mmio-capacity-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/mmio-post-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/mmio-ack-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/mmio-wait-tiles-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/mmio-wait-free-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
//
// Constexpr encoder rejection:
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/constexpr-wait-tiles-oob.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_WAIT_TILES_OOB
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/constexpr-counter-oob.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_COUNTER_OOB

// INVALID_WAIT_TILES_TARGET: error: static assertion failed: Quasar WAIT_TILES target mask must be non-zero and fit in nine bits (bit 4 valid only in StallTarget::All)
// INVALID_WAIT_FREE_TARGET: error: static assertion failed: Quasar WAIT_FREE target mask must be non-zero and fit in nine bits (bit 4 valid only in StallTarget::All)
// INVALID_PACKER_MASK: error: static assertion failed: PUSH_TILES PackerMask must fit in two bits (Packer0 / Packer1)
// INVALID_UNPACKER_MASK: error: static assertion failed: POP_TILES UnpackerMask must fit in three bits (Unpacker0 / Unpacker1 / Unpacker2)
// COMPILE_TIME_REQUIRE: error: call to '{{.*}}fail_compile_time{{.*}}' declared with attribute error: HAL requirement violated by a compile-time constant
// CONSTEXPR_WAIT_TILES_OOB: in 'constexpr' expansion of 'hal::detail::require({{.*}}"WAIT_TILES num_tiles must fit in 10 bits (<= INSTRN_TILES_MAX)"{{.*}})'
// CONSTEXPR_WAIT_TILES_OOB: error: '__builtin_trap()' is not a constant expression
// CONSTEXPR_COUNTER_OOB: in 'constexpr' expansion of 'hal::detail::require({{.*}}"Tile counter index must be in [0, 31]"{{.*}})'
// CONSTEXPR_COUNTER_OOB: error: '__builtin_trap()' is not a constant expression
// clang-format on

//--- positive.cpp
#include <cstdint>

#include "hal/tiles.h"

namespace tiles = hal::tiles;
using Target    = hal::sync::StallTarget;

// Bit-level encoding:
//   [31:24] opcode (0xa9 WAIT_TILES, 0xab WAIT_FREE, 0x3d PUSH_TILES, 0x3e POP_TILES)
//   [23:15] stall_res (9b WAIT_*) / packer_wait_mask (2b PUSH) / unpacker_wait_mask (3b POP)
//   [14:5]  num_tiles (10b)
//   [4:0]   buffer_sel (5b)
constexpr std::uint32_t expected_word(const std::uint32_t opcode, const std::uint32_t mask, const std::uint32_t num_tiles, const std::uint32_t buffer_sel)
{
    return (opcode << 24u) | (mask << 15u) | (num_tiles << 5u) | buffer_sel;
}

static_assert(tiles::COUNTER_COUNT == 32u);
static_assert(tiles::OVERLAY_COUNTER_COUNT == 16u);
static_assert(tiles::INSTRN_TILES_MAX == 0x3ffu);
static_assert(tiles::MMIO_TILES_MAX == 0xffffu);
static_assert(tiles::MMIO_AVAIL_MAX == 0x7fffu);

static_assert(tiles::counter(0u).id() == 0u);
static_assert(tiles::counter(15u).id() == 15u);
static_assert(tiles::counter(16u).id() == 16u);
static_assert(tiles::counter(31u).id() == 31u);
static_assert(tiles::counter(0u) == tiles::counter(0u));
static_assert(tiles::counter(0u) != tiles::counter(1u));

static_assert((tiles::PackerMask::Packer0 | tiles::PackerMask::Packer1) == tiles::PackerMask::All);
static_assert((tiles::PackerMask::All & tiles::PackerMask::Packer1) == tiles::PackerMask::Packer1);
static_assert((tiles::UnpackerMask::Unpacker0 | tiles::UnpackerMask::Unpacker1) == tiles::UnpackerMask::Unpacker01);
static_assert((tiles::UnpackerMask::Unpacker01 | tiles::UnpackerMask::Unpacker2) == tiles::UnpackerMask::All);
static_assert((tiles::UnpackerMask::All & tiles::UnpackerMask::Unpacker2) == tiles::UnpackerMask::Unpacker2);

// WAIT_TILES (0xa9)
static_assert(static_cast<std::uint32_t>(tiles::counter(0u).operation().wait_tiles<Target::Unpack>(0u)) == expected_word(0xa9u, 0x008u, 0u, 0u));
static_assert(
    static_cast<std::uint32_t>(tiles::counter(15u).operation().wait_tiles < Target::Unpack | Target::Sync > (0x3ffu)) ==
    expected_word(0xa9u, 0x00au, 0x3ffu, 15u));
static_assert(static_cast<std::uint32_t>(tiles::counter(31u).operation().wait_tiles<Target::All>(1u)) == expected_word(0xa9u, 0x1ffu, 1u, 31u));

// WAIT_FREE (0xab)
static_assert(static_cast<std::uint32_t>(tiles::counter(0u).operation().wait_free<Target::Pack>(0u)) == expected_word(0xabu, 0x004u, 0u, 0u));
static_assert(
    static_cast<std::uint32_t>(tiles::counter(16u).operation().wait_free < Target::Pack | Target::Tdma > (0x3ffu)) ==
    expected_word(0xabu, 0x005u, 0x3ffu, 16u));
static_assert(static_cast<std::uint32_t>(tiles::counter(31u).operation().wait_free<Target::All>(7u)) == expected_word(0xabu, 0x1ffu, 7u, 31u));

// PUSH_TILES (0x3d)
static_assert(static_cast<std::uint32_t>(tiles::counter(0u).operation().push<tiles::PackerMask::None>(0u)) == expected_word(0x3du, 0x0u, 0u, 0u));
static_assert(static_cast<std::uint32_t>(tiles::counter(5u).operation().push<tiles::PackerMask::Packer0>(4u)) == expected_word(0x3du, 0x1u, 4u, 5u));
static_assert(static_cast<std::uint32_t>(tiles::counter(15u).operation().push<tiles::PackerMask::Packer1>(0x3ffu)) == expected_word(0x3du, 0x2u, 0x3ffu, 15u));
static_assert(static_cast<std::uint32_t>(tiles::counter(31u).operation().push<tiles::PackerMask::All>(12u)) == expected_word(0x3du, 0x3u, 12u, 31u));

// POP_TILES (0x3e)
static_assert(static_cast<std::uint32_t>(tiles::counter(0u).operation().pop<tiles::UnpackerMask::None>(0u)) == expected_word(0x3eu, 0x0u, 0u, 0u));
static_assert(static_cast<std::uint32_t>(tiles::counter(1u).operation().pop<tiles::UnpackerMask::Unpacker0>(2u)) == expected_word(0x3eu, 0x1u, 2u, 1u));
static_assert(static_cast<std::uint32_t>(tiles::counter(2u).operation().pop<tiles::UnpackerMask::Unpacker1>(3u)) == expected_word(0x3eu, 0x2u, 3u, 2u));
static_assert(static_cast<std::uint32_t>(tiles::counter(15u).operation().pop<tiles::UnpackerMask::Unpacker01>(4u)) == expected_word(0x3eu, 0x3u, 4u, 15u));
static_assert(
    static_cast<std::uint32_t>(tiles::counter(16u).operation().pop<tiles::UnpackerMask::Unpacker2>(0x3ffu)) == expected_word(0x3eu, 0x4u, 0x3ffu, 16u));
static_assert(static_cast<std::uint32_t>(tiles::counter(31u).operation().pop<tiles::UnpackerMask::All>(9u)) == expected_word(0x3eu, 0x7u, 9u, 31u));

//--- invalid-stall-zero.cpp
#include "hal/tiles.h"

void probe()
{
    hal::tiles::counter(0u).wait_tiles<static_cast<hal::sync::StallTarget>(0u)>(1u);
}

//--- invalid-stall-bit4.cpp
#include "hal/tiles.h"

void probe()
{
    hal::tiles::counter(0u).wait_free<static_cast<hal::sync::StallTarget>(1u << 4)>(1u);
}

//--- invalid-stall-wide.cpp
#include "hal/tiles.h"

void probe()
{
    hal::tiles::counter(0u).wait_tiles<static_cast<hal::sync::StallTarget>(0x200u)>(1u);
}

//--- forged-packer-mask.cpp
#include "hal/tiles.h"

void probe()
{
    hal::tiles::counter(0u).push<static_cast<hal::tiles::PackerMask>(4u)>(1u);
}

//--- forged-unpacker-mask.cpp
#include "hal/tiles.h"

void probe()
{
    hal::tiles::counter(0u).pop<static_cast<hal::tiles::UnpackerMask>(8u)>(1u);
}

//--- counter-factory-oob.cpp
#include "hal/tiles.h"

extern "C" hal::tiles::TileCounter probe()
{
    return hal::tiles::counter(32u);
}

//--- wait-tiles-oob.cpp
#include "hal/tiles.h"

extern "C" void probe()
{
    hal::tiles::counter(0u).wait_tiles<hal::sync::StallTarget::Unpack>(0x400u);
}

//--- wait-free-oob.cpp
#include "hal/tiles.h"

extern "C" void probe()
{
    hal::tiles::counter(0u).wait_free<hal::sync::StallTarget::Pack>(0x400u);
}

//--- push-oob.cpp
#include "hal/tiles.h"

extern "C" void probe()
{
    hal::tiles::counter(0u).push<hal::tiles::PackerMask::Packer0>(0x400u);
}

//--- pop-oob.cpp
#include "hal/tiles.h"

extern "C" void probe()
{
    hal::tiles::counter(0u).pop<hal::tiles::UnpackerMask::Unpacker0>(0x400u);
}

//--- mmio-capacity-oob.cpp
#include "hal/tiles.h"

extern "C" void probe()
{
    hal::tiles::counter(0u).mmio().set_capacity(0x8000u);
}

//--- mmio-post-oob.cpp
#include "hal/tiles.h"

extern "C" void probe()
{
    hal::tiles::counter(0u).mmio().post(0x10000u);
}

//--- mmio-ack-oob.cpp
#include "hal/tiles.h"

extern "C" void probe()
{
    hal::tiles::counter(0u).mmio().ack(0x10000u);
}

//--- mmio-wait-tiles-oob.cpp
#include "hal/tiles.h"

extern "C" void probe()
{
    hal::tiles::counter(0u).mmio().wait_tiles(0x8000u);
}

//--- mmio-wait-free-oob.cpp
#include "hal/tiles.h"

extern "C" void probe()
{
    hal::tiles::counter(0u).mmio().wait_free(0x8000u);
}

//--- constexpr-wait-tiles-oob.cpp
#include "hal/tiles.h"

constexpr auto bad = hal::tiles::counter(0u).operation().wait_tiles<hal::sync::StallTarget::Unpack>(0x400u);

//--- constexpr-counter-oob.cpp
#include "hal/tiles.h"

constexpr auto bad = hal::tiles::counter(32u);
