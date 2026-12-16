// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Positive constexpr encoding parity for all 6 TileSize values and all 20 legal L1 DataFormats:
// RUN: %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/positive.cpp
//
// Forged descriptor ID (static_assert):
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/write-id-forged.cpp 2>&1 | FileCheck %s --check-prefix=ID_OOB
//
// Invalid descriptor fields (compile-time require & constexpr rejection):
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/base-addr-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/limit-addr-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/limit-below-base.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/write-base-addr-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/write-limit-addr-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/write-format-invalid.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/write-tile-size-forged.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/encode-limit-below-base.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_LIMIT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/encode-src-only-2x-format.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_FORMAT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/encode-uint16-format.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_FORMAT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/encode-invalid-format.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_FORMAT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/encode-forged-tile-size.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_TILE_SIZE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/encode-face1x16-mx.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_FACE1X16_MX
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/tile-dims-forged.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_TILE_SIZE
//
// Shared byte 2 hazard: RvWrcfg cannot update partial fields sharing byte 2 of word 0 or word 1:
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/write-base-addr-rvwrcfg.cpp 2>&1 | FileCheck %s --check-prefix=RV_PARTIAL_BYTE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/write-limit-addr-rvwrcfg.cpp 2>&1 | FileCheck %s --check-prefix=RV_PARTIAL_BYTE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/write-format-rvwrcfg.cpp 2>&1 | FileCheck %s --check-prefix=RV_PARTIAL_BYTE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/write-tile-size-rvwrcfg.cpp 2>&1 | FileCheck %s --check-prefix=RV_PARTIAL_BYTE

// ID_OOB: error: static assertion failed: BufferDescriptor index must be in [0, 31]
// COMPILE_TIME_REQUIRE: error: call to '{{.*}}fail_compile_time{{.*}}' declared with attribute error: HAL requirement violated by a compile-time constant
// CONSTEXPR_LIMIT: in 'constexpr' expansion of 'hal::detail::require({{.*}}"BufferDescriptor non-zero l1_limit_addr_16b must be >= l1_base_addr_16b"))'
// CONSTEXPR_LIMIT: error: '__builtin_trap()' is not a constant expression
// CONSTEXPR_FORMAT: in 'constexpr' expansion of 'hal::detail::require({{.*}}"BufferDescriptor format must be a valid Quasar L1 DataFormat"))'
// CONSTEXPR_FORMAT: error: '__builtin_trap()' is not a constant expression
// CONSTEXPR_TILE_SIZE: in 'constexpr' expansion of 'hal::detail::require({{.*}}"BufferDescriptor tile_size must be a valid hal::tdma::TileSize"))'
// CONSTEXPR_TILE_SIZE: error: '__builtin_trap()' is not a constant expression
// CONSTEXPR_FACE1X16_MX: in 'constexpr' expansion of 'hal::detail::require({{.*}}"BufferDescriptor TileSize::Face1x16 is not valid with MX formats"))'
// CONSTEXPR_FACE1X16_MX: error: '__builtin_trap()' is not a constant expression
// RV_PARTIAL_BYTE: error: static assertion failed: Access::RvWrcfg field writes require whole-byte masks; use Access::TensixCfgUnit or rv_write32
// clang-format on

//--- positive.cpp
#include <array>
#include <cstdint>

#include "cfg_defines.h"
#include "hal/tdma.h"

namespace tdma = hal::tdma;

static_assert(tdma::buffer_descriptor<0>.id() == tdma::BufferDescriptorId {0u});
static_assert(tdma::buffer_descriptor<31>.id() == tdma::BufferDescriptorId {31u});
static_assert(tdma::buffer_descriptor<16>.id() == tdma::BufferDescriptorId {16u});

constexpr std::array<std::uint32_t, 3> expected_words(
    const std::uint32_t base, const DataFormat format, const std::uint32_t limit, const std::uint32_t x, const std::uint32_t y, const std::uint32_t z)
{
    return {
        (base << BUFFER_DESCRIPTOR_TABLE_REG0_L1_BASE_ADDR_SHAMT) | (static_cast<std::uint32_t>(format) << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_FORMAT_SHAMT),
        (limit << BUFFER_DESCRIPTOR_TABLE_REG0_L1_LIMIT_ADDR_SHAMT) | (x << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_X_DIM_SHAMT),
        (y << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_Y_DIM_SHAMT) | (z << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_Z_DIM_SHAMT),
    };
}

constexpr bool check_encode(
    const std::uint32_t base,
    const DataFormat format,
    const tdma::TileSize size,
    const std::uint32_t limit,
    const std::uint32_t x,
    const std::uint32_t y,
    const std::uint32_t z)
{
    const tdma::BufferDescriptor desc {base, format, size, limit};
    const auto dims  = tdma::tile_dims(size);
    const auto words = tdma::encode(desc);
    const auto exp   = expected_words(base, format, limit, x, y, z);
    return dims.x == x && dims.y == y && dims.z == z && words[0] == exp[0] && words[1] == exp[1] && words[2] == exp[2];
}

// All 6 hardware-legal {X, Y, Z} tile sizes, including max 4 MiB L1 16B line (0x3ffff) and limit == base.
static_assert(tdma::L1_ADDR_16B_MAX == 0x3ffffu);
static_assert(check_encode(0x00000u, DataFormat::Float32, tdma::TileSize::Tile32x32, 0x00000u, 16u, 16u, 4u));
static_assert(check_encode(0x12345u, DataFormat::Float16_b, tdma::TileSize::Face16x16, 0x12345u, 16u, 16u, 1u));
static_assert(check_encode(0x00100u, DataFormat::Fp8R, tdma::TileSize::Face8x16, 0x001ffu, 16u, 8u, 1u));
static_assert(check_encode(0x00200u, DataFormat::MxFp4, tdma::TileSize::Face4x16, 0x00300u, 16u, 4u, 1u));
static_assert(check_encode(0x00400u, DataFormat::MxInt8, tdma::TileSize::Face2x16, 0x00000u, 16u, 2u, 1u));
static_assert(check_encode(0x3ffffu, DataFormat::UInt4, tdma::TileSize::Face1x16, 0x3ffffu, 16u, 1u, 1u));
static_assert(!tdma::is_valid({0x0u, DataFormat::MxFp8P, tdma::TileSize::Face1x16, 0x0u}));
static_assert(!tdma::is_valid({0x0u, DataFormat::MxInt2, tdma::TileSize::Face1x16, 0x0u}));
static_assert(!tdma::is_valid({0x40000u, DataFormat::Float32, tdma::TileSize::Tile32x32, 0x0u}));

// All 20 hardware-legal Quasar L1 DataFormats accepted.
constexpr DataFormat legal_l1_formats[] = {
    DataFormat::Float32, DataFormat::Float16, DataFormat::MxInt8, DataFormat::MxInt4, DataFormat::Tf32, DataFormat::Float16_b, DataFormat::Int32,
    DataFormat::Int16,   DataFormat::Fp8R,    DataFormat::MxInt2, DataFormat::Int8,   DataFormat::Fp8P, DataFormat::UInt8,     DataFormat::MxFp8R,
    DataFormat::MxFp6R,  DataFormat::MxFp8P,  DataFormat::MxFp6P, DataFormat::MxFp4,  DataFormat::Int4, DataFormat::UInt4,
};

constexpr bool all_legal_formats_valid()
{
    for (const DataFormat fmt : legal_l1_formats)
    {
        if (!tdma::is_valid_l1_format(fmt))
        {
            return false;
        }
    }
    return true;
}

static_assert(all_legal_formats_valid());

// Src-only 2x formats and SW sentinels are rejected.
static_assert(!tdma::is_valid_l1_format(DataFormat::MxFp4_2x_A));
static_assert(!tdma::is_valid_l1_format(DataFormat::MxFp4_2x_B));
static_assert(!tdma::is_valid_l1_format(DataFormat::Int8_2x));
static_assert(!tdma::is_valid_l1_format(DataFormat::UInt8_2x));
static_assert(!tdma::is_valid_l1_format(DataFormat::UInt16));
static_assert(!tdma::is_valid_l1_format(DataFormat::automatic));
static_assert(!tdma::is_valid_l1_format(DataFormat::Invalid));

//--- write-id-forged.cpp
#include "hal/tdma.h"

void probe()
{
    hal::tdma::buffer_descriptor<32>.write({});
}

//--- base-addr-oob.cpp
#include "hal/tdma.h"

extern "C" void probe()
{
    hal::tdma::buffer_descriptor<0>.write({.l1_base_addr_16b = 0x40000u});
}

//--- limit-addr-oob.cpp
#include "hal/tdma.h"

extern "C" void probe()
{
    hal::tdma::buffer_descriptor<0>.write({.l1_base_addr_16b = 0x100u, .l1_limit_addr_16b = 0x40000u});
}

//--- limit-below-base.cpp
#include "hal/tdma.h"

extern "C" void probe()
{
    hal::tdma::buffer_descriptor<0>.write({.l1_base_addr_16b = 0x200u, .l1_limit_addr_16b = 0x100u});
}

//--- write-base-addr-oob.cpp
#include "hal/tdma.h"

extern "C" void probe()
{
    hal::tdma::buffer_descriptor<0>.write_base_addr(0x40000u);
}

//--- write-limit-addr-oob.cpp
#include "hal/tdma.h"

extern "C" void probe()
{
    hal::tdma::buffer_descriptor<0>.write_limit_addr(0x40000u);
}

//--- write-format-invalid.cpp
#include "hal/tdma.h"

extern "C" void probe()
{
    hal::tdma::buffer_descriptor<0>.write_format(DataFormat::MxFp4_2x_A);
}

//--- write-tile-size-forged.cpp
#include "hal/tdma.h"

extern "C" void probe()
{
    hal::tdma::buffer_descriptor<0>.write_tile_size(static_cast<hal::tdma::TileSize>(6));
}

//--- encode-limit-below-base.cpp
#include "hal/tdma.h"

constexpr auto bad = hal::tdma::encode({.l1_base_addr_16b = 0x200u, .l1_limit_addr_16b = 0x1ffu});

//--- encode-src-only-2x-format.cpp
#include "hal/tdma.h"

constexpr auto bad = hal::tdma::encode({.format = DataFormat::MxFp4_2x_A});

//--- encode-uint16-format.cpp
#include "hal/tdma.h"

constexpr auto bad = hal::tdma::encode({.format = DataFormat::UInt16});

//--- encode-invalid-format.cpp
#include "hal/tdma.h"

constexpr auto bad = hal::tdma::encode({.format = DataFormat::Invalid});

//--- encode-forged-tile-size.cpp
#include "hal/tdma.h"

constexpr auto bad = hal::tdma::encode({.tile_size = static_cast<hal::tdma::TileSize>(6)});

//--- encode-face1x16-mx.cpp
#include "hal/tdma.h"

constexpr auto bad = hal::tdma::encode({.format = DataFormat::MxFp4, .tile_size = hal::tdma::TileSize::Face1x16});

//--- tile-dims-forged.cpp
#include "hal/tdma.h"

constexpr auto bad = hal::tdma::tile_dims(static_cast<hal::tdma::TileSize>(6));

//--- write-base-addr-rvwrcfg.cpp
#include "hal/tdma.h"

void probe()
{
    hal::tdma::buffer_descriptor<0>.write_base_addr<hal::cfg::Access::RvWrcfg>(0x100u);
}

//--- write-limit-addr-rvwrcfg.cpp
#include "hal/tdma.h"

void probe()
{
    hal::tdma::buffer_descriptor<0>.write_limit_addr<hal::cfg::Access::RvWrcfg>(0x100u);
}

//--- write-format-rvwrcfg.cpp
#include "hal/tdma.h"

void probe()
{
    hal::tdma::buffer_descriptor<0>.write_format<hal::cfg::Access::RvWrcfg>(DataFormat::Float32);
}

//--- write-tile-size-rvwrcfg.cpp
#include "hal/tdma.h"

void probe()
{
    hal::tdma::buffer_descriptor<0>.write_tile_size<hal::cfg::Access::RvWrcfg>(hal::tdma::TileSize::Tile32x32);
}
