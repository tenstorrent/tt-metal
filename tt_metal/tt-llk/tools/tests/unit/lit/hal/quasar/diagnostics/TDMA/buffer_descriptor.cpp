// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Positive constexpr encoding parity for all 6 TileSize values and all 20 legal L1 DataFormats:
// RUN: %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/positive.cpp
//
// Slot and layout are fixed, even when addresses are not known until runtime.
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/write-id-forged.cpp 2>&1 | FileCheck %s --check-prefix=ID_OOB
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/nonconstant.cpp 2>&1 | FileCheck %s --check-prefix=NONCONSTANT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/retired.cpp 2>&1 | FileCheck %s --check-prefix=RETIRED
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/write-format-invalid.cpp 2>&1 | FileCheck %s --check-prefix=FORMAT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/write-tile-size-forged.cpp 2>&1 | FileCheck %s --check-prefix=TILE_SIZE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/write-face1x16-mx.cpp 2>&1 | FileCheck %s --check-prefix=FACE1X16_MX
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/layout-face1x16-mx.cpp 2>&1 | FileCheck %s --check-prefix=FACE1X16_MX
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/encode-src-only-2x-format.cpp 2>&1 | FileCheck %s --check-prefix=FORMAT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/encode-uint16-format.cpp 2>&1 | FileCheck %s --check-prefix=FORMAT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/encode-invalid-format.cpp 2>&1 | FileCheck %s --check-prefix=FORMAT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/encode-forged-tile-size.cpp 2>&1 | FileCheck %s --check-prefix=TILE_SIZE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/encode-face1x16-mx.cpp 2>&1 | FileCheck %s --check-prefix=FACE1X16_MX
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/tile-dims-forged.cpp 2>&1 | FileCheck %s --check-prefix=TILE_SIZE
//
// Live address bounds (compile-time require & constexpr rejection):
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/base-addr-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/limit-addr-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/limit-below-base.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/write-base-addr-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/write-limit-addr-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/encode-limit-below-base.cpp 2>&1 | FileCheck %s --check-prefix=CONSTEXPR_LIMIT
//
// Shared byte 2 hazard: RvWrcfg cannot update partial fields sharing byte 2 of word 0 or word 1:
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/write-base-addr-rvwrcfg.cpp 2>&1 | FileCheck %s --check-prefix=RV_PARTIAL_BYTE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/write-limit-addr-rvwrcfg.cpp 2>&1 | FileCheck %s --check-prefix=RV_PARTIAL_BYTE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/write-layout-rvwrcfg.cpp 2>&1 | FileCheck %s --check-prefix=RV_PARTIAL_BYTE

// ID_OOB: error: static assertion failed: BufferDescriptor index must be in [0, 31]
// NONCONSTANT: error: 'slot' is not a constant expression
// NONCONSTANT: error: 'format' is not a constant expression
// NONCONSTANT: error: 'size' is not a constant expression
// NONCONSTANT: error: 'format' is not a constant expression
// NONCONSTANT: error: 'size' is not a constant expression
// NONCONSTANT: error: 'layout' is not a constant expression
// RETIRED: error: no matching function for call to {{.*}}write(
// RETIRED: error: no matching function for call to {{.*}}encode(
// RETIRED: error: {{.*}}has no member named 'write_format'
// RETIRED: error: {{.*}}has no member named 'write_tile_size'
// FORMAT: error: static assertion failed: BufferDescriptor format must be a valid Quasar L1 DataFormat
// TILE_SIZE: error: static assertion failed: BufferDescriptor tile_size must be a valid hal::tdma::TileSize
// FACE1X16_MX: error: static assertion failed: BufferDescriptor TileSize::Face1x16 is not valid with MX formats
// COMPILE_TIME_REQUIRE: error: call to '{{.*}}fail_compile_time{{.*}}' declared with attribute error: HAL requirement violated by a compile-time constant
// CONSTEXPR_LIMIT: in 'constexpr' expansion of 'hal::detail::require({{.*}}"BufferDescriptor non-zero l1_limit_addr_16b must be >= l1_base_addr_16b"))'
// CONSTEXPR_LIMIT: error: '__builtin_trap()' is not a constant expression
// RV_PARTIAL_BYTE: error: static assertion failed: Access::RvWrcfg field writes require whole-byte masks; use Access::TensixCfgUnit or rv_write32
// clang-format on

//--- positive.cpp
#include <array>
#include <cstdint>
#include <type_traits>

#include "cfg_defines.h"
#include "hal/tdma.h"

namespace tdma = hal::tdma;

static_assert(tdma::buffer_descriptor<0>.id() == tdma::BufferDescriptorId {0u});
static_assert(tdma::buffer_descriptor<31>.id() == tdma::BufferDescriptorId {31u});
static_assert(tdma::buffer_descriptor<16>.id() == tdma::BufferDescriptorId {16u});
static_assert(!std::is_convertible_v<decltype(tdma::buffer_descriptor<7>), tdma::BufferDescriptorId>);

constexpr std::array<std::uint32_t, 3> expected_words(
    const std::uint32_t base, const DataFormat format, const std::uint32_t limit, const std::uint32_t x, const std::uint32_t y, const std::uint32_t z)
{
    return {
        (base << BUFFER_DESCRIPTOR_TABLE_REG0_L1_BASE_ADDR_SHAMT) | (static_cast<std::uint32_t>(format) << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_FORMAT_SHAMT),
        (limit << BUFFER_DESCRIPTOR_TABLE_REG0_L1_LIMIT_ADDR_SHAMT) | (x << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_X_DIM_SHAMT),
        (y << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_Y_DIM_SHAMT) | (z << BUFFER_DESCRIPTOR_TABLE_REG0_TILE_Z_DIM_SHAMT),
    };
}

template <DataFormat Format, tdma::TileSize Size>
constexpr bool check_encode(const std::uint32_t base, const std::uint32_t limit, const std::uint32_t x, const std::uint32_t y, const std::uint32_t z)
{
    constexpr tdma::BufferLayout layout {Format, Size};
    constexpr auto dims = tdma::tile_dims<Size>();
    const auto words    = tdma::encode<layout>({base, limit});
    const auto exp      = expected_words(base, Format, limit, x, y, z);
    return dims.x == x && dims.y == y && dims.z == z && words[0] == exp[0] && words[1] == exp[1] && words[2] == exp[2];
}

// All 6 hardware-legal {X, Y, Z} tile sizes, including max 4 MiB L1 16B line (0x3ffff) and limit == base.
static_assert(tdma::L1_ADDR_16B_MAX == 0x3ffffu);
static_assert(check_encode<DataFormat::Float32, tdma::TileSize::Tile32x32>(0x00000u, 0x00000u, 16u, 16u, 4u));
static_assert(check_encode<DataFormat::Float16_b, tdma::TileSize::Face16x16>(0x12345u, 0x12345u, 16u, 16u, 1u));
static_assert(check_encode<DataFormat::Fp8R, tdma::TileSize::Face8x16>(0x00100u, 0x001ffu, 16u, 8u, 1u));
static_assert(check_encode<DataFormat::MxFp4, tdma::TileSize::Face4x16>(0x00200u, 0x00300u, 16u, 4u, 1u));
static_assert(check_encode<DataFormat::MxInt8, tdma::TileSize::Face2x16>(0x00400u, 0x00000u, 16u, 2u, 1u));
static_assert(check_encode<DataFormat::UInt4, tdma::TileSize::Face1x16>(0x3ffffu, 0x3ffffu, 16u, 1u, 1u));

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
    hal::tdma::buffer_descriptor<32>.write<hal::tdma::BufferLayout {}>({});
}

//--- nonconstant.cpp
#include "hal/tdma.h"

namespace tdma = hal::tdma;

void probe(std::uint32_t slot, DataFormat format, tdma::TileSize size, tdma::BufferLayout layout, tdma::BufferAddresses addresses)
{
    (void)tdma::buffer_descriptor<slot>;
    tdma::buffer_descriptor<0>.write<tdma::BufferLayout {format, tdma::TileSize::Tile32x32}>(addresses);
    tdma::buffer_descriptor<0>.write<tdma::BufferLayout {DataFormat::Float32, size}>(addresses);
    (void)tdma::encode<tdma::BufferLayout {format, tdma::TileSize::Tile32x32}>(addresses);
    (void)tdma::encode<tdma::BufferLayout {DataFormat::Float32, size}>(addresses);
    tdma::buffer_descriptor<0>.write_layout<layout>();
}

//--- retired.cpp
#include "hal/tdma.h"

void probe(DataFormat format, hal::tdma::TileSize size)
{
    constexpr auto slot = hal::tdma::buffer_descriptor<0>;
    slot.write({0u, format, size, 0u});
    (void)hal::tdma::encode({0u, format, size, 0u});
    slot.write_format(format);
    slot.write_tile_size(size);
}

//--- base-addr-oob.cpp
#include "hal/tdma.h"

extern "C" void probe()
{
    hal::tdma::buffer_descriptor<0>.write<hal::tdma::BufferLayout {}>({0x40000u});
}

//--- limit-addr-oob.cpp
#include "hal/tdma.h"

extern "C" void probe()
{
    hal::tdma::buffer_descriptor<0>.write<hal::tdma::BufferLayout {}>({0x100u, 0x40000u});
}

//--- limit-below-base.cpp
#include "hal/tdma.h"

extern "C" void probe()
{
    hal::tdma::buffer_descriptor<0>.write<hal::tdma::BufferLayout {}>({0x200u, 0x100u});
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
    hal::tdma::buffer_descriptor<0>.write_layout<hal::tdma::BufferLayout {DataFormat::MxFp4_2x_A}>();
}

//--- write-tile-size-forged.cpp
#include "hal/tdma.h"

extern "C" void probe()
{
    constexpr hal::tdma::BufferLayout layout {DataFormat::Float32, static_cast<hal::tdma::TileSize>(6)};
    hal::tdma::buffer_descriptor<0>.write_layout<layout>();
}

//--- write-face1x16-mx.cpp
#include "hal/tdma.h"

void probe(hal::tdma::BufferAddresses addresses)
{
    constexpr hal::tdma::BufferLayout layout {DataFormat::MxFp8P, hal::tdma::TileSize::Face1x16};
    hal::tdma::buffer_descriptor<0>.write<layout, hal::cfg::Access::TensixCfgUnit>(addresses);
}

//--- layout-face1x16-mx.cpp
#include "hal/tdma.h"

void probe()
{
    constexpr hal::tdma::BufferLayout layout {DataFormat::MxInt2, hal::tdma::TileSize::Face1x16};
    hal::tdma::buffer_descriptor<0>.write_layout<layout>();
}

//--- encode-limit-below-base.cpp
#include "hal/tdma.h"

constexpr auto bad = hal::tdma::encode<hal::tdma::BufferLayout {}>({0x200u, 0x1ffu});

//--- encode-src-only-2x-format.cpp
#include "hal/tdma.h"

constexpr auto bad = hal::tdma::encode<hal::tdma::BufferLayout {DataFormat::MxFp4_2x_A}>({});

//--- encode-uint16-format.cpp
#include "hal/tdma.h"

constexpr auto bad = hal::tdma::encode<hal::tdma::BufferLayout {DataFormat::UInt16}>({});

//--- encode-invalid-format.cpp
#include "hal/tdma.h"

constexpr auto bad = hal::tdma::encode<hal::tdma::BufferLayout {DataFormat::Invalid}>({});

//--- encode-forged-tile-size.cpp
#include "hal/tdma.h"

constexpr hal::tdma::BufferLayout layout {DataFormat::Float32, static_cast<hal::tdma::TileSize>(6)};
constexpr auto bad = hal::tdma::encode<layout>({});

//--- encode-face1x16-mx.cpp
#include "hal/tdma.h"

constexpr hal::tdma::BufferLayout layout {DataFormat::MxFp4, hal::tdma::TileSize::Face1x16};
constexpr auto bad = hal::tdma::encode<layout>({});

//--- tile-dims-forged.cpp
#include "hal/tdma.h"

constexpr auto bad = hal::tdma::tile_dims<static_cast<hal::tdma::TileSize>(6)>();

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

//--- write-layout-rvwrcfg.cpp
#include "hal/tdma.h"

void probe()
{
    hal::tdma::buffer_descriptor<0>.write_layout<hal::tdma::BufferLayout {}, hal::cfg::Access::RvWrcfg>();
}
