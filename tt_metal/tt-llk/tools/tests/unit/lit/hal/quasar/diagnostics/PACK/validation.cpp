// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Positive standalone inclusion + constexpr bit-exact parity across all 15 pack opcodes (14 PACR* + RV_PACR):
// RUN: %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/positive.cpp
//
// Template static_assert rejections:
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/forged-engine.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ENGINE
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/forged-dvalid.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_DVALID
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/forged-stride-mode.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_STRIDE_MODE
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/packer1-untilize.cpp 2>&1 | FileCheck %s --check-prefix=UNTILIZE_PACKER0_ONLY
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/untilize-forged-reset.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_UNTILIZE_RESET
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/untilize-srcz-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_UNTILIZE_SRCZ
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/untilize-dstz-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_UNTILIZE_DSTZ
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/rv-packer1-untilize.cpp 2>&1 | FileCheck %s --check-prefix=RV_UNTILIZE_PACKER0_ONLY
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/rv-packer1-untilize-inc.cpp 2>&1 | FileCheck %s --check-prefix=RV_UNTILIZE_PACKER0_ONLY
//
// Compile-time value-range & format-conversion rejections (with -UENABLE_LLK_ASSERT):
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/bd-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/tile-src-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/tile-dst-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/face-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/face-src-step-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/face-dst-step-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/stride-row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/stride-tile-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/stride-src-row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/stride-inc-step-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-src-row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-l1-addr-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-l1-base-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-stride-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-inc-src-row.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-untilize-inc-src-row.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-fp16-to-fp32.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-fp16-to-tf32.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-tf32-src.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-int16-to-int8.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-int32-to-int16.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-int8-to-uint8.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-cross-domain.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-uint16-dst.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-mx-1x16.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-bad-dst-fmt.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE

// INVALID_ENGINE: error: static assertion failed: Pack Engine must be Packer0 or Packer1
// INVALID_DVALID: error: static assertion failed: Pack DataValid must be Keep or Clear
// INVALID_STRIDE_MODE: error: static assertion failed: PACR_STRIDE StrideSrcRowMode must be Offset or Increment
// UNTILIZE_PACKER0_ONLY: error: static assertion failed: PACR_UNTILIZE only supports Packer0 (Dest -> L1)
// INVALID_UNTILIZE_RESET: error: static assertion failed: PACR_UNTILIZE ZCounterReset must be None, SrcZ, DstZ, or Both
// INVALID_UNTILIZE_SRCZ: error: static assertion failed: PACR_UNTILIZE SrcZInc must be in [0, 3]
// INVALID_UNTILIZE_DSTZ: error: static assertion failed: PACR_UNTILIZE DstZInc must be in [0, 3]
// RV_UNTILIZE_PACKER0_ONLY: error: static assertion failed: RV_PACR untilize only supports Packer0 (Dest -> L1)
// COMPILE_TIME_REQUIRE: error: call to '{{.*}}fail_compile_time{{.*}}' declared with attribute error: HAL requirement violated by a compile-time constant
// clang-format on

//--- positive.cpp
#include <cstdint>
#include <type_traits>

#include "ckernel_ops.h"
#include "hal/pack.h"

namespace pack = hal::pack;
namespace tdma = hal::tdma;

// Engine identity, counter handles, and zero-size guarantees.
static_assert(pack::Packer0.engine() == pack::Engine::Packer0);
static_assert(pack::Packer1.engine() == pack::Engine::Packer1);
static_assert(std::is_same_v<decltype(pack::Packer0.counters()), tdma::counters::Handle<tdma::counters::Target::Packer0>>);
static_assert(std::is_same_v<decltype(pack::Packer1.counters()), tdma::counters::Handle<tdma::counters::Target::Packer1>>);
static_assert(sizeof(pack::Packer0) == 1u);
static_assert(sizeof(pack::Packer1) == 1u);

// Exact count check: hardware packer gasket supports exactly 44 (src_format, dst_format) pairs.
constexpr std::uint32_t count_legal_pack_conversions()
{
    std::uint32_t count = 0u;
    for (std::uint32_t s = 0u; s < 32u; ++s)
    {
        for (std::uint32_t d = 0u; d < 32u; ++d)
        {
            if (pack::detail::is_valid_pack_conversion(static_cast<DataFormat>(s), static_cast<DataFormat>(d)))
            {
                ++count;
            }
        }
    }
    return count;
}

static_assert(count_legal_pack_conversions() == 44u);

// 12 regular transfer opcodes (2 engines x 6 opcodes) bit-exact parity against TT_OP_PACR*.
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().tile<pack::DataValid::Clear>(tdma::buffer_descriptor<31>, {.src_tile = 511u, .dst_tile = 255u})) ==
    TT_OP_PACR0_TILE(255u, 511u, 31u, 1u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().tile_inc<pack::DataValid::Keep>(tdma::buffer_descriptor<1>, {.src_tile = 33u, .dst_tile = 17u})) ==
    TT_OP_PACR0_TILE_INC(17u, 33u, 1u, 0u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().face<pack::DataValid::Clear>(
        tdma::buffer_descriptor<2>, {.src_face = 3u, .dst_face = 2u, .src_tile_inc = tdma::RegTileStep::Step4, .dst_tile_inc = tdma::L1TileStep::Step64})) ==
    TT_OP_PACR0_FACE(2u, 3u, 7u, 3u, 2u, 1u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().face_inc<pack::DataValid::Keep>(
        tdma::buffer_descriptor<3>, {.src_face = 1u, .dst_face = 3u, .src_tile_inc = tdma::RegTileStep::Step2, .dst_tile_inc = tdma::L1TileStep::Step16})) ==
    TT_OP_PACR0_FACE_INC(3u, 1u, 5u, 2u, 3u, 0u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().row<pack::DataValid::Clear>(
        tdma::buffer_descriptor<4>,
        {.src_row = 15u, .dst_row = 14u, .src_face = 2u, .dst_face = 1u, .src_tile_inc = tdma::RegTileStep::Step1, .dst_tile_inc = tdma::L1TileStep::Step8})) ==
    TT_OP_PACR0_ROW(14u, 15u, 1u, 2u, 4u, 1u, 4u, 1u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().row_inc<pack::DataValid::Keep>(
        tdma::buffer_descriptor<5>, {.src_row = 9u, .dst_row = 6u, .src_face = 3u, .dst_face = 0u})) == TT_OP_PACR0_ROW_INC(6u, 9u, 0u, 3u, 0u, 0u, 5u, 0u));

static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().tile<pack::DataValid::Keep>(tdma::buffer_descriptor<8>, {.src_tile = 20u, .dst_tile = 10u})) ==
    TT_OP_PACR1_TILE(10u, 20u, 8u, 0u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().tile_inc<pack::DataValid::Clear>(tdma::buffer_descriptor<9>, {.src_tile = 2u, .dst_tile = 1u})) ==
    TT_OP_PACR1_TILE_INC(1u, 2u, 9u, 1u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().face<pack::DataValid::Keep>(tdma::buffer_descriptor<10>, {.src_face = 2u, .dst_face = 1u})) ==
    TT_OP_PACR1_FACE(1u, 2u, 0u, 0u, 10u, 0u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().face_inc<pack::DataValid::Clear>(tdma::buffer_descriptor<11>, {.src_face = 1u, .dst_face = 0u})) ==
    TT_OP_PACR1_FACE_INC(0u, 1u, 0u, 0u, 11u, 1u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().row<pack::DataValid::Keep>(
        tdma::buffer_descriptor<12>, {.src_row = 5u, .dst_row = 4u, .src_face = 1u, .dst_face = 2u})) == TT_OP_PACR1_ROW(4u, 5u, 2u, 1u, 0u, 0u, 12u, 0u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().row_inc<pack::DataValid::Clear>(tdma::buffer_descriptor<13>, {.src_row = 3u, .dst_row = 2u})) ==
    TT_OP_PACR1_ROW_INC(2u, 3u, 0u, 0u, 0u, 0u, 13u, 1u));

// PACR_STRIDE (both engines, both TileIdxInc, both StrideSrcRowMode) & PACR_UNTILIZE.
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().stride<pack::DataValid::Keep, pack::StrideSrcRowMode::Offset>(
        tdma::buffer_descriptor<6>, {.l1_row = 63u, .l1_tile = 7u, .src_row_mul4 = 63u})) == TT_OP_PACR_STRIDE(63u, 0u, 7u, 0u, 63u, 6u, 0u, 0u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().stride_inc<pack::DataValid::Clear, pack::StrideSrcRowMode::Increment>(
        tdma::buffer_descriptor<7>, {.l1_row = 12u, .l1_tile_inc = tdma::StrideTileStep::Step128, .src_row_mul4 = 0u})) ==
    TT_OP_PACR_STRIDE(0u, 1u, 7u, 1u, 12u, 7u, 0u, 1u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().stride<pack::DataValid::Clear, pack::StrideSrcRowMode::Increment>(
        tdma::buffer_descriptor<14>, {.l1_row = 2u, .l1_tile = 3u, .src_row_mul4 = 8u})) == TT_OP_PACR_STRIDE(8u, 1u, 3u, 0u, 2u, 14u, 1u, 1u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().stride_inc<pack::DataValid::Keep, pack::StrideSrcRowMode::Offset>(
        tdma::buffer_descriptor<15>, {.l1_row = 16u, .l1_tile_inc = tdma::StrideTileStep::Step1, .src_row_mul4 = 4u})) ==
    TT_OP_PACR_STRIDE(4u, 0u, 0u, 1u, 16u, 15u, 1u, 0u));

static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().untilize<pack::DataValid::Clear, tdma::ZCounterReset::None, 3u, 2u>(tdma::buffer_descriptor<0>)) ==
    TT_OP_PACR_UNTILIZE(0u, 0u, 2u, 3u, 0u, 0u, 1u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().untilize<pack::DataValid::Keep, tdma::ZCounterReset::Both, 1u, 0u>(tdma::buffer_descriptor<31>)) ==
    TT_OP_PACR_UNTILIZE(0u, 3u, 0u, 1u, 0u, 31u, 0u));

// RV_PACR 3-word bitfield encoding (direct/inc whole-tile and direct/inc untilize).
constexpr pack::detail::RvWords rv_untilize_inc_w = pack::detail::encode_rv_untilize<pack::Engine::Packer0, pack::DataValid::Clear, true>(pack::RvUntilize {
    .l1_base_addr_16b = 0x12345u,
    .l1_row_offset    = 0x2abcdu,
    .src_format       = DataFormat::Float32,
    .dst_format       = DataFormat::MxFp4,
    .untilize_stride  = 0xbeefu,
    .inc_src          = true,
    .inc_dst          = false,
});
static_assert(rv_untilize_inc_w.word0 == ((0x2abcdu << 11u) | 1u));
static_assert(
    rv_untilize_inc_w.word1 == ((0xbeefu << 16u) | (static_cast<std::uint32_t>(DataFormat::Float32) << 8u) | static_cast<std::uint32_t>(DataFormat::MxFp4)));
static_assert(rv_untilize_inc_w.word2 == ((0u << 26u) | (1u << 25u) | (1u << 24u) | (1u << 23u) | (0u << 20u) | (0x12345u << 2u) | 0u));

constexpr pack::detail::RvWords rv_untilize_direct_w = pack::detail::encode_rv_untilize<pack::Engine::Packer0, pack::DataValid::Keep, false>(pack::RvUntilize {
    .l1_base_addr_16b = 0x400u,
    .l1_row_offset    = 0x10u,
    .src_row          = 0x20u,
    .src_format       = DataFormat::Int32,
    .dst_format       = DataFormat::UInt8,
    .untilize_stride  = 0x80u,
});
static_assert(rv_untilize_direct_w.word0 == ((0x10u << 11u) | (0x20u << 1u)));
static_assert(
    rv_untilize_direct_w.word1 == ((0x80u << 16u) | (static_cast<std::uint32_t>(DataFormat::Int32) << 8u) | static_cast<std::uint32_t>(DataFormat::UInt8)));
static_assert(rv_untilize_direct_w.word2 == ((1u << 23u) | (0x400u << 2u) | 0u));

constexpr pack::detail::RvWords rv_tile_w = pack::detail::encode_rv_tile<pack::Engine::Packer0, pack::DataValid::Keep, false>(pack::RvTile {
    .l1_addr_16b = 0x200u,
    .src_row     = 16u,
    .src_format  = DataFormat::Float32,
    .dst_format  = DataFormat::Tf32,
    .tile_size   = tdma::TileSize::Face8x16,
});
static_assert(rv_tile_w.word0 == ((0x200u << 11u) | (16u << 1u)));
static_assert(rv_tile_w.word1 == ((static_cast<std::uint32_t>(DataFormat::Float32) << 8u) | static_cast<std::uint32_t>(DataFormat::Tf32)));
static_assert(rv_tile_w.word2 == ((2u << 20u) | 0u));

constexpr pack::detail::RvWords rv_inc_w = pack::detail::encode_rv_tile<pack::Engine::Packer1, pack::DataValid::Clear, true>(pack::RvTile {
    .l1_addr_16b = 0x100u,
    .src_format  = DataFormat::Float16,
    .dst_format  = DataFormat::Fp8P,
    .tile_size   = tdma::TileSize::Face16x16,
    .inc_src     = false,
    .inc_dst     = true,
});
static_assert(rv_inc_w.word0 == 1u);
static_assert(rv_inc_w.word1 == ((static_cast<std::uint32_t>(DataFormat::Float16) << 8u) | static_cast<std::uint32_t>(DataFormat::Fp8P)));
static_assert(rv_inc_w.word2 == ((1u << 26u) | (0u << 25u) | (1u << 24u) | (1u << 20u) | (0x100u << 2u) | 1u));

//--- forged-engine.cpp
#include "hal/pack.h"

void probe()
{
    (void)hal::pack::packer<static_cast<hal::pack::Engine>(2u)>;
}

//--- forged-dvalid.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer0.tile<static_cast<hal::pack::DataValid>(2u)>(hal::tdma::buffer_descriptor<0>);
}

//--- forged-stride-mode.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer0.stride<hal::pack::DataValid::Clear, static_cast<hal::pack::StrideSrcRowMode>(2u)>(hal::tdma::buffer_descriptor<0>);
}

//--- packer1-untilize.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer1.untilize<hal::pack::DataValid::Clear>(hal::tdma::buffer_descriptor<0>);
}

//--- untilize-forged-reset.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer0.untilize<hal::pack::DataValid::Clear, static_cast<hal::tdma::ZCounterReset>(4u)>(hal::tdma::buffer_descriptor<0>);
}

//--- untilize-srcz-oob.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer0.untilize<hal::pack::DataValid::Clear, hal::tdma::ZCounterReset::None, 4u, 0u>(hal::tdma::buffer_descriptor<0>);
}

//--- untilize-dstz-oob.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer0.untilize<hal::pack::DataValid::Keep, hal::tdma::ZCounterReset::None, 0u, 4u>(hal::tdma::buffer_descriptor<0>);
}

//--- rv-packer1-untilize.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer1.rv_untilize<hal::pack::DataValid::Keep>({});
}

//--- rv-packer1-untilize-inc.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer1.rv_untilize_inc<hal::pack::DataValid::Keep>({});
}

//--- bd-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.tile<hal::pack::DataValid::Clear>(static_cast<hal::tdma::BufferDescriptorId>(32u));
}

//--- tile-src-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.tile<hal::pack::DataValid::Clear>(hal::tdma::buffer_descriptor<0>, {.src_tile = 512u});
}

//--- tile-dst-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.tile<hal::pack::DataValid::Clear>(hal::tdma::buffer_descriptor<0>, {.dst_tile = 256u});
}

//--- face-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer1.face<hal::pack::DataValid::Keep>(hal::tdma::buffer_descriptor<0>, {.src_face = 4u});
}

//--- face-src-step-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer1.face<hal::pack::DataValid::Keep>(hal::tdma::buffer_descriptor<0>, {.src_tile_inc = static_cast<hal::tdma::RegTileStep>(4u)});
}

//--- face-dst-step-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer1.face<hal::pack::DataValid::Keep>(hal::tdma::buffer_descriptor<0>, {.dst_tile_inc = static_cast<hal::tdma::L1TileStep>(8u)});
}

//--- row-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer1.row<hal::pack::DataValid::Clear>(hal::tdma::buffer_descriptor<0>, {.dst_row = 16u});
}

//--- stride-row-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.stride<hal::pack::DataValid::Clear>(hal::tdma::buffer_descriptor<0>, {.l1_row = 64u});
}

//--- stride-tile-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.stride<hal::pack::DataValid::Clear>(hal::tdma::buffer_descriptor<0>, {.l1_tile = 8u});
}

//--- stride-src-row-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.stride<hal::pack::DataValid::Clear>(hal::tdma::buffer_descriptor<0>, {.src_row_mul4 = 64u});
}

//--- stride-inc-step-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.stride_inc<hal::pack::DataValid::Clear>(hal::tdma::buffer_descriptor<0>, {.l1_tile_inc = static_cast<hal::tdma::StrideTileStep>(8u)});
}

//--- rv-src-row-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep>(hal::pack::RvTile {.src_row = 1024u});
}

//--- rv-l1-addr-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep>(hal::pack::RvTile {.l1_addr_16b = hal::tdma::RV_L1_ADDR_16B_MAX + 1u});
}

//--- rv-l1-base-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack_inc<hal::pack::DataValid::Keep>(hal::pack::RvTile {.l1_addr_16b = hal::tdma::RV_L1_ADDR_16B_MAX + 1u});
}

//--- rv-stride-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_untilize<hal::pack::DataValid::Keep>(hal::pack::RvUntilize {.untilize_stride = hal::tdma::RV_STRIDE_MAX + 1u});
}

//--- rv-inc-src-row.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack_inc<hal::pack::DataValid::Keep>(hal::pack::RvTile {.src_row = 4u});
}

//--- rv-untilize-inc-src-row.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_untilize_inc<hal::pack::DataValid::Keep>(hal::pack::RvUntilize {.src_row = 4u});
}

//--- rv-fp16-to-fp32.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep>(hal::pack::RvTile {.src_format = DataFormat::Float16_b, .dst_format = DataFormat::Float32});
}

//--- rv-fp16-to-tf32.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep>(hal::pack::RvTile {.src_format = DataFormat::Float16, .dst_format = DataFormat::Tf32});
}

//--- rv-tf32-src.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep>(hal::pack::RvTile {.src_format = DataFormat::Tf32, .dst_format = DataFormat::Float16_b});
}

//--- rv-int16-to-int8.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep>(hal::pack::RvTile {.src_format = DataFormat::Int16, .dst_format = DataFormat::Int8});
}

//--- rv-int32-to-int16.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep>(hal::pack::RvTile {.src_format = DataFormat::Int32, .dst_format = DataFormat::Int16});
}

//--- rv-int8-to-uint8.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep>(hal::pack::RvTile {.src_format = DataFormat::Int8, .dst_format = DataFormat::UInt8});
}

//--- rv-cross-domain.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep>(hal::pack::RvTile {.src_format = DataFormat::Float32, .dst_format = DataFormat::Int32});
}

//--- rv-uint16-dst.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep>(hal::pack::RvTile {.src_format = DataFormat::Int32, .dst_format = DataFormat::UInt16});
}

//--- rv-mx-1x16.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep>(
        hal::pack::RvTile {.src_format = DataFormat::Float32, .dst_format = DataFormat::MxFp4, .tile_size = hal::tdma::TileSize::Face1x16});
}

//--- rv-bad-dst-fmt.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep>(hal::pack::RvTile {.dst_format = DataFormat::Invalid});
}
