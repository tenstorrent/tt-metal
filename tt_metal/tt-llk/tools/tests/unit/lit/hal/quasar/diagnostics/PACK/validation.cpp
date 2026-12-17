// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Positive standalone inclusion + constexpr bit-exact parity across all 15 pack opcodes (14 PACR* + RV_PACR):
// RUN: %{quasar_tensix_diagnose} %{quasar_pack_thread} %t/positive.cpp
//
// Programmed fields must be checked even without optimization or runtime assertions.
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/bd-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_SLOT
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/face-oob.cpp 2>&1 | FileCheck %s --check-prefix=FACE_OFFSET
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/row-oob.cpp 2>&1 | FileCheck %s --check-prefix=ROW_OFFSET
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/face-src-step-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_SRC_STEP
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/face-dst-step-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_DST_STEP
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/stride-inc-step-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_STRIDE_STEP
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/invalid-schedule.cpp 2>&1 | FileCheck %s --check-prefix=SCHEDULE
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/runtime-config.cpp 2>&1 | FileCheck %s --check-prefix=RUNTIME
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
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/tile-src-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/tile-dst-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/stride-row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/stride-tile-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/stride-src-row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-src-row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-l1-addr-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-l1-base-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -c %t/rv-stride-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -O0 %t/rv-inc-src-row.cpp 2>&1 | FileCheck %s --check-prefix=INC_ROW
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -O0 %t/rv-untilize-inc-src-row.cpp 2>&1 | FileCheck %s --check-prefix=INC_ROW
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-fp16-to-fp32.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-fp16-to-tf32.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-tf32-src.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-int16-to-int8.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-int32-to-int16.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-int8-to-uint8.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-cross-domain.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-uint16-dst.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-mx-1x16.cpp 2>&1 | FileCheck %s --check-prefix=RV_MX_SIZE
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-bad-dst-fmt.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-runtime.cpp 2>&1 | FileCheck %s --check-prefix=RV_RUNTIME
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-bad-size.cpp 2>&1 | FileCheck %s --check-prefix=RV_SIZE
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-untilize-size.cpp 2>&1 | FileCheck %s --check-prefix=RV_TRANSFORM_SIZE

// INVALID_SLOT: error: static assertion failed: BufferDescriptor index must be in [0, 31]
// FACE_OFFSET-DAG: error: static assertion failed: PACR FACE src_face must be in [0, 3]
// FACE_OFFSET-DAG: error: static assertion failed: PACR FACE dst_face must be in [0, 3]
// ROW_OFFSET-DAG: error: static assertion failed: PACR ROW src_row must be in [0, 15]
// ROW_OFFSET-DAG: error: static assertion failed: PACR ROW dst_row must be in [0, 15]
// ROW_OFFSET-DAG: error: static assertion failed: PACR ROW src_face must be in [0, 3]
// ROW_OFFSET-DAG: error: static assertion failed: PACR ROW dst_face must be in [0, 3]
// INVALID_SRC_STEP: error: static assertion failed: PACR FACE src_step must be a valid
// INVALID_DST_STEP: error: static assertion failed: PACR FACE dst_step must be a valid
// INVALID_STRIDE_STEP: error: static assertion failed: PACR_STRIDE tile_step must be a valid
// SCHEDULE-DAG: error: static assertion failed: PACR TILE src_tile increment must fit
// SCHEDULE-DAG: error: static assertion failed: PACR FACE dst_face increment must be in [0, 3]
// SCHEDULE-DAG: error: static assertion failed: PACR ROW src_row increment must be in [0, 15]
// SCHEDULE-DAG: error: static assertion failed: PACR_STRIDE src_row_inc must be in [0, 63]
// SCHEDULE-DAG: error: static assertion failed: PACR_STRIDE src_row_inc requires Increment mode
// RUNTIME-COUNT-4: error: no matching function for call to
// RUNTIME: error: no matching function for call to {{.*}}face<
// RUNTIME: error: no matching function for call to {{.*}}row<
// RUNTIME: error: no matching function for call to {{.*}}row_inc<
// RUNTIME: error: no matching function for call to {{.*}}face_inc<
// RUNTIME: error: no matching function for call to {{.*}}stride<
// RUNTIME: error: no matching function for call to {{.*}}stride_inc<
// RUNTIME: error: no matching function for call to {{.*}}untilize<
// RUNTIME-COUNT-2: error: no matching function for call to {{.*}}face<
// RUNTIME-COUNT-2: error: no matching function for call to {{.*}}row<
// RUNTIME-DAG: error: 'face_offset' is not a constant expression
// RUNTIME-DAG: error: 'row_offset' is not a constant expression
// INVALID_ENGINE: error: static assertion failed: Pack Engine must be Packer0 or Packer1
// INVALID_DVALID-COUNT-2: error: static assertion failed: Pack DataValid must be Keep or Clear
// INVALID_STRIDE_MODE: error: static assertion failed: PACR_STRIDE StrideSrcRowMode must be Offset or Increment
// UNTILIZE_PACKER0_ONLY: error: static assertion failed: PACR_UNTILIZE only supports Packer0 (Dest -> L1)
// INVALID_UNTILIZE_RESET: error: static assertion failed: PACR_UNTILIZE ZCounterReset must be None, SrcZ, DstZ, or Both
// INVALID_UNTILIZE_SRCZ: error: static assertion failed: PACR_UNTILIZE src_z_inc must be in [0, 3]
// INVALID_UNTILIZE_DSTZ: error: static assertion failed: PACR_UNTILIZE dst_z_inc must be in [0, 3]
// RV_CONVERSION: error: static assertion failed: RV_PACR (src_format, dst_format) pair is not a legal Quasar packer conversion
// RV_MX_SIZE: error: static assertion failed: RV transfer MX L1 formats cannot use TileSize::Face1x16
// RV_SIZE: error: static assertion failed: RV transfer tile_size must be a valid hal::tdma::TileSize
// RV_TRANSFORM_SIZE: error: static assertion failed: RV tilize and untilize require TileSize::Tile32x32
// RV_RUNTIME-DAG: error: 'src' is not a constant expression
// RV_RUNTIME-DAG: error: 'dst' is not a constant expression
// RV_RUNTIME-DAG: error: 'size' is not a constant expression
// RV_RUNTIME-DAG: error: 'inc_src' is not a constant expression
// RV_RUNTIME-DAG: error: 'inc_dst' is not a constant expression
// RV_RUNTIME-DAG: error: no matching function for call to {{.*}}rv_pack<
// RV_RUNTIME-DAG: error: no matching function for call to {{.*}}encode_rv_tile<
// RV_RUNTIME-DAG: error: no matching function for call to {{.*}}encode_rv_common<
// RV_RUNTIME-DAG: error: no matching function for call to {{.*}}rv_untilize_inc<
// RV_UNTILIZE_PACKER0_ONLY: error: static assertion failed: RV_PACR untilize only supports Packer0 (Dest -> L1)
// INC_ROW: error: cannot convert {{.*}}Rv{{.*}}Inc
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

// Omitted offsets and tile steps encode as zero.
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().face<pack::FaceConfig {.dvalid = pack::DataValid::Keep}>(tdma::buffer_descriptor<3>)) ==
    TT_OP_PACR0_FACE(0u, 0u, 0u, 0u, 3u, 0u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().row<pack::RowConfig {.dvalid = pack::DataValid::Clear}>(tdma::buffer_descriptor<3>)) ==
    TT_OP_PACR1_ROW(0u, 0u, 0u, 0u, 0u, 0u, 3u, 1u));

// 12 regular transfer opcodes (2 engines x 6 opcodes) bit-exact parity against TT_OP_PACR*.
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().tile<pack::DataValid::Clear>(tdma::buffer_descriptor<31>, {.src_tile = 511u, .dst_tile = 255u})) ==
    TT_OP_PACR0_TILE(255u, 511u, 31u, 1u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().tile_inc<pack::DataValid::Keep, pack::Tile {.src_tile = 33u, .dst_tile = 17u}>(
        tdma::buffer_descriptor<1>)) == TT_OP_PACR0_TILE_INC(17u, 33u, 1u, 0u));
constexpr pack::FaceConfig packer0_face {
    .dvalid   = pack::DataValid::Clear,
    .src_face = 3u,
    .dst_face = 2u,
    .src_step = tdma::RegTileStep::Step4,
    .dst_step = tdma::L1TileStep::Step64,
};
static_assert(static_cast<std::uint32_t>(pack::Packer0.operation().face<packer0_face>(tdma::buffer_descriptor<2>)) == TT_OP_PACR0_FACE(2u, 3u, 7u, 3u, 2u, 1u));
constexpr pack::FaceConfig packer0_face_inc {
    .dvalid   = pack::DataValid::Keep,
    .src_face = 1u,
    .dst_face = 3u,
    .src_step = tdma::RegTileStep::Step2,
    .dst_step = tdma::L1TileStep::Step16,
};
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().face_inc<packer0_face_inc>(tdma::buffer_descriptor<3>)) ==
    TT_OP_PACR0_FACE_INC(3u, 1u, 5u, 2u, 3u, 0u));
constexpr pack::RowConfig packer0_row {
    .dvalid   = pack::DataValid::Clear,
    .src_row  = 15u,
    .dst_row  = 14u,
    .src_face = 2u,
    .dst_face = 1u,
    .src_step = tdma::RegTileStep::Step1,
    .dst_step = tdma::L1TileStep::Step8,
};
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().row<packer0_row>(tdma::buffer_descriptor<4>)) == TT_OP_PACR0_ROW(14u, 15u, 1u, 2u, 4u, 1u, 4u, 1u));
constexpr pack::RowConfig packer0_row_inc {.dvalid = pack::DataValid::Keep, .src_row = 9u, .dst_row = 6u, .src_face = 3u, .dst_face = 0u};
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().row_inc<packer0_row_inc>(tdma::buffer_descriptor<5>)) ==
    TT_OP_PACR0_ROW_INC(6u, 9u, 0u, 3u, 0u, 0u, 5u, 0u));

static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().tile<pack::DataValid::Keep>(tdma::buffer_descriptor<8>, {.src_tile = 20u, .dst_tile = 10u})) ==
    TT_OP_PACR1_TILE(10u, 20u, 8u, 0u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().tile_inc<pack::DataValid::Clear, pack::Tile {.src_tile = 2u, .dst_tile = 1u}>(
        tdma::buffer_descriptor<9>)) == TT_OP_PACR1_TILE_INC(1u, 2u, 9u, 1u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().face<pack::FaceConfig {.dvalid = pack::DataValid::Keep, .src_face = 2u, .dst_face = 1u}>(
        tdma::buffer_descriptor<10>)) == TT_OP_PACR1_FACE(1u, 2u, 0u, 0u, 10u, 0u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().face_inc<pack::FaceConfig {.dvalid = pack::DataValid::Clear, .src_face = 1u, .dst_face = 0u}>(
        tdma::buffer_descriptor<11>)) == TT_OP_PACR1_FACE_INC(0u, 1u, 0u, 0u, 11u, 1u));
constexpr pack::RowConfig packer1_row {.dvalid = pack::DataValid::Keep, .src_row = 5u, .dst_row = 4u, .src_face = 1u, .dst_face = 2u};
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().row<packer1_row>(tdma::buffer_descriptor<12>)) == TT_OP_PACR1_ROW(4u, 5u, 2u, 1u, 0u, 0u, 12u, 0u));
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().row_inc<pack::RowConfig {.dvalid = pack::DataValid::Clear, .src_row = 3u, .dst_row = 2u}>(
        tdma::buffer_descriptor<13>)) == TT_OP_PACR1_ROW_INC(2u, 3u, 0u, 0u, 0u, 0u, 13u, 1u));

// PACR_STRIDE (both engines, both TileIdxInc, both StrideSrcRowMode) & PACR_UNTILIZE.
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().stride<pack::StrideConfig {.dvalid = pack::DataValid::Keep}>(
        tdma::buffer_descriptor<6>, {.l1_row = 63u, .l1_tile = 7u, .src_row_mul4 = 63u})) == TT_OP_PACR_STRIDE(63u, 0u, 7u, 0u, 63u, 6u, 0u, 0u));
constexpr pack::StrideIncConfig packer0_stride_inc {
    .dvalid       = pack::DataValid::Clear,
    .src_row_mode = pack::StrideSrcRowMode::Increment,
    .tile_step    = tdma::StrideTileStep::Step128,
};
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().stride_inc<packer0_stride_inc>(tdma::buffer_descriptor<7>, {.l1_row = 12u})) ==
    TT_OP_PACR_STRIDE(0u, 1u, 7u, 1u, 12u, 7u, 0u, 1u));
constexpr pack::StrideConfig packer1_stride {.dvalid = pack::DataValid::Clear, .src_row_mode = pack::StrideSrcRowMode::Increment, .src_row_inc = 8u};
static_assert(
    static_cast<std::uint32_t>(pack::Packer1.operation().stride<packer1_stride>(tdma::buffer_descriptor<14>, {.l1_row = 2u, .l1_tile = 3u})) ==
    TT_OP_PACR_STRIDE(8u, 1u, 3u, 0u, 2u, 14u, 1u, 1u));
static_assert(
    static_cast<std::uint32_t>(
        pack::Packer1.operation().stride_inc<pack::StrideIncConfig {.dvalid = pack::DataValid::Keep, .tile_step = tdma::StrideTileStep::Step1}>(
            tdma::buffer_descriptor<15>, {.l1_row = 16u, .src_row_mul4 = 4u})) == TT_OP_PACR_STRIDE(4u, 0u, 0u, 1u, 16u, 15u, 1u, 0u));

static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().untilize<pack::UntilizeConfig {.dvalid = pack::DataValid::Clear, .src_z_inc = 3u, .dst_z_inc = 2u}>(
        tdma::buffer_descriptor<0>)) == TT_OP_PACR_UNTILIZE(0u, 0u, 2u, 3u, 0u, 0u, 1u));
constexpr pack::UntilizeConfig packer0_untilize_reset {.dvalid = pack::DataValid::Keep, .reset = tdma::ZCounterReset::Both, .src_z_inc = 1u};
static_assert(
    static_cast<std::uint32_t>(pack::Packer0.operation().untilize<packer0_untilize_reset>(tdma::buffer_descriptor<31>)) ==
    TT_OP_PACR_UNTILIZE(0u, 3u, 0u, 1u, 0u, 31u, 0u));

// RV_PACR 3-word bitfield encoding (direct/inc whole-tile and direct/inc untilize).
constexpr tdma::RvConfig untilize_inc {.src_format = DataFormat::Float32, .dst_format = DataFormat::MxFp4, .inc_src = true};
constexpr auto rv_untilize_inc_w = pack::detail::encode_rv_untilize<pack::Engine::Packer0, pack::DataValid::Clear, untilize_inc, true>(
    {.l1_base_addr_16b = 0x12345u, .l1_row_offset = 0x2abcdu, .untilize_stride = 0xbeefu});
static_assert(rv_untilize_inc_w.word0 == ((0x2abcdu << 11u) | 1u));
static_assert(
    rv_untilize_inc_w.word1 == ((0xbeefu << 16u) | (static_cast<std::uint32_t>(DataFormat::Float32) << 8u) | static_cast<std::uint32_t>(DataFormat::MxFp4)));
static_assert(rv_untilize_inc_w.word2 == ((0u << 26u) | (1u << 25u) | (1u << 24u) | (1u << 23u) | (0u << 20u) | (0x12345u << 2u) | 0u));

constexpr tdma::RvConfig untilize_direct {.src_format = DataFormat::Int32, .dst_format = DataFormat::UInt8};
constexpr auto rv_untilize_direct_w = pack::detail::encode_rv_untilize<pack::Engine::Packer0, pack::DataValid::Keep, untilize_direct, false>(
    {.l1_base_addr_16b = 0x400u, .l1_row_offset = 0x10u, .src_row = 0x20u, .untilize_stride = 0x80u});
static_assert(rv_untilize_direct_w.word0 == ((0x10u << 11u) | (0x20u << 1u)));
static_assert(
    rv_untilize_direct_w.word1 == ((0x80u << 16u) | (static_cast<std::uint32_t>(DataFormat::Int32) << 8u) | static_cast<std::uint32_t>(DataFormat::UInt8)));
static_assert(rv_untilize_direct_w.word2 == ((1u << 23u) | (0x400u << 2u) | 0u));

// Direct addressing does not preclude a post-increment.
constexpr tdma::RvConfig tile_direct {
    .src_format = DataFormat::Float32,
    .dst_format = DataFormat::Tf32,
    .tile_size  = tdma::TileSize::Face8x16,
    .inc_src    = true,
};
constexpr auto rv_tile_w =
    pack::detail::encode_rv_tile<pack::Engine::Packer0, pack::DataValid::Keep, tile_direct, false>({.l1_addr_16b = 0x200u, .src_row = 16u});
static_assert(rv_tile_w.word0 == ((0x200u << 11u) | (16u << 1u)));
static_assert(rv_tile_w.word1 == ((static_cast<std::uint32_t>(DataFormat::Float32) << 8u) | static_cast<std::uint32_t>(DataFormat::Tf32)));
static_assert(rv_tile_w.word2 == ((1u << 25u) | (2u << 20u) | 0u));

constexpr tdma::RvConfig tile_inc {
    .src_format = DataFormat::Float16,
    .dst_format = DataFormat::Fp8P,
    .tile_size  = tdma::TileSize::Face16x16,
    .inc_dst    = true,
};
constexpr auto rv_inc_w = pack::detail::encode_rv_tile<pack::Engine::Packer1, pack::DataValid::Clear, tile_inc, true>({.l1_addr_16b = 0x100u});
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
    using namespace hal::pack;
    constexpr auto invalid = static_cast<DataValid>(2u);
    constexpr auto bd      = hal::tdma::buffer_descriptor<0>;
    Packer0.tile<invalid>(bd);
    (void)Packer0.operation().stride_inc<StrideIncConfig {.dvalid = invalid}>(bd);
}

//--- forged-stride-mode.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer0.stride<hal::pack::StrideConfig {.dvalid = hal::pack::DataValid::Clear, .src_row_mode = static_cast<hal::pack::StrideSrcRowMode>(2u)}>(
        hal::tdma::buffer_descriptor<0>);
}

//--- packer1-untilize.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer1.untilize<hal::pack::UntilizeConfig {.dvalid = hal::pack::DataValid::Clear}>(hal::tdma::buffer_descriptor<0>);
}

//--- untilize-forged-reset.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer0.untilize<hal::pack::UntilizeConfig {.dvalid = hal::pack::DataValid::Clear, .reset = static_cast<hal::tdma::ZCounterReset>(4u)}>(
        hal::tdma::buffer_descriptor<0>);
}

//--- untilize-srcz-oob.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer0.untilize<hal::pack::UntilizeConfig {.dvalid = hal::pack::DataValid::Clear, .src_z_inc = 4u}>(hal::tdma::buffer_descriptor<0>);
}

//--- untilize-dstz-oob.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer0.untilize<hal::pack::UntilizeConfig {.dvalid = hal::pack::DataValid::Keep, .dst_z_inc = 4u}>(hal::tdma::buffer_descriptor<0>);
}

//--- rv-packer1-untilize.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer1.rv_untilize<hal::pack::DataValid::Keep, hal::tdma::RvConfig {}>({});
}

//--- rv-packer1-untilize-inc.cpp
#include "hal/pack.h"

void probe()
{
    hal::pack::Packer1.rv_untilize_inc<hal::pack::DataValid::Keep, hal::tdma::RvConfig {}>({});
}

//--- invalid-schedule.cpp
#include "hal/pack.h"

namespace tdma = hal::tdma;
using namespace hal::pack;
constexpr auto bd     = tdma::buffer_descriptor<3>;
constexpr auto engine = Packer0;
constexpr auto keep   = DataValid::Keep;

void probe()
{
    engine.tile_inc<keep, Tile {.src_tile = 512u}>(bd);
    (void)engine.operation().face_inc<FaceConfig {.dvalid = keep, .dst_face = 4u}>(bd);
    engine.row_inc<RowConfig {.dvalid = keep, .src_row = 16u}>(bd);
    engine.stride<StrideConfig {.dvalid = keep, .src_row_mode = StrideSrcRowMode::Increment, .src_row_inc = 64u}>(bd);
    (void)engine.operation().stride_inc<StrideIncConfig {.dvalid = keep, .tile_step = tdma::StrideTileStep::Step1, .src_row_inc = 1u}>(bd);
}

//--- runtime-config.cpp
#include "hal/pack.h"

namespace tdma = hal::tdma;
using namespace hal::pack;
constexpr auto bd     = tdma::buffer_descriptor<3>;
constexpr auto engine = Packer0;
constexpr auto keep   = DataValid::Keep;

void probe(tdma::BufferDescriptorId id, Tile inc, tdma::RegTileStep step, tdma::StrideTileStep stride_step, std::uint32_t rows)
{
    engine.tile<keep>(id);
    (void)engine.operation().tile<keep>(id);
    engine.tile_inc<keep>(bd, inc);
    (void)engine.operation().tile_inc<keep>(bd, inc);
    engine.face<FaceConfig {.dvalid = keep, .src_step = step}>(bd);
    (void)engine.operation().row<RowConfig {.dvalid = keep, .src_step = step}>(bd);
    engine.row_inc<RowConfig {.dvalid = keep, .src_row = rows}>(bd);
    (void)engine.operation().face_inc<FaceConfig {.dvalid = keep, .dst_face = rows}>(bd);
    engine.stride<StrideConfig {.dvalid = keep, .src_row_mode = StrideSrcRowMode::Increment, .src_row_inc = rows}>(bd);
    (void)engine.operation().stride_inc<StrideIncConfig {.dvalid = keep, .tile_step = stride_step}>(bd);
    engine.untilize<UntilizeConfig {.dvalid = keep, .src_z_inc = rows}>(bd);
}

void probe_offsets(FaceConfig face_offset, RowConfig row_offset)
{
    engine.face<FaceConfig {.dvalid = keep}>(bd, face_offset);
    (void)engine.operation().face<FaceConfig {.dvalid = keep}>(bd, face_offset);
    engine.row<RowConfig {.dvalid = keep}>(bd, row_offset);
    (void)engine.operation().row<RowConfig {.dvalid = keep}>(bd, row_offset);
    engine.face<face_offset>(bd);
    (void)engine.operation().row<row_offset>(bd);
}

//--- bd-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.tile<hal::pack::DataValid::Clear>(hal::tdma::buffer_descriptor<32>);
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
    using namespace hal::pack;
    Packer1.face<FaceConfig {.dvalid = DataValid::Keep, .src_face = 4u}>(hal::tdma::buffer_descriptor<0>);
    (void)Packer1.operation().face<FaceConfig {.dvalid = DataValid::Keep, .dst_face = 4u}>(hal::tdma::buffer_descriptor<0>);
}

//--- face-src-step-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer1.face<hal::pack::FaceConfig {.dvalid = hal::pack::DataValid::Keep, .src_step = static_cast<hal::tdma::RegTileStep>(4u)}>(
        hal::tdma::buffer_descriptor<0>);
}

//--- face-dst-step-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer1.face<hal::pack::FaceConfig {.dvalid = hal::pack::DataValid::Keep, .dst_step = static_cast<hal::tdma::L1TileStep>(8u)}>(
        hal::tdma::buffer_descriptor<0>);
}

//--- row-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    using namespace hal::pack;
    constexpr auto bd = hal::tdma::buffer_descriptor<0>;
    Packer1.row<RowConfig {.dvalid = DataValid::Clear, .src_row = 16u}>(bd);
    Packer1.row<RowConfig {.dvalid = DataValid::Clear, .dst_row = 16u}>(bd);
    (void)Packer1.operation().row<RowConfig {.dvalid = DataValid::Clear, .src_face = 4u}>(bd);
    (void)Packer1.operation().row<RowConfig {.dvalid = DataValid::Clear, .dst_face = 4u}>(bd);
}

//--- stride-row-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.stride<hal::pack::StrideConfig {.dvalid = hal::pack::DataValid::Clear}>(hal::tdma::buffer_descriptor<0>, {.l1_row = 64u});
}

//--- stride-tile-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.stride<hal::pack::StrideConfig {.dvalid = hal::pack::DataValid::Clear}>(hal::tdma::buffer_descriptor<0>, {.l1_tile = 8u});
}

//--- stride-src-row-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.stride<hal::pack::StrideConfig {.dvalid = hal::pack::DataValid::Clear}>(hal::tdma::buffer_descriptor<0>, {.src_row_mul4 = 64u});
}

//--- stride-inc-step-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.stride_inc<hal::pack::StrideIncConfig {.dvalid = hal::pack::DataValid::Clear, .tile_step = static_cast<hal::tdma::StrideTileStep>(8u)}>(
        hal::tdma::buffer_descriptor<0>);
}

//--- rv-src-row-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep, hal::tdma::RvConfig {}>({.src_row = 1024u});
}

//--- rv-l1-addr-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep, hal::tdma::RvConfig {}>({.l1_addr_16b = hal::tdma::RV_L1_ADDR_16B_MAX + 1u});
}

//--- rv-l1-base-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack_inc<hal::pack::DataValid::Keep, hal::tdma::RvConfig {}>({.l1_addr_16b = hal::tdma::RV_L1_ADDR_16B_MAX + 1u});
}

//--- rv-stride-oob.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_untilize<hal::pack::DataValid::Keep, hal::tdma::RvConfig {}>({.untilize_stride = hal::tdma::RV_STRIDE_MAX + 1u});
}

//--- rv-inc-src-row.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_pack_inc<hal::pack::DataValid::Keep, hal::tdma::RvConfig {}>({.src_row = 4u});
}

//--- rv-untilize-inc-src-row.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    hal::pack::Packer0.rv_untilize_inc<hal::pack::DataValid::Keep, hal::tdma::RvConfig {}>({.src_row = 4u});
}

//--- rv-fp16-to-fp32.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Float16_b, .dst_format = DataFormat::Float32};
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep, config>({});
}

//--- rv-fp16-to-tf32.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Float16, .dst_format = DataFormat::Tf32};
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep, config>({});
}

//--- rv-tf32-src.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Tf32, .dst_format = DataFormat::Float16_b};
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep, config>({});
}

//--- rv-int16-to-int8.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Int16, .dst_format = DataFormat::Int8};
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep, config>({});
}

//--- rv-int32-to-int16.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Int32, .dst_format = DataFormat::Int16};
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep, config>({});
}

//--- rv-int8-to-uint8.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Int8, .dst_format = DataFormat::UInt8};
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep, config>({});
}

//--- rv-cross-domain.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Float32, .dst_format = DataFormat::Int32};
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep, config>({});
}

//--- rv-uint16-dst.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Int32, .dst_format = DataFormat::UInt16};
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep, config>({});
}

//--- rv-mx-1x16.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    constexpr auto config =
        hal::tdma::RvConfig {.src_format = DataFormat::Float32, .dst_format = DataFormat::MxFp4, .tile_size = hal::tdma::TileSize::Face1x16};
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep, config>({});
}

//--- rv-bad-dst-fmt.cpp
#include "hal/pack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.dst_format = DataFormat::Invalid};
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep, config>({});
}

//--- rv-runtime.cpp
#include "hal/pack.h"

namespace pack = hal::pack;
namespace tdma = hal::tdma;

void probe(DataFormat src, DataFormat dst, tdma::TileSize size, bool inc_src, bool inc_dst, bool transform)
{
    pack::Packer0.rv_pack<pack::DataValid::Keep, tdma::RvConfig {.src_format = src}>({});
    pack::Packer0.rv_untilize<pack::DataValid::Keep, tdma::RvConfig {.dst_format = dst}>({});
    pack::Packer1.rv_pack_inc<pack::DataValid::Keep, tdma::RvConfig {.tile_size = size}>({});
    pack::detail::encode_rv_tile<pack::Engine::Packer0, pack::DataValid::Keep, tdma::RvConfig {.inc_src = inc_src}, true>({});
    pack::detail::encode_rv_untilize<pack::Engine::Packer0, pack::DataValid::Keep, tdma::RvConfig {.inc_dst = inc_dst}, false>({});
    pack::detail::encode_rv_common<pack::Engine::Packer0, pack::DataValid::Keep, tdma::RvConfig {}, transform, false>(0u, 0u, 0u, 0u);
    pack::Packer0.rv_untilize_inc<pack::DataValid::Keep>({.src_format = src, .dst_format = dst, .inc_dst = inc_dst});
}

//--- rv-bad-size.cpp
#include "hal/pack.h"

void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.tile_size = static_cast<hal::tdma::TileSize>(6u)};
    hal::pack::Packer0.rv_pack<hal::pack::DataValid::Keep, config>({});
}

//--- rv-untilize-size.cpp
#include "hal/pack.h"

void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.tile_size = hal::tdma::TileSize::Face16x16};
    hal::pack::Packer0.rv_untilize_inc<hal::pack::DataValid::Keep, config>({});
}
