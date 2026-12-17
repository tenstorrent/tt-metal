// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Positive standalone inclusion + constexpr bit-exact parity across all 32 unpack opcodes, ArgFifo, and RV_UNPACR:
// RUN: %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/positive.cpp
//
// Programmed fields must be checked even without optimization or runtime assertions.
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/bd-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_SLOT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/face-oob.cpp 2>&1 | FileCheck %s --check-prefix=FACE_OFFSET
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/row-oob.cpp 2>&1 | FileCheck %s --check-prefix=ROW_OFFSET
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/face-src-step-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_SRC_STEP
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/face-dst-step-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_DST_STEP
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/stride-inc-step-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_STRIDE_STEP
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/stride-dst-row-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_DST_ROW
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/invalid-schedule.cpp 2>&1 | FileCheck %s --check-prefix=SCHEDULE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/runtime-config.cpp 2>&1 | FileCheck %s --check-prefix=RUNTIME
//
// Template static_assert rejections:
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/forged-engine.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ENGINE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/forged-dvalid.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_DVALID
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/stride-mask-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_MASK_REG
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/srcs-tilize.cpp 2>&1 | FileCheck %s --check-prefix=TILIZE_NO_SRCS
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/tilize-forged-reset.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_TILIZE_RESET
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/tilize-srcz-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_TILIZE_SRCZ
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/tilize-dstz-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_TILIZE_DSTZ
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/srcs-clear.cpp 2>&1 | FileCheck %s --check-prefix=NOP_ONLY_AB
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/srcs-set-dvalid.cpp 2>&1 | FileCheck %s --check-prefix=NOP_ONLY_AB
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/unp1-to-dest.cpp 2>&1 | FileCheck %s --check-prefix=TO_DEST_UNP0_ONLY
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/unp2-to-metadata.cpp 2>&1 | FileCheck %s --check-prefix=TO_META_UNP0_ONLY
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/clear-forged-val.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_CLEAR_VAL
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/clear-forged-banks.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_CLEAR_BANKS
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/clear-forged-wait.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_BANK_WAIT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/set-dvalid-forged-wait.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_BANK_WAIT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/argfifo-forged-engine.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ARGFIFO_ENGINE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/argfifo-port-zero.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_PORT_COUNT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/argfifo-port-five.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_PORT_COUNT
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/rv-srcs-tilize.cpp 2>&1 | FileCheck %s --check-prefix=RV_TILIZE_NO_SRCS
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/rv-srcs-tilize-inc.cpp 2>&1 | FileCheck %s --check-prefix=RV_TILIZE_NO_SRCS
//
// Compile-time value-range rejections (with -UENABLE_LLK_ASSERT):
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/tile-src-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/tile-dst-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/stride-row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/stride-tile-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/bcast-src-tile-5b-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/bcast-dst-tile-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/meta-src-tile-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/argfifo-idx-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/argfifo-addr-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/argfifo-fmt-2x.cpp 2>&1 | FileCheck %s --check-prefix=ARGFIFO_FORMAT
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-dst-row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-l1-base-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-l1-tile-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-bad-src-fmt.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-stride-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -O0 %t/rv-inc-dst-row.cpp 2>&1 | FileCheck %s --check-prefix=INC_ROW
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -O0 %t/rv-tilize-inc-dst-row.cpp 2>&1 | FileCheck %s --check-prefix=INC_ROW
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-2x-to-dest.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-2x-to-srcs.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-fp32-to-srca.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-mxfp4-2x-bad-src.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-int8-2x-base-quasar.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-l1-only-dst-fmt.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-cross-domain-pair.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-fp16-to-tf32-dest.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-mx-1x16.cpp 2>&1 | FileCheck %s --check-prefix=RV_MX_SIZE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-bad-dst-fmt.cpp 2>&1 | FileCheck %s --check-prefix=RV_CONVERSION
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-runtime.cpp 2>&1 | FileCheck %s --check-prefix=RV_RUNTIME
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/rv-tilize-size.cpp 2>&1 | FileCheck %s --check-prefix=RV_TRANSFORM_SIZE
// RUN: not %{quasar_tensix_diagnose} %{quasar_unpack_thread} -O0 -UENABLE_LLK_ASSERT %t/argfifo-runtime.cpp 2>&1 | FileCheck %s --check-prefix=ARGFIFO_RUNTIME

// INVALID_SLOT: error: static assertion failed: BufferDescriptor index must be in [0, 31]
// FACE_OFFSET-DAG: error: static assertion failed: UNPACR FACE src_face must be in [0, 3]
// FACE_OFFSET-DAG: error: static assertion failed: UNPACR FACE dst_face must be in [0, 3]
// ROW_OFFSET-DAG: error: static assertion failed: UNPACR ROW src_row must be in [0, 15]
// ROW_OFFSET-DAG: error: static assertion failed: UNPACR ROW dst_row must be in [0, 15]
// ROW_OFFSET-DAG: error: static assertion failed: UNPACR ROW src_face must be in [0, 3]
// ROW_OFFSET-DAG: error: static assertion failed: UNPACR ROW dst_face must be in [0, 3]
// INVALID_SRC_STEP: error: static assertion failed: UNPACR FACE src_step must be a valid
// INVALID_DST_STEP: error: static assertion failed: UNPACR FACE dst_step must be a valid
// INVALID_STRIDE_STEP: error: static assertion failed: UNPACR STRIDE tile_step must be a valid
// INVALID_DST_ROW: error: static assertion failed: UNPACR STRIDE dst_row_inc must be in [0, 15]
// SCHEDULE-DAG: error: static assertion failed: UNPACR TILE src_tile increment must fit
// SCHEDULE-DAG: error: static assertion failed: UNPACR FACE dst_face increment must be in [0, 3]
// SCHEDULE-DAG: error: static assertion failed: UNPACR ROW src_row increment must be in [0, 15]
// SCHEDULE-DAG: error: static assertion failed: UNPACR_TILE_MISC src_face must be in [0, 3]
// SCHEDULE-DAG: error: static assertion failed: UNPACR_TILE_MISC src_row must be in [0, 15]
// SCHEDULE-DAG: error: static assertion failed: UNPACR_TILE_MISC src_tile increment must fit
// SCHEDULE-DAG: error: static assertion failed: UNPACR_TILE_MISC dst_tile increment must fit
// RUNTIME-COUNT-4: error: no matching function for call to
// RUNTIME: error: no matching function for call to {{.*}}face<
// RUNTIME: error: no matching function for call to {{.*}}row<
// RUNTIME: error: no matching function for call to {{.*}}row_inc<
// RUNTIME: error: no matching function for call to {{.*}}face_inc<
// RUNTIME: error: no matching function for call to {{.*}}stride<
// RUNTIME: error: no matching function for call to {{.*}}stride_inc<
// RUNTIME: error: no matching function for call to {{.*}}row_broadcast<
// RUNTIME: error: no matching function for call to {{.*}}row_broadcast_inc<
// RUNTIME: error: no matching function for call to {{.*}}tile_inc<
// RUNTIME: error: no matching function for call to {{.*}}tilize<
// RUNTIME: error: no matching function for call to {{.*}}clear<
// RUNTIME-COUNT-2: error: no matching function for call to {{.*}}face<
// RUNTIME-COUNT-2: error: no matching function for call to {{.*}}row<
// RUNTIME-DAG: error: 'face_offset' is not a constant expression
// RUNTIME-DAG: error: 'row_offset' is not a constant expression
// INVALID_ENGINE: error: static assertion failed: Unpack Engine must be Unpacker0, Unpacker1, or Unpacker2
// INVALID_DVALID-COUNT-2: error: static assertion failed: Unpack DataValid must be Keep or Set
// INVALID_MASK_REG: error: static assertion failed: UNPACR STRIDE row_mask must be in [0, 7]
// INVALID_TILIZE_RESET: error: static assertion failed: UNPACR_TILIZE ZCounterReset must be None, SrcZ, DstZ, or Both
// INVALID_TILIZE_SRCZ: error: static assertion failed: UNPACR_TILIZE src_z_inc must be in [0, 3]
// INVALID_TILIZE_DSTZ: error: static assertion failed: UNPACR_TILIZE dst_z_inc must be in [0, 3]
// INVALID_CLEAR_VAL: error: static assertion failed: UNPACR_NOP ClearValue must be Zero or NegativeInfinity
// INVALID_CLEAR_BANKS: error: static assertion failed: UNPACR_NOP BankScope must be Current or All
// INVALID_BANK_WAIT: error: static assertion failed: UNPACR_NOP BankWait must be FpuBank or UnpackerBank
// INVALID_ARGFIFO_ENGINE: error: static assertion failed: ArgFifo Engine must be Unpacker0, Unpacker1, or Unpacker2
// INVALID_PORT_COUNT: error: static assertion failed: ArgFifo vector_write_port Count must be in [1, 4]
// RV_CONVERSION: error: static assertion failed: RV_UNPACR (src_format, dst_format) pair is not a legal Quasar unpacker conversion
// RV_MX_SIZE: error: static assertion failed: RV transfer MX L1 formats cannot use TileSize::Face1x16
// RV_TRANSFORM_SIZE: error: static assertion failed: RV tilize and untilize require TileSize::Tile32x32
// RV_RUNTIME-DAG: error: 'src' is not a constant expression
// RV_RUNTIME-DAG: error: 'dst' is not a constant expression
// RV_RUNTIME-DAG: error: 'size' is not a constant expression
// RV_RUNTIME-DAG: error: 'inc_src' is not a constant expression
// RV_RUNTIME-DAG: error: 'inc_dst' is not a constant expression
// RV_RUNTIME-DAG: error: no matching function for call to {{.*}}rv_unpack<
// RV_RUNTIME-DAG: error: no matching function for call to {{.*}}encode_rv_tile<
// RV_RUNTIME-DAG: error: no matching function for call to {{.*}}encode_rv_common<
// RV_RUNTIME-DAG: error: no matching function for call to {{.*}}rv_tilize<
// ARGFIFO_RUNTIME-DAG: error: 'push_format' is not a constant expression
// ARGFIFO_RUNTIME-DAG: error: 'encode_format' is not a constant expression
// ARGFIFO_RUNTIME-DAG: error: {{.*}} has no member named 'push_raw'
// ARGFIFO_FORMAT: error: static assertion failed: ArgFifo AddressOverride format must be a valid Quasar L1 DataFormat
// RV_TILIZE_NO_SRCS: error: static assertion failed: RV_UNPACR tilize does not support Unpacker2 (SrcS)
// TILIZE_NO_SRCS: error: static assertion failed: UNPACR_TILIZE does not support Unpacker2 (SrcS)
// NOP_ONLY_AB: error: static assertion failed: UNPACR_NOP only supports Unpacker0 and Unpacker1
// TO_DEST_UNP0_ONLY: error: static assertion failed: Unpack to_dest() is only supported on Unpacker0
// TO_META_UNP0_ONLY: error: static assertion failed: Unpack to_metadata() is only supported on Unpacker0
// INC_ROW: error: cannot convert {{.*}}Rv{{.*}}Inc
// COMPILE_TIME_REQUIRE: error: call to '{{.*}}fail_compile_time{{.*}}' declared with attribute error: HAL requirement violated by a compile-time constant
// clang-format on

//--- positive.cpp
#include <cstdint>
#include <type_traits>

#include "ckernel_ops.h"
#include "hal/unpack.h"

namespace tdma = hal::tdma;
namespace unp  = hal::unpack;

// Engine identity, counter handles, ArgFifo handles, and zero-size guarantees.
static_assert(unp::Unpacker0.engine() == unp::Engine::Unpacker0);
static_assert(unp::Unpacker1.engine() == unp::Engine::Unpacker1);
static_assert(unp::Unpacker2.engine() == unp::Engine::Unpacker2);
static_assert(std::is_same_v<decltype(unp::Unpacker0.counters()), tdma::counters::Handle<tdma::counters::Target::Unpacker0>>);
static_assert(std::is_same_v<decltype(unp::Unpacker1.counters()), tdma::counters::Handle<tdma::counters::Target::Unpacker1>>);
static_assert(std::is_same_v<decltype(unp::Unpacker2.counters()), tdma::counters::Handle<tdma::counters::Target::Unpacker2>>);
static_assert(unp::Unpacker0.arg_fifo().base_address() == UNPACKER_ARG_MAILBOX_BASE0);
static_assert(unp::Unpacker1.arg_fifo().base_address() == UNPACKER_ARG_MAILBOX_BASE1);
static_assert(unp::Unpacker2.arg_fifo().base_address() == UNPACKER_ARG_MAILBOX_BASE2);
static_assert(sizeof(unp::Unpacker0) == 1u);
static_assert(sizeof(unp::Unpacker0.to_dest()) == 1u);
static_assert(sizeof(unp::Unpacker0.to_metadata()) == 1u);
static_assert(sizeof(unp::arg_fifo<unp::Engine::Unpacker0>) == 1u);

// Omitted offsets and tile steps encode as zero.
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().face<unp::FaceConfig {.dvalid = unp::DataValid::Keep}>(tdma::buffer_descriptor<3>)) ==
    TT_OP_UNPACR0_FACE(0u, 0u, 0u, 0u, 3u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().row<unp::RowConfig {.dvalid = unp::DataValid::Set}>(tdma::buffer_descriptor<3>)) ==
    TT_OP_UNPACR2_ROW(0u, 0u, 0u, 0u, 0u, 0u, 3u, 1u));

// 28 regular transfer opcodes (4 routes x 7 opcodes) bit-exact parity against TT_OP_UNPACR*.
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().tile<unp::DataValid::Set>(tdma::buffer_descriptor<31>, {.src_tile = 255u, .dst_tile = 511u})) ==
    TT_OP_UNPACR0_TILE(511u, 255u, 31u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().tile_inc<unp::DataValid::Keep, unp::Tile {.src_tile = 17u, .dst_tile = 33u}>(
        tdma::buffer_descriptor<1>)) == TT_OP_UNPACR0_TILE_INC(33u, 17u, 1u, 0u));
constexpr unp::FaceConfig srca_face {
    .dvalid   = unp::DataValid::Set,
    .src_face = 3u,
    .dst_face = 2u,
    .src_step = tdma::L1TileStep::Step64,
    .dst_step = tdma::RegTileStep::Step4,
};
static_assert(static_cast<std::uint32_t>(unp::Unpacker0.operation().face<srca_face>(tdma::buffer_descriptor<2>)) == TT_OP_UNPACR0_FACE(2u, 3u, 3u, 7u, 2u, 1u));
constexpr unp::FaceConfig srca_face_inc {
    .dvalid   = unp::DataValid::Keep,
    .src_face = 1u,
    .dst_face = 3u,
    .src_step = tdma::L1TileStep::Step16,
    .dst_step = tdma::RegTileStep::Step2,
};
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().face_inc<srca_face_inc>(tdma::buffer_descriptor<3>)) ==
    TT_OP_UNPACR0_FACE_INC(3u, 1u, 2u, 5u, 3u, 0u));
constexpr unp::RowConfig srca_row {
    .dvalid   = unp::DataValid::Set,
    .src_row  = 15u,
    .dst_row  = 14u,
    .src_face = 2u,
    .dst_face = 1u,
    .src_step = tdma::L1TileStep::Step8,
    .dst_step = tdma::RegTileStep::Step1,
};
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().row<srca_row>(tdma::buffer_descriptor<4>)) == TT_OP_UNPACR0_ROW(14u, 15u, 1u, 2u, 1u, 4u, 4u, 1u));
constexpr unp::RowConfig srca_row_inc {.dvalid = unp::DataValid::Keep, .src_row = 9u, .dst_row = 6u, .src_face = 3u, .dst_face = 0u};
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().row_inc<srca_row_inc>(tdma::buffer_descriptor<5>)) ==
    TT_OP_UNPACR0_ROW_INC(6u, 9u, 0u, 3u, 0u, 0u, 5u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().stride<unp::StrideConfig {.dvalid = unp::DataValid::Keep, .row_mask = 7u, .dst_row_inc = 15u}>(
        tdma::buffer_descriptor<6>, {.l1_row = 63u, .l1_tile = 7u})) == TT_OP_UNPACR0_STRIDE(15u, 7u, 0u, 7u, 63u, 6u, 0u));
constexpr unp::StrideIncConfig srca_stride_inc {.dvalid = unp::DataValid::Set, .row_mask = 4u, .tile_step = tdma::StrideTileStep::Step128};
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().stride_inc<srca_stride_inc>(tdma::buffer_descriptor<7>, {.l1_row = 12u})) ==
    TT_OP_UNPACR0_STRIDE(0u, 7u, 1u, 4u, 12u, 7u, 1u));

static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().tile<unp::DataValid::Keep>(tdma::buffer_descriptor<8>, {.src_tile = 10u, .dst_tile = 20u})) ==
    TT_OP_UNPACR1_TILE(20u, 10u, 8u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().tile_inc<unp::DataValid::Set, unp::Tile {.src_tile = 1u, .dst_tile = 2u}>(
        tdma::buffer_descriptor<9>)) == TT_OP_UNPACR1_TILE_INC(2u, 1u, 9u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().face<unp::FaceConfig {.dvalid = unp::DataValid::Keep, .src_face = 2u, .dst_face = 1u}>(
        tdma::buffer_descriptor<10>)) == TT_OP_UNPACR1_FACE(1u, 2u, 0u, 0u, 10u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().face_inc<unp::FaceConfig {.dvalid = unp::DataValid::Set, .src_face = 1u, .dst_face = 0u}>(
        tdma::buffer_descriptor<11>)) == TT_OP_UNPACR1_FACE_INC(0u, 1u, 0u, 0u, 11u, 1u));
constexpr unp::RowConfig srcb_row {.dvalid = unp::DataValid::Keep, .src_row = 5u, .dst_row = 4u, .src_face = 1u, .dst_face = 2u};
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().row<srcb_row>(tdma::buffer_descriptor<12>)) == TT_OP_UNPACR1_ROW(4u, 5u, 2u, 1u, 0u, 0u, 12u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().row_inc<unp::RowConfig {.dvalid = unp::DataValid::Set, .src_row = 3u, .dst_row = 2u}>(
        tdma::buffer_descriptor<13>)) == TT_OP_UNPACR1_ROW_INC(2u, 3u, 0u, 0u, 0u, 0u, 13u, 1u));
constexpr unp::StrideIncConfig srcb_stride_inc {
    .dvalid      = unp::DataValid::Set,
    .row_mask    = 1u,
    .tile_step   = tdma::StrideTileStep::Step1,
    .dst_row_inc = 8u,
};
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().stride_inc<srcb_stride_inc>(tdma::buffer_descriptor<14>, {.l1_row = 2u})) ==
    TT_OP_UNPACR1_STRIDE(8u, 0u, 1u, 1u, 2u, 14u, 1u));

static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().tile<unp::DataValid::Set>(tdma::buffer_descriptor<15>, {.src_tile = 4u, .dst_tile = 3u})) ==
    TT_OP_UNPACR2_TILE(3u, 4u, 15u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().tile_inc<unp::DataValid::Keep, unp::Tile {.src_tile = 1u, .dst_tile = 1u}>(
        tdma::buffer_descriptor<16>)) == TT_OP_UNPACR2_TILE_INC(1u, 1u, 16u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().face<unp::FaceConfig {.dvalid = unp::DataValid::Set, .src_face = 0u, .dst_face = 3u}>(
        tdma::buffer_descriptor<17>)) == TT_OP_UNPACR2_FACE(3u, 0u, 0u, 0u, 17u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().face_inc<unp::FaceConfig {.dvalid = unp::DataValid::Keep, .src_face = 2u, .dst_face = 1u}>(
        tdma::buffer_descriptor<18>)) == TT_OP_UNPACR2_FACE_INC(1u, 2u, 0u, 0u, 18u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().row<unp::RowConfig {.dvalid = unp::DataValid::Set, .src_row = 7u, .dst_row = 8u}>(
        tdma::buffer_descriptor<19>)) == TT_OP_UNPACR2_ROW(8u, 7u, 0u, 0u, 0u, 0u, 19u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().row_inc<unp::RowConfig {.dvalid = unp::DataValid::Keep, .src_row = 1u, .dst_row = 2u}>(
        tdma::buffer_descriptor<20>)) == TT_OP_UNPACR2_ROW_INC(2u, 1u, 0u, 0u, 0u, 0u, 20u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().stride<unp::StrideConfig {.dvalid = unp::DataValid::Set, .row_mask = 2u, .dst_row_inc = 4u}>(
        tdma::buffer_descriptor<21>, {.l1_row = 16u, .l1_tile = 3u})) == TT_OP_UNPACR2_STRIDE(4u, 3u, 0u, 2u, 16u, 21u, 1u));

static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().tile<unp::DataValid::Keep>(
        tdma::buffer_descriptor<22>, {.src_tile = 6u, .dst_tile = 9u})) == TT_OP_UNPACR_DEST_TILE(9u, 6u, 22u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().tile_inc<unp::DataValid::Set, unp::Tile {.src_tile = 1u, .dst_tile = 4u}>(
        tdma::buffer_descriptor<23>)) == TT_OP_UNPACR_DEST_TILE_INC(4u, 1u, 23u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().face<unp::FaceConfig {.dvalid = unp::DataValid::Keep, .src_face = 3u, .dst_face = 2u}>(
        tdma::buffer_descriptor<24>)) == TT_OP_UNPACR_DEST_FACE(2u, 3u, 0u, 0u, 24u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().face_inc<unp::FaceConfig {.dvalid = unp::DataValid::Set, .src_face = 1u, .dst_face = 1u}>(
        tdma::buffer_descriptor<25>)) == TT_OP_UNPACR_DEST_FACE_INC(1u, 1u, 0u, 0u, 25u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().row<unp::RowConfig {.dvalid = unp::DataValid::Keep, .src_row = 10u, .dst_row = 11u}>(
        tdma::buffer_descriptor<26>)) == TT_OP_UNPACR_DEST_ROW(11u, 10u, 0u, 0u, 0u, 0u, 26u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().row_inc<unp::RowConfig {.dvalid = unp::DataValid::Set, .src_row = 12u, .dst_row = 13u}>(
        tdma::buffer_descriptor<27>)) == TT_OP_UNPACR_DEST_ROW_INC(13u, 12u, 0u, 0u, 0u, 0u, 27u, 1u));
static_assert(
    static_cast<std::uint32_t>(
        unp::Unpacker0.to_dest().operation().stride<unp::StrideConfig {.dvalid = unp::DataValid::Keep, .row_mask = 5u, .dst_row_inc = 12u}>(
            tdma::buffer_descriptor<28>, {.l1_row = 40u, .l1_tile = 6u})) == TT_OP_UNPACR_DEST_STRIDE(12u, 6u, 0u, 5u, 40u, 28u, 0u));

// Special opcodes: UNPACR_TILIZE, UNPACR_TILE_MISC (metadata & 4 row broadcasts), UNPACR_NOP.
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().tilize<unp::TilizeConfig {.dvalid = unp::DataValid::Set, .src_z_inc = 3u, .dst_z_inc = 2u}>(
        tdma::buffer_descriptor<0>)) == TT_OP_UNPACR_TILIZE(0u, 0u, 2u, 3u, 0u, 0u, 1u));
constexpr unp::TilizeConfig srcb_tilize {.dvalid = unp::DataValid::Keep, .reset = tdma::ZCounterReset::DstZ, .src_z_inc = 1u};
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().tilize<srcb_tilize>(tdma::buffer_descriptor<1>)) == TT_OP_UNPACR_TILIZE(0u, 2u, 0u, 1u, 1u, 1u, 0u));
constexpr unp::TilizeConfig dest_tilize {.dvalid = unp::DataValid::Set, .reset = tdma::ZCounterReset::Both, .dst_z_inc = 1u};
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().tilize<dest_tilize>(tdma::buffer_descriptor<2>)) ==
    TT_OP_UNPACR_TILIZE(0u, 3u, 1u, 0u, 3u, 2u, 1u));

static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_metadata().operation().tile<unp::DataValid::Keep>(
        tdma::buffer_descriptor<3>, {.src_tile = 31u, .dst_tile = 3u})) == TT_OP_UNPACR_TILE_MISC(0u, 0u, 0u, 3u, 31u, 3u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_metadata().operation().tile_inc<unp::DataValid::Set, unp::Tile {.src_tile = 1u, .dst_tile = 2u}>(
        tdma::buffer_descriptor<4>)) == TT_OP_UNPACR_TILE_MISC(0u, 0u, 1u, 2u, 1u, 4u, 1u));
static_assert(
    static_cast<std::uint32_t>(
        unp::Unpacker0.operation().row_broadcast<unp::RowBroadcastConfig {.dvalid = unp::DataValid::Set, .source = {.src_face = 3u, .src_row = 15u}}>(
            tdma::buffer_descriptor<5>, {.src_tile = 31u, .dst_tile = 3u})) == TT_OP_UNPACR_TILE_MISC(3u, 0x3fu, 0u, 3u, 31u, 5u, 1u));
constexpr unp::RowBroadcastIncConfig srcb_row_broadcast_inc {
    .dvalid = unp::DataValid::Keep,
    .source = {.src_face = 2u, .src_row = 7u},
    .inc    = {.src_tile = 2u, .dst_tile = 1u},
};
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().row_broadcast_inc<srcb_row_broadcast_inc>(tdma::buffer_descriptor<6>)) ==
    TT_OP_UNPACR_TILE_MISC(4u, (7u << 2u) | 2u, 1u, 1u, 2u, 6u, 0u));
static_assert(
    static_cast<std::uint32_t>(
        unp::Unpacker2.operation().row_broadcast<unp::RowBroadcastConfig {.dvalid = unp::DataValid::Set, .source = {.src_face = 1u, .src_row = 0u}}>(
            tdma::buffer_descriptor<7>, {.src_tile = 0u, .dst_tile = 0u})) == TT_OP_UNPACR_TILE_MISC(5u, 1u, 0u, 0u, 0u, 7u, 1u));
constexpr unp::RowBroadcastIncConfig dest_row_broadcast_inc {
    .dvalid = unp::DataValid::Keep,
    .source = {.src_face = 0u, .src_row = 11u},
    .inc    = {.src_tile = 5u, .dst_tile = 2u},
};
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().row_broadcast_inc<dest_row_broadcast_inc>(tdma::buffer_descriptor<8>)) ==
    TT_OP_UNPACR_TILE_MISC(6u, 11u << 2u, 1u, 2u, 5u, 8u, 0u));

constexpr unp::ClearConfig srca_clear {
    .dvalid = unp::DataValid::Set,
    .value  = unp::ClearValue::NegativeInfinity,
    .banks  = unp::BankScope::All,
    .wait   = unp::BankWait::UnpackerBank,
};
static_assert(static_cast<std::uint32_t>(unp::Unpacker0.operation().clear<srca_clear>()) == TT_OP_UNPACR_NOP(0u, 1u, 1u, 1u, 1u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().clear<unp::ClearConfig {.dvalid = unp::DataValid::Keep}>()) ==
    TT_OP_UNPACR_NOP(1u, 0u, 0u, 0u, 0u, 0u));
static_assert(static_cast<std::uint32_t>(unp::Unpacker0.operation().set_dvalid()) == TT_OP_UNPACR_NOP(0u, 0u, 0u, 0u, 0u, 2u));
static_assert(static_cast<std::uint32_t>(unp::Unpacker1.operation().set_dvalid<unp::BankWait::UnpackerBank>()) == TT_OP_UNPACR_NOP(1u, 0u, 1u, 0u, 0u, 2u));

// ArgFifo Mode 0 / Mode 1 payload packing.
static_assert(unp::encode(unp::IndexOverride {.tile = 0xa5u, .face = 3u, .row = 12u}) == ((12u << 10u) | (3u << 8u) | 0xa5u));
static_assert(
    unp::encode(unp::AddressOverride<DataFormat::UInt4> {.l1_addr_16b = tdma::L1_ADDR_16B_MAX}) ==
    ((static_cast<std::uint32_t>(DataFormat::UInt4) << 20u) | tdma::L1_ADDR_16B_MAX));

// RV_UNPACR 3-word bitfield encoding (direct/inc whole-tile and direct/inc tilize).
constexpr tdma::RvConfig tilize_inc {.src_format = DataFormat::MxFp4, .dst_format = DataFormat::MxFp4_2x_B, .inc_src = true};
constexpr auto rv_w = unp::detail::encode_rv_tilize<unp::detail::Route::SrcB, unp::DataValid::Set, tilize_inc, true>(
    {.l1_base_addr_16b = 0x12345u, .l1_row_offset = 0x2abcdu, .tilize_stride = 0xbeefu});
static_assert(rv_w.word0 == ((0x2abcdu << 11u) | 1u));
static_assert(rv_w.word1 == ((0xbeefu << 16u) | (static_cast<std::uint32_t>(DataFormat::MxFp4_2x_B) << 8u) | static_cast<std::uint32_t>(DataFormat::MxFp4)));
static_assert(rv_w.word2 == ((1u << 26u) | (0u << 25u) | (1u << 24u) | (1u << 23u) | (0u << 20u) | (0x12345u << 2u) | 1u));

constexpr tdma::RvConfig tilize_direct {.src_format = DataFormat::Float16_b, .dst_format = DataFormat::Float16_b};
constexpr auto rv_tilize_direct_w = unp::detail::encode_rv_tilize<unp::detail::Route::SrcA, unp::DataValid::Keep, tilize_direct, false>(
    {.l1_base_addr_16b = 0x400u, .l1_row_offset = 0x10u, .dst_row = 0x20u, .tilize_stride = 0x80u});
static_assert(rv_tilize_direct_w.word0 == ((0x10u << 11u) | (0x20u << 1u)));
static_assert(
    rv_tilize_direct_w.word1 ==
    ((0x80u << 16u) | (static_cast<std::uint32_t>(DataFormat::Float16_b) << 8u) | static_cast<std::uint32_t>(DataFormat::Float16_b)));
static_assert(rv_tilize_direct_w.word2 == ((1u << 23u) | (0x400u << 2u) | 0u));

// Direct addressing does not preclude a post-increment.
constexpr tdma::RvConfig tile_direct {
    .src_format = DataFormat::Float32,
    .dst_format = DataFormat::Float32,
    .tile_size  = tdma::TileSize::Face8x16,
    .inc_dst    = true,
};
constexpr auto rv_tile_w =
    unp::detail::encode_rv_tile<unp::detail::Route::Dest, unp::DataValid::Keep, tile_direct, false>({.l1_addr_16b = 0x200u, .dst_row = 16u});
static_assert(rv_tile_w.word0 == ((0x200u << 11u) | (16u << 1u)));
static_assert(rv_tile_w.word1 == 0u);
static_assert(rv_tile_w.word2 == ((1u << 25u) | (2u << 20u) | 3u));

constexpr tdma::RvConfig tile_inc {
    .src_format = DataFormat::Float32,
    .dst_format = DataFormat::Float32,
    .tile_size  = tdma::TileSize::Face16x16,
    .inc_src    = true,
    .inc_dst    = true,
};
constexpr auto rv_inc_w = unp::detail::encode_rv_tile<unp::detail::Route::SrcS, unp::DataValid::Set, tile_inc, true>({.l1_addr_16b = 0x100u});
static_assert(rv_inc_w.word0 == 1u);
static_assert(rv_inc_w.word1 == 0u);
static_assert(rv_inc_w.word2 == ((1u << 26u) | (1u << 25u) | (1u << 24u) | (1u << 20u) | (0x100u << 2u) | 2u));

//--- forged-engine.cpp
#include "hal/unpack.h"

void probe()
{
    (void)hal::unpack::unpacker<static_cast<hal::unpack::Engine>(3u)>;
}

//--- forged-dvalid.cpp
#include "hal/unpack.h"

void probe()
{
    using namespace hal::unpack;
    constexpr auto invalid = static_cast<DataValid>(2u);
    constexpr auto bd      = hal::tdma::buffer_descriptor<0>;
    Unpacker0.tile<invalid>(bd);
    (void)Unpacker0.operation().stride_inc<StrideIncConfig {.dvalid = invalid}>(bd);
}

//--- stride-mask-oob.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0.stride<hal::unpack::StrideConfig {.dvalid = hal::unpack::DataValid::Set, .row_mask = 8u}>(hal::tdma::buffer_descriptor<0>);
}

//--- srcs-tilize.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker2.tilize<hal::unpack::TilizeConfig {.dvalid = hal::unpack::DataValid::Set}>(hal::tdma::buffer_descriptor<0>);
}

//--- tilize-forged-reset.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0.tilize<hal::unpack::TilizeConfig {.dvalid = hal::unpack::DataValid::Set, .reset = static_cast<hal::tdma::ZCounterReset>(4u)}>(
        hal::tdma::buffer_descriptor<0>);
}

//--- tilize-srcz-oob.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0.tilize<hal::unpack::TilizeConfig {.dvalid = hal::unpack::DataValid::Set, .src_z_inc = 4u}>(hal::tdma::buffer_descriptor<0>);
}

//--- tilize-dstz-oob.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0.to_dest().tilize<hal::unpack::TilizeConfig {.dvalid = hal::unpack::DataValid::Keep, .dst_z_inc = 4u}>(
        hal::tdma::buffer_descriptor<0>);
}

//--- srcs-clear.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker2.clear<hal::unpack::ClearConfig {.dvalid = hal::unpack::DataValid::Keep}>();
}

//--- srcs-set-dvalid.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker2.set_dvalid();
}

//--- unp1-to-dest.cpp
#include "hal/unpack.h"

void probe()
{
    (void)hal::unpack::Unpacker1.to_dest();
}

//--- unp2-to-metadata.cpp
#include "hal/unpack.h"

void probe()
{
    (void)hal::unpack::Unpacker2.to_metadata();
}

//--- clear-forged-val.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0.clear<hal::unpack::ClearConfig {.dvalid = hal::unpack::DataValid::Keep, .value = static_cast<hal::unpack::ClearValue>(2u)}>();
}

//--- clear-forged-banks.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0.clear<hal::unpack::ClearConfig {.dvalid = hal::unpack::DataValid::Keep, .banks = static_cast<hal::unpack::BankScope>(2u)}>();
}

//--- clear-forged-wait.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0.clear<hal::unpack::ClearConfig {.dvalid = hal::unpack::DataValid::Keep, .wait = static_cast<hal::unpack::BankWait>(2u)}>();
}

//--- set-dvalid-forged-wait.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0.set_dvalid<static_cast<hal::unpack::BankWait>(2u)>();
}

//--- argfifo-forged-engine.cpp
#include "hal/unpack.h"

void probe()
{
    (void)hal::unpack::arg_fifo<static_cast<hal::unpack::Engine>(3u)>;
}

//--- argfifo-port-zero.cpp
#include "hal/unpack.h"

void probe()
{
    (void)hal::unpack::Unpacker0.arg_fifo().vector_write_port<0u>();
}

//--- argfifo-port-five.cpp
#include "hal/unpack.h"

void probe()
{
    (void)hal::unpack::Unpacker0.arg_fifo().vector_write_port<5u>();
}

//--- invalid-schedule.cpp
#include "hal/unpack.h"

namespace tdma = hal::tdma;
using namespace hal::unpack;
constexpr auto bd     = tdma::buffer_descriptor<3>;
constexpr auto engine = Unpacker0;
constexpr auto keep   = DataValid::Keep;

void probe()
{
    engine.tile_inc<keep, Tile {.src_tile = 512u}>(bd);
    (void)engine.operation().face_inc<FaceConfig {.dvalid = keep, .dst_face = 4u}>(bd);
    engine.row_inc<RowConfig {.dvalid = keep, .src_row = 16u}>(bd);
    engine.row_broadcast<RowBroadcastConfig {.dvalid = keep, .source = {.src_face = 4u}}>(bd);
    (void)engine.operation().row_broadcast_inc<RowBroadcastIncConfig {.dvalid = keep, .source = {.src_row = 16u}}>(bd);
    engine.to_metadata().tile_inc<keep, Tile {.src_tile = 32u}>(bd);
    engine.row_broadcast_inc<RowBroadcastIncConfig {.dvalid = keep, .inc = {.dst_tile = 4u}}>(bd);
}

//--- runtime-config.cpp
#include "hal/unpack.h"

namespace tdma = hal::tdma;
using namespace hal::unpack;
constexpr auto bd     = tdma::buffer_descriptor<3>;
constexpr auto engine = Unpacker0;
constexpr auto keep   = DataValid::Keep;

void probe(tdma::BufferDescriptorId id, Tile inc, tdma::L1TileStep step, tdma::StrideTileStep stride_step, std::uint32_t rows)
{
    engine.tile<keep>(id);
    (void)engine.operation().tile<keep>(id);
    engine.tile_inc<keep>(bd, inc);
    (void)engine.operation().tile_inc<keep>(bd, inc);
    engine.face<FaceConfig {.dvalid = keep, .src_step = step}>(bd);
    (void)engine.operation().row<RowConfig {.dvalid = keep, .src_step = step}>(bd);
    engine.row_inc<RowConfig {.dvalid = keep, .src_row = rows}>(bd);
    (void)engine.operation().face_inc<FaceConfig {.dvalid = keep, .dst_face = rows}>(bd);
    engine.stride<StrideConfig {.dvalid = keep, .dst_row_inc = rows}>(bd);
    (void)engine.operation().stride_inc<StrideIncConfig {.dvalid = keep, .row_mask = 1u, .tile_step = stride_step}>(bd);
    engine.row_broadcast<RowBroadcastConfig {.dvalid = keep, .source = {.src_row = rows}}>(bd);
    (void)engine.operation().row_broadcast_inc<RowBroadcastIncConfig {.dvalid = keep, .inc = inc}>(bd);
    (void)engine.to_metadata().operation().tile_inc<keep, inc>(bd);
    engine.tilize<TilizeConfig {.dvalid = keep, .dst_z_inc = rows}>(bd);
    (void)engine.operation().clear<ClearConfig {.dvalid = keep, .banks = static_cast<BankScope>(rows)}>();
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
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.tile<hal::unpack::DataValid::Set>(hal::tdma::buffer_descriptor<32>);
}

//--- tile-src-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.tile<hal::unpack::DataValid::Set>(hal::tdma::buffer_descriptor<0>, {.src_tile = 256u});
}

//--- tile-dst-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.tile<hal::unpack::DataValid::Set>(hal::tdma::buffer_descriptor<0>, {.dst_tile = 512u});
}

//--- face-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    using namespace hal::unpack;
    Unpacker1.face<FaceConfig {.dvalid = DataValid::Keep, .src_face = 4u}>(hal::tdma::buffer_descriptor<0>);
    (void)Unpacker1.operation().face<FaceConfig {.dvalid = DataValid::Keep, .dst_face = 4u}>(hal::tdma::buffer_descriptor<0>);
}

//--- face-src-step-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker1.face<hal::unpack::FaceConfig {.dvalid = hal::unpack::DataValid::Keep, .src_step = static_cast<hal::tdma::L1TileStep>(8u)}>(
        hal::tdma::buffer_descriptor<0>);
}

//--- face-dst-step-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker1.face<hal::unpack::FaceConfig {.dvalid = hal::unpack::DataValid::Keep, .dst_step = static_cast<hal::tdma::RegTileStep>(4u)}>(
        hal::tdma::buffer_descriptor<0>);
}

//--- row-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    using namespace hal::unpack;
    constexpr auto bd = hal::tdma::buffer_descriptor<0>;
    Unpacker2.row<RowConfig {.dvalid = DataValid::Set, .src_row = 16u}>(bd);
    Unpacker2.row<RowConfig {.dvalid = DataValid::Set, .dst_row = 16u}>(bd);
    (void)Unpacker2.operation().row<RowConfig {.dvalid = DataValid::Set, .src_face = 4u}>(bd);
    (void)Unpacker2.operation().row<RowConfig {.dvalid = DataValid::Set, .dst_face = 4u}>(bd);
}

//--- stride-row-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.stride<hal::unpack::StrideConfig {.dvalid = hal::unpack::DataValid::Set}>(hal::tdma::buffer_descriptor<0>, {.l1_row = 64u});
}

//--- stride-tile-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.stride<hal::unpack::StrideConfig {.dvalid = hal::unpack::DataValid::Set}>(hal::tdma::buffer_descriptor<0>, {.l1_tile = 8u});
}

//--- stride-dst-row-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.stride<hal::unpack::StrideConfig {.dvalid = hal::unpack::DataValid::Set, .dst_row_inc = 16u}>(hal::tdma::buffer_descriptor<0>);
}

//--- stride-inc-step-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0
        .stride_inc<hal::unpack::StrideIncConfig {.dvalid = hal::unpack::DataValid::Set, .tile_step = static_cast<hal::tdma::StrideTileStep>(8u)}>(
            hal::tdma::buffer_descriptor<0>);
}

//--- bcast-src-tile-5b-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker1.row_broadcast<hal::unpack::RowBroadcastConfig {.dvalid = hal::unpack::DataValid::Set}>(
        hal::tdma::buffer_descriptor<0>, {.src_tile = 32u});
}

//--- bcast-dst-tile-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker1.row_broadcast<hal::unpack::RowBroadcastConfig {.dvalid = hal::unpack::DataValid::Set}>(
        hal::tdma::buffer_descriptor<0>, {.dst_tile = 4u});
}

//--- meta-src-tile-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.to_metadata().tile<hal::unpack::DataValid::Keep>(hal::tdma::buffer_descriptor<0>, {.src_tile = 32u});
}

//--- argfifo-idx-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.arg_fifo().push(hal::unpack::IndexOverride {.tile = 256u});
}

//--- argfifo-addr-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.arg_fifo().push(hal::unpack::AddressOverride<DataFormat::Float32> {.l1_addr_16b = hal::tdma::L1_ADDR_16B_MAX + 1u});
}

//--- argfifo-fmt-2x.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.arg_fifo().push(hal::unpack::AddressOverride<DataFormat::MxFp4_2x_B> {});
}

//--- rv-dst-row-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep, hal::tdma::RvConfig {}>({.dst_row = 1024u});
}

//--- rv-l1-base-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack_inc<hal::unpack::DataValid::Keep, hal::tdma::RvConfig {}>({.l1_addr_16b = hal::tdma::RV_L1_ADDR_16B_MAX + 1u});
}

//--- rv-l1-tile-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep, hal::tdma::RvConfig {}>({.l1_addr_16b = hal::tdma::RV_L1_ADDR_16B_MAX + 1u});
}

//--- rv-bad-src-fmt.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::MxFp4_2x_B};
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep, config>({});
}

//--- rv-stride-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_tilize<hal::unpack::DataValid::Keep, hal::tdma::RvConfig {}>({.tilize_stride = hal::tdma::RV_STRIDE_MAX + 1u});
}

//--- rv-inc-dst-row.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack_inc<hal::unpack::DataValid::Keep, hal::tdma::RvConfig {}>({.dst_row = 4u});
}

//--- rv-tilize-inc-dst-row.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_tilize_inc<hal::unpack::DataValid::Keep, hal::tdma::RvConfig {}>({.dst_row = 4u});
}

//--- rv-2x-to-dest.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::MxFp4, .dst_format = DataFormat::MxFp4_2x_B};
    hal::unpack::Unpacker0.to_dest().rv_unpack<hal::unpack::DataValid::Keep, config>({});
}

//--- rv-2x-to-srcs.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::MxFp4, .dst_format = DataFormat::MxFp4_2x_A};
    hal::unpack::Unpacker2.rv_unpack<hal::unpack::DataValid::Keep, config>({});
}

//--- rv-fp32-to-srca.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Float32, .dst_format = DataFormat::Float32};
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep, config>({});
}

//--- rv-mxfp4-2x-bad-src.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Float16_b, .dst_format = DataFormat::MxFp4_2x_B};
    hal::unpack::Unpacker1.rv_unpack<hal::unpack::DataValid::Keep, config>({});
}

//--- rv-int8-2x-base-quasar.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Int8, .dst_format = DataFormat::Int8_2x};
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep, config>({});
}

//--- rv-l1-only-dst-fmt.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Fp8R, .dst_format = DataFormat::Fp8R};
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep, config>({});
}

//--- rv-cross-domain-pair.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Float32, .dst_format = DataFormat::Int8};
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep, config>({});
}

//--- rv-fp16-to-tf32-dest.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::Float16, .dst_format = DataFormat::Tf32};
    hal::unpack::Unpacker0.to_dest().rv_unpack<hal::unpack::DataValid::Keep, config>({});
}

//--- rv-srcs-tilize.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker2.rv_tilize<hal::unpack::DataValid::Keep, hal::tdma::RvConfig {}>({});
}

//--- rv-srcs-tilize-inc.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker2.rv_tilize_inc<hal::unpack::DataValid::Keep, hal::tdma::RvConfig {}>({});
}

//--- rv-mx-1x16.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.src_format = DataFormat::MxFp4, .tile_size = hal::tdma::TileSize::Face1x16};
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep, config>({});
}

//--- rv-bad-dst-fmt.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.dst_format = DataFormat::Invalid};
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep, config>({});
}

//--- rv-runtime.cpp
#include "hal/unpack.h"

namespace unp  = hal::unpack;
namespace tdma = hal::tdma;

void probe(DataFormat src, DataFormat dst, tdma::TileSize size, bool inc_src, bool inc_dst, bool increment)
{
    unp::Unpacker0.rv_unpack<unp::DataValid::Keep, tdma::RvConfig {.inc_src = inc_src}>({});
    unp::Unpacker1.rv_tilize_inc<unp::DataValid::Set, tdma::RvConfig {.inc_dst = inc_dst}>({});
    unp::Unpacker2.rv_unpack_inc<unp::DataValid::Keep, tdma::RvConfig {.tile_size = size}>({});
    unp::detail::encode_rv_tile<unp::detail::Route::SrcA, unp::DataValid::Set, tdma::RvConfig {.src_format = src}, false>({});
    unp::detail::encode_rv_tilize<unp::detail::Route::Dest, unp::DataValid::Keep, tdma::RvConfig {.dst_format = dst}, true>({});
    unp::detail::encode_rv_common<unp::detail::Route::SrcA, unp::DataValid::Keep, tdma::RvConfig {}, false, increment>(0u, 0u, 0u, 0u);
    unp::Unpacker0.rv_tilize<unp::DataValid::Keep>({.src_format = src, .dst_format = dst, .inc_src = inc_src});
}

//--- rv-tilize-size.cpp
#include "hal/unpack.h"

void probe()
{
    constexpr auto config = hal::tdma::RvConfig {.tile_size = hal::tdma::TileSize::Face16x16};
    hal::unpack::Unpacker0.rv_tilize<hal::unpack::DataValid::Keep, config>({});
}

//--- argfifo-runtime.cpp
#include "hal/unpack.h"

namespace unp = hal::unpack;

void probe(DataFormat push_format, DataFormat encode_format, std::uint32_t word)
{
    unp::Unpacker0.arg_fifo().push(unp::AddressOverride<push_format> {});
    (void)unp::encode(unp::AddressOverride<encode_format> {});
    unp::Unpacker0.arg_fifo().push_raw(word);
}
