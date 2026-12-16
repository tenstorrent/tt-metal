// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Positive standalone inclusion + constexpr bit-exact parity across all 32 unpack opcodes, ArgFifo, and RV_UNPACR:
// RUN: %{quasar_tensix_diagnose} %{quasar_unpack_thread} %t/positive.cpp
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
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/bd-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/tile-src-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/tile-dst-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/face-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/face-src-step-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/face-dst-step-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/stride-row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/stride-tile-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/stride-dst-row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/stride-inc-step-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/bcast-src-tile-5b-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/bcast-dst-tile-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/meta-src-tile-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/argfifo-idx-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/argfifo-addr-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/argfifo-fmt-2x.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-dst-row-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-l1-base-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-l1-tile-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-bad-src-fmt.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-stride-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-inc-dst-row.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-tilize-inc-dst-row.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-2x-to-dest.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-2x-to-srcs.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-fp32-to-srca.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-mxfp4-2x-bad-src.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-int8-2x-base-quasar.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-l1-only-dst-fmt.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-cross-domain-pair.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-fp16-to-tf32-dest.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-mx-1x16.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -c %t/rv-bad-dst-fmt.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE

// INVALID_ENGINE: error: static assertion failed: Unpack Engine must be Unpacker0, Unpacker1, or Unpacker2
// INVALID_DVALID: error: static assertion failed: Unpack DataValid must be Keep or Set
// INVALID_MASK_REG: error: static assertion failed: UNPACR STRIDE RowMaskReg must be in [0, 7]
// INVALID_TILIZE_RESET: error: static assertion failed: UNPACR_TILIZE ZCounterReset must be None, SrcZ, DstZ, or Both
// INVALID_TILIZE_SRCZ: error: static assertion failed: UNPACR_TILIZE SrcZInc must be in [0, 3]
// INVALID_TILIZE_DSTZ: error: static assertion failed: UNPACR_TILIZE DstZInc must be in [0, 3]
// INVALID_CLEAR_VAL: error: static assertion failed: UNPACR_NOP ClearValue must be Zero or NegativeInfinity
// INVALID_CLEAR_BANKS: error: static assertion failed: UNPACR_NOP BankScope must be Current or All
// INVALID_BANK_WAIT: error: static assertion failed: UNPACR_NOP BankWait must be FpuBank or UnpackerBank
// INVALID_ARGFIFO_ENGINE: error: static assertion failed: ArgFifo Engine must be Unpacker0, Unpacker1, or Unpacker2
// INVALID_PORT_COUNT: error: static assertion failed: ArgFifo vector_write_port Count must be in [1, 4]
// RV_TILIZE_NO_SRCS: error: static assertion failed: RV_UNPACR tilize does not support Unpacker2 (SrcS)
// TILIZE_NO_SRCS: error: static assertion failed: UNPACR_TILIZE does not support Unpacker2 (SrcS)
// NOP_ONLY_AB: error: static assertion failed: UNPACR_NOP only supports Unpacker0 and Unpacker1
// TO_DEST_UNP0_ONLY: error: static assertion failed: Unpack to_dest() is only supported on Unpacker0
// TO_META_UNP0_ONLY: error: static assertion failed: Unpack to_metadata() is only supported on Unpacker0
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

// 28 regular transfer opcodes (4 routes x 7 opcodes) bit-exact parity against TT_OP_UNPACR*.
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().tile<unp::DataValid::Set>(tdma::buffer_descriptor<31>, {.src_tile = 255u, .dst_tile = 511u})) ==
    TT_OP_UNPACR0_TILE(511u, 255u, 31u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().tile_inc<unp::DataValid::Keep>(tdma::buffer_descriptor<1>, {.src_tile = 17u, .dst_tile = 33u})) ==
    TT_OP_UNPACR0_TILE_INC(33u, 17u, 1u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().face<unp::DataValid::Set>(
        tdma::buffer_descriptor<2>, {.src_face = 3u, .dst_face = 2u, .src_tile_inc = tdma::L1TileStep::Step64, .dst_tile_inc = tdma::RegTileStep::Step4})) ==
    TT_OP_UNPACR0_FACE(2u, 3u, 3u, 7u, 2u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().face_inc<unp::DataValid::Keep>(
        tdma::buffer_descriptor<3>, {.src_face = 1u, .dst_face = 3u, .src_tile_inc = tdma::L1TileStep::Step16, .dst_tile_inc = tdma::RegTileStep::Step2})) ==
    TT_OP_UNPACR0_FACE_INC(3u, 1u, 2u, 5u, 3u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().row<unp::DataValid::Set>(
        tdma::buffer_descriptor<4>,
        {.src_row = 15u, .dst_row = 14u, .src_face = 2u, .dst_face = 1u, .src_tile_inc = tdma::L1TileStep::Step8, .dst_tile_inc = tdma::RegTileStep::Step1})) ==
    TT_OP_UNPACR0_ROW(14u, 15u, 1u, 2u, 1u, 4u, 4u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().row_inc<unp::DataValid::Keep>(
        tdma::buffer_descriptor<5>, {.src_row = 9u, .dst_row = 6u, .src_face = 3u, .dst_face = 0u})) == TT_OP_UNPACR0_ROW_INC(6u, 9u, 0u, 3u, 0u, 0u, 5u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().stride<unp::DataValid::Keep, 7u>(
        tdma::buffer_descriptor<6>, {.l1_row = 63u, .l1_tile = 7u, .dst_row_inc = 15u})) == TT_OP_UNPACR0_STRIDE(15u, 7u, 0u, 7u, 63u, 6u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().stride_inc<unp::DataValid::Set, 4u>(
        tdma::buffer_descriptor<7>, {.l1_row = 12u, .l1_tile_inc = tdma::StrideTileStep::Step128, .dst_row_inc = 0u})) ==
    TT_OP_UNPACR0_STRIDE(0u, 7u, 1u, 4u, 12u, 7u, 1u));

static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().tile<unp::DataValid::Keep>(tdma::buffer_descriptor<8>, {.src_tile = 10u, .dst_tile = 20u})) ==
    TT_OP_UNPACR1_TILE(20u, 10u, 8u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().tile_inc<unp::DataValid::Set>(tdma::buffer_descriptor<9>, {.src_tile = 1u, .dst_tile = 2u})) ==
    TT_OP_UNPACR1_TILE_INC(2u, 1u, 9u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().face<unp::DataValid::Keep>(tdma::buffer_descriptor<10>, {.src_face = 2u, .dst_face = 1u})) ==
    TT_OP_UNPACR1_FACE(1u, 2u, 0u, 0u, 10u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().face_inc<unp::DataValid::Set>(tdma::buffer_descriptor<11>, {.src_face = 1u, .dst_face = 0u})) ==
    TT_OP_UNPACR1_FACE_INC(0u, 1u, 0u, 0u, 11u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().row<unp::DataValid::Keep>(
        tdma::buffer_descriptor<12>, {.src_row = 5u, .dst_row = 4u, .src_face = 1u, .dst_face = 2u})) == TT_OP_UNPACR1_ROW(4u, 5u, 2u, 1u, 0u, 0u, 12u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().row_inc<unp::DataValid::Set>(tdma::buffer_descriptor<13>, {.src_row = 3u, .dst_row = 2u})) ==
    TT_OP_UNPACR1_ROW_INC(2u, 3u, 0u, 0u, 0u, 0u, 13u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().stride_inc<unp::DataValid::Set, 1u>(
        tdma::buffer_descriptor<14>, {.l1_row = 2u, .l1_tile_inc = tdma::StrideTileStep::Step1, .dst_row_inc = 8u})) ==
    TT_OP_UNPACR1_STRIDE(8u, 0u, 1u, 1u, 2u, 14u, 1u));

static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().tile<unp::DataValid::Set>(tdma::buffer_descriptor<15>, {.src_tile = 4u, .dst_tile = 3u})) ==
    TT_OP_UNPACR2_TILE(3u, 4u, 15u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().tile_inc<unp::DataValid::Keep>(tdma::buffer_descriptor<16>, {.src_tile = 1u, .dst_tile = 1u})) ==
    TT_OP_UNPACR2_TILE_INC(1u, 1u, 16u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().face<unp::DataValid::Set>(tdma::buffer_descriptor<17>, {.src_face = 0u, .dst_face = 3u})) ==
    TT_OP_UNPACR2_FACE(3u, 0u, 0u, 0u, 17u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().face_inc<unp::DataValid::Keep>(tdma::buffer_descriptor<18>, {.src_face = 2u, .dst_face = 1u})) ==
    TT_OP_UNPACR2_FACE_INC(1u, 2u, 0u, 0u, 18u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().row<unp::DataValid::Set>(tdma::buffer_descriptor<19>, {.src_row = 7u, .dst_row = 8u})) ==
    TT_OP_UNPACR2_ROW(8u, 7u, 0u, 0u, 0u, 0u, 19u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().row_inc<unp::DataValid::Keep>(tdma::buffer_descriptor<20>, {.src_row = 1u, .dst_row = 2u})) ==
    TT_OP_UNPACR2_ROW_INC(2u, 1u, 0u, 0u, 0u, 0u, 20u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().stride<unp::DataValid::Set, 2u>(
        tdma::buffer_descriptor<21>, {.l1_row = 16u, .l1_tile = 3u, .dst_row_inc = 4u})) == TT_OP_UNPACR2_STRIDE(4u, 3u, 0u, 2u, 16u, 21u, 1u));

static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().tile<unp::DataValid::Keep>(
        tdma::buffer_descriptor<22>, {.src_tile = 6u, .dst_tile = 9u})) == TT_OP_UNPACR_DEST_TILE(9u, 6u, 22u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().tile_inc<unp::DataValid::Set>(
        tdma::buffer_descriptor<23>, {.src_tile = 1u, .dst_tile = 4u})) == TT_OP_UNPACR_DEST_TILE_INC(4u, 1u, 23u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().face<unp::DataValid::Keep>(
        tdma::buffer_descriptor<24>, {.src_face = 3u, .dst_face = 2u})) == TT_OP_UNPACR_DEST_FACE(2u, 3u, 0u, 0u, 24u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().face_inc<unp::DataValid::Set>(
        tdma::buffer_descriptor<25>, {.src_face = 1u, .dst_face = 1u})) == TT_OP_UNPACR_DEST_FACE_INC(1u, 1u, 0u, 0u, 25u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().row<unp::DataValid::Keep>(tdma::buffer_descriptor<26>, {.src_row = 10u, .dst_row = 11u})) ==
    TT_OP_UNPACR_DEST_ROW(11u, 10u, 0u, 0u, 0u, 0u, 26u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().row_inc<unp::DataValid::Set>(
        tdma::buffer_descriptor<27>, {.src_row = 12u, .dst_row = 13u})) == TT_OP_UNPACR_DEST_ROW_INC(13u, 12u, 0u, 0u, 0u, 0u, 27u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().stride<unp::DataValid::Keep, 5u>(
        tdma::buffer_descriptor<28>, {.l1_row = 40u, .l1_tile = 6u, .dst_row_inc = 12u})) == TT_OP_UNPACR_DEST_STRIDE(12u, 6u, 0u, 5u, 40u, 28u, 0u));

// Special opcodes: UNPACR_TILIZE, UNPACR_TILE_MISC (metadata & 4 row broadcasts), UNPACR_NOP.
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().tilize<unp::DataValid::Set, tdma::ZCounterReset::None, 3u, 2u>(tdma::buffer_descriptor<0>)) ==
    TT_OP_UNPACR_TILIZE(0u, 0u, 2u, 3u, 0u, 0u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().tilize<unp::DataValid::Keep, tdma::ZCounterReset::DstZ, 1u, 0u>(tdma::buffer_descriptor<1>)) ==
    TT_OP_UNPACR_TILIZE(0u, 2u, 0u, 1u, 1u, 1u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().tilize<unp::DataValid::Set, tdma::ZCounterReset::Both, 0u, 1u>(
        tdma::buffer_descriptor<2>)) == TT_OP_UNPACR_TILIZE(0u, 3u, 1u, 0u, 3u, 2u, 1u));

static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_metadata().operation().tile<unp::DataValid::Keep>(
        tdma::buffer_descriptor<3>, {.src_tile = 31u, .dst_tile = 3u})) == TT_OP_UNPACR_TILE_MISC(0u, 0u, 0u, 3u, 31u, 3u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_metadata().operation().tile_inc<unp::DataValid::Set>(
        tdma::buffer_descriptor<4>, {.src_tile = 1u, .dst_tile = 2u})) == TT_OP_UNPACR_TILE_MISC(0u, 0u, 1u, 2u, 1u, 4u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.operation().row_broadcast<unp::DataValid::Set>(
        tdma::buffer_descriptor<5>, {.src_tile = 31u, .dst_tile = 3u, .src_face = 3u, .src_row = 15u})) ==
    TT_OP_UNPACR_TILE_MISC(3u, 0x3fu, 0u, 3u, 31u, 5u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker1.operation().row_broadcast_inc<unp::DataValid::Keep>(
        tdma::buffer_descriptor<6>, {.src_tile = 2u, .dst_tile = 1u, .src_face = 2u, .src_row = 7u})) ==
    TT_OP_UNPACR_TILE_MISC(4u, (7u << 2u) | 2u, 1u, 1u, 2u, 6u, 0u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker2.operation().row_broadcast<unp::DataValid::Set>(
        tdma::buffer_descriptor<7>, {.src_tile = 0u, .dst_tile = 0u, .src_face = 1u, .src_row = 0u})) == TT_OP_UNPACR_TILE_MISC(5u, 1u, 0u, 0u, 0u, 7u, 1u));
static_assert(
    static_cast<std::uint32_t>(unp::Unpacker0.to_dest().operation().row_broadcast_inc<unp::DataValid::Keep>(
        tdma::buffer_descriptor<8>, {.src_tile = 5u, .dst_tile = 2u, .src_face = 0u, .src_row = 11u})) ==
    TT_OP_UNPACR_TILE_MISC(6u, 11u << 2u, 1u, 2u, 5u, 8u, 0u));

static_assert(
    static_cast<std::uint32_t>(
        unp::Unpacker0.operation().clear<unp::DataValid::Set, unp::ClearValue::NegativeInfinity, unp::BankScope::All, unp::BankWait::UnpackerBank>()) ==
    TT_OP_UNPACR_NOP(0u, 1u, 1u, 1u, 1u, 0u));
static_assert(static_cast<std::uint32_t>(unp::Unpacker1.operation().clear<unp::DataValid::Keep>()) == TT_OP_UNPACR_NOP(1u, 0u, 0u, 0u, 0u, 0u));
static_assert(static_cast<std::uint32_t>(unp::Unpacker0.operation().set_dvalid()) == TT_OP_UNPACR_NOP(0u, 0u, 0u, 0u, 0u, 2u));
static_assert(static_cast<std::uint32_t>(unp::Unpacker1.operation().set_dvalid<unp::BankWait::UnpackerBank>()) == TT_OP_UNPACR_NOP(1u, 0u, 1u, 0u, 0u, 2u));

// ArgFifo Mode 0 / Mode 1 payload packing.
static_assert(unp::encode(unp::IndexOverride {.tile = 0xa5u, .face = 3u, .row = 12u}) == ((12u << 10u) | (3u << 8u) | 0xa5u));
static_assert(
    unp::encode(unp::AddressOverride {.l1_addr_16b = tdma::L1_ADDR_16B_MAX, .format = DataFormat::UInt4}) ==
    ((static_cast<std::uint32_t>(DataFormat::UInt4) << 20u) | tdma::L1_ADDR_16B_MAX));

// RV_UNPACR 3-word bitfield encoding (direct/inc whole-tile and direct/inc tilize).
constexpr unp::detail::RvWords rv_w = unp::detail::encode_rv_tilize<unp::detail::Route::SrcB, unp::DataValid::Set, true>(unp::RvTilize {
    .l1_base_addr_16b = 0x12345u,
    .l1_row_offset    = 0x2abcdu,
    .src_format       = DataFormat::MxFp4,
    .dst_format       = DataFormat::MxFp4_2x_B,
    .tilize_stride    = 0xbeefu,
    .inc_src          = true,
    .inc_dst          = false,
});
static_assert(rv_w.word0 == ((0x2abcdu << 11u) | 1u));
static_assert(rv_w.word1 == ((0xbeefu << 16u) | (static_cast<std::uint32_t>(DataFormat::MxFp4_2x_B) << 8u) | static_cast<std::uint32_t>(DataFormat::MxFp4)));
static_assert(rv_w.word2 == ((1u << 26u) | (0u << 25u) | (1u << 24u) | (1u << 23u) | (0u << 20u) | (0x12345u << 2u) | 1u));

constexpr unp::detail::RvWords rv_tilize_direct_w = unp::detail::encode_rv_tilize<unp::detail::Route::SrcA, unp::DataValid::Keep, false>(unp::RvTilize {
    .l1_base_addr_16b = 0x400u,
    .l1_row_offset    = 0x10u,
    .dst_row          = 0x20u,
    .src_format       = DataFormat::Float16_b,
    .dst_format       = DataFormat::Float16_b,
    .tilize_stride    = 0x80u,
});
static_assert(rv_tilize_direct_w.word0 == ((0x10u << 11u) | (0x20u << 1u)));
static_assert(
    rv_tilize_direct_w.word1 ==
    ((0x80u << 16u) | (static_cast<std::uint32_t>(DataFormat::Float16_b) << 8u) | static_cast<std::uint32_t>(DataFormat::Float16_b)));
static_assert(rv_tilize_direct_w.word2 == ((1u << 23u) | (0x400u << 2u) | 0u));

constexpr unp::detail::RvWords rv_tile_w = unp::detail::encode_rv_tile<unp::detail::Route::Dest, unp::DataValid::Keep, false>(unp::RvTile {
    .l1_addr_16b = 0x200u,
    .dst_row     = 16u,
    .src_format  = DataFormat::Float32,
    .dst_format  = DataFormat::Float32,
    .tile_size   = tdma::TileSize::Face8x16,
});
static_assert(rv_tile_w.word0 == ((0x200u << 11u) | (16u << 1u)));
static_assert(rv_tile_w.word1 == 0u);
static_assert(rv_tile_w.word2 == ((2u << 20u) | 3u));

constexpr unp::detail::RvWords rv_inc_w = unp::detail::encode_rv_tile<unp::detail::Route::SrcS, unp::DataValid::Set, true>(unp::RvTile {
    .l1_addr_16b = 0x100u,
    .src_format  = DataFormat::Float32,
    .dst_format  = DataFormat::Float32,
    .tile_size   = tdma::TileSize::Face16x16,
    .inc_src     = true,
    .inc_dst     = true,
});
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
    hal::unpack::Unpacker0.tile<static_cast<hal::unpack::DataValid>(2u)>(hal::tdma::buffer_descriptor<0>);
}

//--- stride-mask-oob.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0.stride<hal::unpack::DataValid::Set, 8u>(hal::tdma::buffer_descriptor<0>);
}

//--- srcs-tilize.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker2.tilize<hal::unpack::DataValid::Set>(hal::tdma::buffer_descriptor<0>);
}

//--- tilize-forged-reset.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0.tilize<hal::unpack::DataValid::Set, static_cast<hal::tdma::ZCounterReset>(4u)>(hal::tdma::buffer_descriptor<0>);
}

//--- tilize-srcz-oob.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0.tilize<hal::unpack::DataValid::Set, hal::tdma::ZCounterReset::None, 4u, 0u>(hal::tdma::buffer_descriptor<0>);
}

//--- tilize-dstz-oob.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0.to_dest().tilize<hal::unpack::DataValid::Keep, hal::tdma::ZCounterReset::None, 0u, 4u>(hal::tdma::buffer_descriptor<0>);
}

//--- srcs-clear.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker2.clear<hal::unpack::DataValid::Keep>();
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
    hal::unpack::Unpacker0.clear<hal::unpack::DataValid::Keep, static_cast<hal::unpack::ClearValue>(2u)>();
}

//--- clear-forged-banks.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0.clear<hal::unpack::DataValid::Keep, hal::unpack::ClearValue::Zero, static_cast<hal::unpack::BankScope>(2u)>();
}

//--- clear-forged-wait.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker0
        .clear<hal::unpack::DataValid::Keep, hal::unpack::ClearValue::Zero, hal::unpack::BankScope::Current, static_cast<hal::unpack::BankWait>(2u)>();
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

//--- bd-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.tile<hal::unpack::DataValid::Set>(static_cast<hal::tdma::BufferDescriptorId>(32u));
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
    hal::unpack::Unpacker1.face<hal::unpack::DataValid::Keep>(hal::tdma::buffer_descriptor<0>, {.src_face = 4u});
}

//--- face-src-step-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker1.face<hal::unpack::DataValid::Keep>(hal::tdma::buffer_descriptor<0>, {.src_tile_inc = static_cast<hal::tdma::L1TileStep>(8u)});
}

//--- face-dst-step-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker1.face<hal::unpack::DataValid::Keep>(hal::tdma::buffer_descriptor<0>, {.dst_tile_inc = static_cast<hal::tdma::RegTileStep>(4u)});
}

//--- row-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker2.row<hal::unpack::DataValid::Set>(hal::tdma::buffer_descriptor<0>, {.dst_row = 16u});
}

//--- stride-row-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.stride<hal::unpack::DataValid::Set>(hal::tdma::buffer_descriptor<0>, {.l1_row = 64u});
}

//--- stride-tile-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.stride<hal::unpack::DataValid::Set>(hal::tdma::buffer_descriptor<0>, {.l1_tile = 8u});
}

//--- stride-dst-row-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.stride<hal::unpack::DataValid::Set>(hal::tdma::buffer_descriptor<0>, {.dst_row_inc = 16u});
}

//--- stride-inc-step-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.stride_inc<hal::unpack::DataValid::Set>(
        hal::tdma::buffer_descriptor<0>, {.l1_tile_inc = static_cast<hal::tdma::StrideTileStep>(8u)});
}

//--- bcast-src-tile-5b-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker1.row_broadcast<hal::unpack::DataValid::Set>(hal::tdma::buffer_descriptor<0>, {.src_tile = 32u});
}

//--- bcast-dst-tile-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker1.row_broadcast<hal::unpack::DataValid::Set>(hal::tdma::buffer_descriptor<0>, {.dst_tile = 4u});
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
    hal::unpack::Unpacker0.arg_fifo().push(hal::unpack::AddressOverride {.l1_addr_16b = hal::tdma::L1_ADDR_16B_MAX + 1u});
}

//--- argfifo-fmt-2x.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.arg_fifo().push(hal::unpack::AddressOverride {.format = DataFormat::MxFp4_2x_B});
}

//--- rv-dst-row-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep>(hal::unpack::RvTile {.dst_row = 1024u});
}

//--- rv-l1-base-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack_inc<hal::unpack::DataValid::Keep>(hal::unpack::RvTile {.l1_addr_16b = hal::tdma::RV_L1_ADDR_16B_MAX + 1u});
}

//--- rv-l1-tile-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep>(hal::unpack::RvTile {.l1_addr_16b = hal::tdma::RV_L1_ADDR_16B_MAX + 1u});
}

//--- rv-bad-src-fmt.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep>(hal::unpack::RvTile {.src_format = DataFormat::MxFp4_2x_B});
}

//--- rv-stride-oob.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_tilize<hal::unpack::DataValid::Keep>(hal::unpack::RvTilize {.tilize_stride = hal::tdma::RV_STRIDE_MAX + 1u});
}

//--- rv-inc-dst-row.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack_inc<hal::unpack::DataValid::Keep>(hal::unpack::RvTile {.dst_row = 4u});
}

//--- rv-tilize-inc-dst-row.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_tilize_inc<hal::unpack::DataValid::Keep>(hal::unpack::RvTilize {.dst_row = 4u});
}

//--- rv-2x-to-dest.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.to_dest().rv_unpack<hal::unpack::DataValid::Keep>(
        hal::unpack::RvTile {.src_format = DataFormat::MxFp4, .dst_format = DataFormat::MxFp4_2x_B});
}

//--- rv-2x-to-srcs.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker2.rv_unpack<hal::unpack::DataValid::Keep>(hal::unpack::RvTile {.src_format = DataFormat::MxFp4, .dst_format = DataFormat::MxFp4_2x_A});
}

//--- rv-fp32-to-srca.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep>(hal::unpack::RvTile {.src_format = DataFormat::Float32, .dst_format = DataFormat::Float32});
}

//--- rv-mxfp4-2x-bad-src.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker1.rv_unpack<hal::unpack::DataValid::Keep>(
        hal::unpack::RvTile {.src_format = DataFormat::Float16_b, .dst_format = DataFormat::MxFp4_2x_B});
}

//--- rv-int8-2x-base-quasar.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep>(hal::unpack::RvTile {.src_format = DataFormat::Int8, .dst_format = DataFormat::Int8_2x});
}

//--- rv-l1-only-dst-fmt.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep>(hal::unpack::RvTile {.src_format = DataFormat::Fp8R, .dst_format = DataFormat::Fp8R});
}

//--- rv-cross-domain-pair.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep>(hal::unpack::RvTile {.src_format = DataFormat::Float32, .dst_format = DataFormat::Int8});
}

//--- rv-fp16-to-tf32-dest.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.to_dest().rv_unpack<hal::unpack::DataValid::Keep>(
        hal::unpack::RvTile {.src_format = DataFormat::Float16, .dst_format = DataFormat::Tf32});
}

//--- rv-srcs-tilize.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker2.rv_tilize<hal::unpack::DataValid::Keep>({});
}

//--- rv-srcs-tilize-inc.cpp
#include "hal/unpack.h"

void probe()
{
    hal::unpack::Unpacker2.rv_tilize_inc<hal::unpack::DataValid::Keep>({});
}

//--- rv-mx-1x16.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep>(
        hal::unpack::RvTile {.src_format = DataFormat::MxFp4, .tile_size = hal::tdma::TileSize::Face1x16});
}

//--- rv-bad-dst-fmt.cpp
#include "hal/unpack.h"

extern "C" void probe()
{
    hal::unpack::Unpacker0.rv_unpack<hal::unpack::DataValid::Keep>(hal::unpack::RvTile {.dst_format = DataFormat::Invalid});
}
