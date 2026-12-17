// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_objdump} -h %t/codegen.o | FileCheck %s --check-prefix=NO_RODATA
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
//
// NO_RODATA-NOT: .rodata
// clang-format on

// Compare each hal::unpack ArgFifo and RV_UNPACR function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

//--- common.h
#pragma once

#include <cstdint>

#include "hal/tdma.h"
#include "hal/unpack.h"
#include "tt_t6_trisc_map.h"

//--- codegen.cpp
#include "common.h"

namespace tdma = hal::tdma;
namespace unp  = hal::unpack;

// -----------------------------------------------------------------------------
// ArgFifo MMIO: scalar push (+0x30), vector_write_port<1..4> addresses, is_empty/clear (+0x80)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) bool arg_fifo_ops(const std::uint32_t tile, const std::uint32_t l1_addr)
{
    unp::Unpacker0.arg_fifo().push(unp::IndexOverride {.tile = tile, .face = 2u, .row = 5u});
    unp::Unpacker0.arg_fifo().push(unp::AddressOverride<DataFormat::Float16_b> {.l1_addr_16b = l1_addr});
    unp::Unpacker1.arg_fifo().push(unp::IndexOverride {.tile = 0x78u});
    unp::Unpacker2.arg_fifo().clear();
    return unp::Unpacker0.arg_fifo().is_empty();
}

extern "C" __attribute__((noinline, used)) bool reference_arg_fifo_ops(const std::uint32_t tile, const std::uint32_t l1_addr)
{
    *reinterpret_cast<volatile std::uint32_t*>(UNPACKER_ARG_MAILBOX_BASE0 + 0x30u) = (5u << 10u) | (2u << 8u) | tile;
    *reinterpret_cast<volatile std::uint32_t*>(UNPACKER_ARG_MAILBOX_BASE0 + 0x30u) = (static_cast<std::uint32_t>(DataFormat::Float16_b) << 20u) | l1_addr;
    *reinterpret_cast<volatile std::uint32_t*>(UNPACKER_ARG_MAILBOX_BASE1 + 0x30u) = 0x78u;
    *reinterpret_cast<volatile std::uint32_t*>(UNPACKER_ARG_MAILBOX_BASE2 + 0x80u) = 0u;
    return (*reinterpret_cast<volatile std::uint32_t*>(UNPACKER_ARG_MAILBOX_BASE0 + 0x80u) & 1u) != 0u;
}

extern "C" __attribute__((noinline, used)) std::uintptr_t arg_fifo_vector_ports()
{
    return reinterpret_cast<std::uintptr_t>(unp::Unpacker1.arg_fifo().vector_write_port<4u>()) ^
           reinterpret_cast<std::uintptr_t>(unp::Unpacker2.arg_fifo().vector_write_port<2u>());
}

extern "C" __attribute__((noinline, used)) std::uintptr_t reference_arg_fifo_vector_ports()
{
    return (UNPACKER_ARG_MAILBOX_BASE1 + 0x00u) ^ (UNPACKER_ARG_MAILBOX_BASE2 + 0x20u);
}

// -----------------------------------------------------------------------------
// RV_UNPACR: direct whole-tile, counter-indexed whole-tile, and tilize transfers
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void rv_unpack_tile(const std::uint32_t tile_addr, const std::uint32_t dst_row)
{
    constexpr auto config = tdma::RvConfig {.src_format = DataFormat::Float16_b, .dst_format = DataFormat::Float16_b, .tile_size = tdma::TileSize::Tile32x32};
    unp::Unpacker0.rv_unpack<unp::DataValid::Set, config>({.l1_addr_16b = tile_addr, .dst_row = dst_row});
}

extern "C" __attribute__((noinline, used)) void reference_rv_unpack_tile(const std::uint32_t tile_addr, const std::uint32_t dst_row)
{
    const std::uint32_t word0 = (tile_addr << 11u) | (dst_row << 1u) | 1u;
    const std::uint32_t word1 = (static_cast<std::uint32_t>(DataFormat::Float16_b) << 8u) | static_cast<std::uint32_t>(DataFormat::Float16_b);
    const std::uint32_t word2 = 0u;
    asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(word0), "r"(word1), "r"(word2));
}

extern "C" __attribute__((noinline, used)) void rv_unpack_inc_mode(const std::uint32_t base_addr)
{
    constexpr tdma::RvConfig config {
        .src_format = DataFormat::Float32,
        .dst_format = DataFormat::Float32,
        .tile_size  = tdma::TileSize::Face16x16,
        .inc_src    = true,
    };
    unp::Unpacker2.rv_unpack_inc<unp::DataValid::Set, config>({.l1_addr_16b = base_addr});
}

extern "C" __attribute__((noinline, used)) void reference_rv_unpack_inc_mode(const std::uint32_t base_addr)
{
    const std::uint32_t word0 = 1u;
    const std::uint32_t word1 = 0u;
    const std::uint32_t word2 = (1u << 26u) | (1u << 24u) | (1u << 20u) | (base_addr << 2u) | 2u;
    asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(word0), "r"(word1), "r"(word2));
}

extern "C" __attribute__((noinline, used)) void rv_unpack_tilize(const std::uint32_t base_addr, const std::uint32_t offset, const std::uint32_t stride)
{
    constexpr tdma::RvConfig config {.inc_src = true, .inc_dst = true};
    unp::Unpacker0.to_dest().rv_tilize_inc<unp::DataValid::Keep, config>({.l1_base_addr_16b = base_addr, .l1_row_offset = offset, .tilize_stride = stride});
}

extern "C" __attribute__((noinline, used)) void reference_rv_unpack_tilize(
    const std::uint32_t base_addr, const std::uint32_t offset, const std::uint32_t stride)
{
    const std::uint32_t word0 = offset << 11u;
    const std::uint32_t word1 = (stride << 16u) | (static_cast<std::uint32_t>(DataFormat::Float16_b) << 8u) | static_cast<std::uint32_t>(DataFormat::Float16_b);
    const std::uint32_t word2 = (1u << 26u) | (1u << 25u) | (1u << 24u) | (1u << 23u) | (base_addr << 2u) | 3u;
    asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(word0), "r"(word1), "r"(word2));
}

//--- asserts.cpp
#include "common.h"

namespace tdma = hal::tdma;
namespace unp  = hal::unpack;

// ASSERT-LABEL: <assert_valid_constants>:
// ASSERT-NOT: ebreak
// ASSERT: ret
extern "C" __attribute__((noinline, used)) void assert_valid_constants()
{
    unp::Unpacker0.arg_fifo().push(unp::IndexOverride {.tile = 255u, .face = 3u, .row = 15u});
    unp::Unpacker1.arg_fifo().push(unp::AddressOverride<DataFormat::UInt4> {.l1_addr_16b = tdma::L1_ADDR_16B_MAX});
    constexpr auto config = tdma::RvConfig {.src_format = DataFormat::MxFp4, .dst_format = DataFormat::MxFp4_2x_B};
    unp::Unpacker1.rv_tilize<unp::DataValid::Set, config>({
        .l1_base_addr_16b = tdma::L1_ADDR_16B_MAX,
        .l1_row_offset    = tdma::RV_L1_ROW_OFFSET_MAX,
        .dst_row          = tdma::RV_REG_ROW_MAX,
        .tilize_stride    = tdma::RV_STRIDE_MAX,
    });
}

// ASSERT-LABEL: <checked_arg_fifo_index>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_arg_fifo_index(const std::uint32_t tile)
{
    unp::Unpacker0.arg_fifo().push(unp::IndexOverride {.tile = tile});
}

// ASSERT-LABEL: <checked_arg_fifo_address>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_arg_fifo_address(const std::uint32_t addr)
{
    unp::Unpacker0.arg_fifo().push(unp::AddressOverride<DataFormat::Float16_b> {.l1_addr_16b = addr});
}

// ASSERT-LABEL: <checked_rv_unpack>:
// ASSERT: ebreak
extern "C" __attribute__((noinline, used)) void checked_rv_unpack(const std::uint32_t dst_row)
{
    unp::Unpacker0.rv_unpack<unp::DataValid::Keep, tdma::RvConfig {}>({.dst_row = dst_row});
}
