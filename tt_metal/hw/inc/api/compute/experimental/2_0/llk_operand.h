// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"                            // DataFormat enum
#include "api/compute/experimental/2_0/internal/llk_descriptor.h"  // LLKMemDescriptor (the ::descriptor NTTP)

// =====================================================================================================
// The ONLY public, id-free type kernel authors use: LLKOperand<Format, Shape>. It bundles the two halves of
// "an L1 tile" split by compile-time vs runtime:
//   * Format + Shape are NON-TYPE TEMPLATE PARAMETERS (-ftt-nttp) -- the compile-time "what". They build
//     ::descriptor (an LLKMemDescriptor), forwarded to the LLK as an NTTP so the per-format switches /
//     register writes / asserts fold and DCE away.
//   * l1_address is the ONLY runtime member -- the "where". A runtime value cannot be an NTTP, so the split
//     lives INSIDE the type (NTTP vs member).
// Bundling keeps an address welded to its own descriptor (a wrong pairing is unrepresentable), and lets an op
// derive per-tile addresses internally from the compile-time geometry (see tile_stride_words).
//
// Namespace split: LLKOperand lives in ckernel::experimental (public); ckernel::experimental::detail holds
// internal-only helpers built on it (tile_address). The source (CB / DataflowBuffer / Scratchpad) is NOT
// known here -- source -> operand is done at the call site via the test-common CB helpers
// (cb_operand_helpers.h) or a future accessor's translator.
// =====================================================================================================

namespace ckernel {
namespace experimental {

#ifdef ARCH_QUASAR
// clang-format off
/**
 * Quasar body of the operand. A Quasar unpack/pack addresses L1 as buffer-descriptor base + tile index, so the
 * runtime "where" is three numbers: the base an op init programs into its buffer descriptor (bd_base), the tile index
 * of the operand's first tile relative to that base (entry_idx), and the tile step between its consecutive tiles
 * (stride_tiles). Tile i of the operand is entry_idx + i * stride_tiles. DataflowBuffer::front/back fill all three
 * (bd_base = ring base, so one init covers the whole ring); a raw L1 address is {addr, 0, 1}. entry_idx counts tiles,
 * not DFB entries: front/back scale the entry cursor by the tiles one entry holds (see tile_words).
 *
 * | Param Type | Name         | Description                                             | Type        | Valid Range | Required |
 * |------------|--------------|---------------------------------------------------------|-------------|-------------|----------|
 * | Template   | Format       | Buffer L1 data format                                   | DataFormat  | N/A         | True     |
 * | Template   | Shape        | Tile geometry                                           | TensorShape | N/A         | True     |
 * | Function   | addr         | Buffer-descriptor base address (16B words)              | uint32_t    | N/A         | True     |
 * | Function   | entry        | Tile index of the operand's first tile, from addr       | uint32_t    | < 65536     | False    |
 * | Function   | stride       | Tile step between consecutive tiles of the operand      | uint32_t    | 1 - 255     | False    |
 */
// clang-format on
template <DataFormat Format, TensorShape Shape>
struct LLKOperand {
    std::uint32_t l1_address;   // bd_base: buffer-descriptor base (16B words)
    std::uint16_t entry_idx;    // first tile, relative to l1_address
    std::uint8_t stride_tiles;  // tile step between consecutive tiles
    constexpr explicit LLKOperand(std::uint32_t addr, std::uint32_t entry = 0, std::uint32_t stride = 1) :
        l1_address(addr),
        entry_idx(static_cast<std::uint16_t>(entry)),
        stride_tiles(static_cast<std::uint8_t>(stride)) {}

    // L1 tile index (relative to l1_address) of the operand's tile i.
    constexpr std::uint32_t tile(std::uint32_t i) const { return entry_idx + i * stride_tiles; }

    // The descriptor the LLK APIs accept (buffer L1 format + geometry).
    static constexpr LLKMemDescriptor descriptor = LLKMemDescriptor{Format, Shape};

    // One tile's L1 size in 16B words, the size the host gives a tile of this format (tt::tile_size). Mx tiles are
    // [one scale byte per 32-element block, padded to 16 B | elements at the format's storage width]. DataflowBuffer
    // front/back divide a DFB entry by it to turn the entry cursor into a tile index (an entry may hold several
    // tiles, e.g. a tilize block). 0 only for the Src-register-only formats, which never sit in L1.
    static constexpr std::uint32_t tile_words = []() -> std::uint32_t {
        constexpr std::uint32_t n = Shape.total_tensor_size();
        constexpr std::uint32_t mx_scale_bytes = round_up_l1_words(n / 32u) * 16u;
        switch (Format) {
            case DataFormat::Float32:
            case DataFormat::Tf32:
            case DataFormat::Int32: return round_up_l1_words(n * 4u);
            case DataFormat::Float16:
            case DataFormat::Float16_b:
            case DataFormat::Int16:
            case DataFormat::UInt16: return round_up_l1_words(n * 2u);
            case DataFormat::Fp8R:
            case DataFormat::Fp8P:
            case DataFormat::Int8:
            case DataFormat::UInt8: return round_up_l1_words(n);
            case DataFormat::Int4:
            case DataFormat::UInt4: return round_up_l1_words(n / 2u);
            case DataFormat::MxFp8R:
            case DataFormat::MxFp8P:
            case DataFormat::MxFp6R:
            case DataFormat::MxFp6P:
            case DataFormat::MxInt8: return round_up_l1_words(mx_scale_bytes + n);
            case DataFormat::MxFp4:
            case DataFormat::MxInt4: return round_up_l1_words(mx_scale_bytes + n / 2u);
            case DataFormat::MxInt2: return round_up_l1_words(mx_scale_bytes + n / 4u);
            default: return 0u;
        }
    }();
};
#elif defined(ARCH_BLACKHOLE)
// clang-format off
/**
 * The public id-free operand every 2.0 compute op consumes. Bundles the compile-time "what" (Format + Shape as
 * NTTPs) with the single runtime "where" (l1_address). ::descriptor packs Format+Shape into the LLKMemDescriptor
 * the LLK layer takes as an NTTP. Construct at the call site from an address (e.g. cb_read_address(cb, tile)).
 *
 * | Param Type | Name   | Description                               | Type        | Valid Range | Required |
 * |------------|--------|-------------------------------------------|-------------|-------------|----------|
 * | Template   | Format | Buffer L1 data format                     | DataFormat  | N/A         | True     |
 * | Template   | Shape  | Tile geometry                             | TensorShape | N/A         | True     |
 * | Function   | addr   | Absolute L1 tile base address (16B words) | uint32_t    | N/A         | True     |
 */
// clang-format on
template <DataFormat Format, TensorShape Shape>
struct LLKOperand {
    std::uint32_t l1_address;  // runtime "where"; Format/Shape are the compile-time "what"
    constexpr explicit LLKOperand(std::uint32_t addr) : l1_address(addr) {}

    // The descriptor the LLK APIs accept (buffer L1 format + geometry).
    static constexpr LLKMemDescriptor descriptor = LLKMemDescriptor{Format, Shape};
};
#else
#error "The 2.0 compute API supports Blackhole and Quasar only."
#endif

#ifndef ARCH_QUASAR  // Quasar addresses tiles through the buffer descriptor programmed at init (base + index).
namespace detail {
// Absolute per-tile L1 base for operand `op` at `tile_index` (16B words). Stride folds to a compile-time
// constant via tile_stride_words (one tile's L1 size). Shared by every block/absolute-addressing op.
template <DataFormat Format, TensorShape Shape>
ALWI std::uint32_t tile_address(LLKOperand<Format, Shape> op, std::uint32_t tile_index) {
    constexpr std::uint32_t stride = tile_stride_words(Format, Shape);
    return op.l1_address + tile_index * stride;
}
}  // namespace detail
#endif

}  // namespace experimental
}  // namespace ckernel
