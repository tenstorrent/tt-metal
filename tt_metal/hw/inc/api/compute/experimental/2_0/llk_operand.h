// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"                            // DataFormat enum
#include "api/compute/experimental/2_0/internal/llk_descriptor.h"  // LLKMemDescriptor (the ::descriptor NTTP)
#include "experimental/2_0/llk_formats.h"                          // per-arch tile_stride_words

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
 * A block form (an op over more than one tile) needs stride_tiles == 1 (LLK_ASSERT). On a STRIDED side shared by
 * several threads (stride_tiles > 1) loop the tile forms over the tiles of each wait / reserve; the DFB fixes how many
 * tiles one wait / reserve takes there (one, or this thread's share of the block when the other side is BLOCKED). On
 * an ALL ring the stride is 1 and a multi-tile op reads one producer's region.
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

    // One tile's L1 size in 16B words (see tile_stride_words). DataflowBuffer front/back divide a DFB entry by it to
    // turn the entry cursor into a tile index (an entry may hold several tiles, e.g. a tilize block).
    static constexpr std::uint32_t tile_words = tile_stride_words(Format, Shape);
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

namespace detail {
// The per-tile "where" an LLK exec call takes for tile `tile_index` of operand `op`. Blackhole: the absolute L1
// base of the tile (16B words); the stride folds to a compile-time constant via tile_stride_words (one tile's L1
// size). Quasar: the L1 tile index relative to the buffer-descriptor base the op's init programmed (op.l1_address).
template <DataFormat Format, TensorShape Shape>
ALWI std::uint32_t tile_address(LLKOperand<Format, Shape> op, std::uint32_t tile_index) {
#ifdef ARCH_QUASAR
    return op.tile(tile_index);
#else
    constexpr std::uint32_t stride = tile_stride_words(Format, Shape);
    return op.l1_address + tile_index * stride;
#endif
}

// True iff consecutive tiles of `op` are adjacent in L1 (Quasar: stride_tiles == 1; Blackhole always addresses tiles
// at base + i * stride, so they always are).
template <DataFormat Format, TensorShape Shape>
ALWI bool contiguous([[maybe_unused]] LLKOperand<Format, Shape> op) {
#ifdef ARCH_QUASAR
    return op.stride_tiles == 1;
#else
    return true;
#endif
}
}  // namespace detail

}  // namespace experimental
}  // namespace ckernel

// Debug check at the start of an op (Quasar LLK-assert builds; no code on Blackhole or without asserts): operand `op`
// is based where the last init programmed the buffer descriptor of `engine` (UNP0 / UNP1 on the UNPACK thread, PACK0 on
// the PACK thread). Quasar addresses tiles relative to that base, so an op on another buffer without a re-init would
// silently read or write the init's buffer.
#ifdef ARCH_QUASAR
#define LLK_CHECK_INIT_BASE(TRISC, engine, op)                                                                  \
    TRISC((ckernel::experimental::llk_detail::tdma_guard_check_base<ckernel::experimental::llk_detail::engine>( \
        (op).l1_address)))
#else
#define LLK_CHECK_INIT_BASE(TRISC, engine, op)
#endif
