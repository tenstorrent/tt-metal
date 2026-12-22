// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The experimental 2.0 compute API is Blackhole-only this phase. llk_operand.h is included by every 2.0 op
// header, so guarding it here hard-fails the compile of any 2.0 kernel built for another arch.
#ifndef ARCH_BLACKHOLE
#error "The experimental 2.0 compute API (LLKOperand) is Blackhole-only; build with ARCH_BLACKHOLE defined."
#endif

#include <cstdint>

#include "api/compute/common_globals.h"                            // DataFormat enum
#include "api/compute/experimental/2_0/internal/llk_descriptor.h"  // LLKMemDescriptor (the ::descriptor NTTP)
#include "api/access_validity.h"
#include "api/offset.h"
#include "llk_assert.h"

#if defined(ENABLE_LLK_ASSERT)
#include <variant>

#include "internal/local_mem/region_check.h"
#include "internal/tensor/lta_layout.h"
#endif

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

#if defined(ENABLE_LLK_ASSERT)
namespace detail {

// An operand that is not checked: every tile passes. Its source has no bound to give (for example, the operand was
// made from a raw L1 address), or its source was made with BoundsCheckPolicy::Off.
struct UncheckedPages {};

// An operand that starts `base_offset_bytes` bytes into the L1 region of a LocalTensorAccessor, whose pages are laid
// out as `layout`.
struct LtaPages {
    tensor_accessor::LtaLayout layout;
    std::uint32_t page_size_bytes;
    std::uint32_t base_offset_bytes;
};

// An operand on an L1 region of `size_bytes` bytes from its base: a byte passes the check when it is inside the region.
struct RegionBytes {
    std::uint32_t size_bytes;
};

// The bounds check an operand carries: which of the bytes from its base it may touch. Plain data, copied with the
// operand.
using PageCheck = std::variant<UncheckedPages, LtaPages, RegionBytes>;

// Returns whether the `num_bytes` bytes at byte `byte_offset` from the operand's base pass the bounds check `check`, by
// the rule of the operand's source: with LtaPages, every byte must be in a page that holds tensor data, as for a
// LocalTensorAccessor; with RegionBytes, every byte must be inside the region, as for a Scratchpad. Returns Unknown
// when the check is UncheckedPages. An empty range is Valid when a check applies.
constexpr AccessValidity check_bytes(const PageCheck& check, std::uint64_t byte_offset, std::uint64_t num_bytes) {
    if (const LtaPages* lta = std::get_if<LtaPages>(&check)) {
        return tensor_accessor::check_local_bytes(
            lta->layout, lta->page_size_bytes, lta->base_offset_bytes + byte_offset, num_bytes);
    }
    if (const RegionBytes* region = std::get_if<RegionBytes>(&check)) {
        return local_mem::detail::check_region_range(byte_offset, num_bytes, region->size_bytes);
    }
    return AccessValidity::Unknown;
}

}  // namespace detail
#endif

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

#if defined(ENABLE_LLK_ASSERT)
    // In LLK debug mode: the operand's bounds check, checked for each tile an op touches.
    detail::PageCheck page_check{};

    // The check types, named through the operand type so that the operand's sources can build them.
    using PageCheck = detail::PageCheck;
    using UncheckedPages = detail::UncheckedPages;
    using LtaPages = detail::LtaPages;
    using RegionBytes = detail::RegionBytes;

    // Construct an operand that checks each tile an op touches with `check`.
    constexpr LLKOperand(std::uint32_t addr, const PageCheck& check) : l1_address(addr), page_check(check) {}
#endif

    // The descriptor the LLK APIs accept (buffer L1 format + geometry).
    static constexpr LLKMemDescriptor descriptor = LLKMemDescriptor{Format, Shape};

    /** @brief Whether the `extent` tiles at tile `offset` of `op` pass the operand's bounds check, as LLK ops check in
     * LLK debug mode.
     *
     * Found by argument-dependent lookup: call it unqualified, as check_memory_access(op, TileOffset{i}).
     * Tiles count from where the operand starts. The tiles are checked as the bytes they cover, by the same rule the
     * operand's source applies to a ByteOffset (see api/bounds_check_policy.h). For a LocalTensorAccessor, every byte
     * must be in a page that holds tensor data. For a Scratchpad, every byte must be inside the scratchpad. Returns
     * Unknown outside LLK debug mode, for an operand whose source was made with BoundsCheckPolicy::Off, for an operand
     * on a LocalTensorAccessor that does not know which of its pages hold tensor data, and for an operand made from a
     * raw L1 address. Unlike an LLK op, it does not assert.
     *
     * @param op     The operand.
     * @param offset Index of the first tile of the range, from the operand's base.
     * @param extent Number of tiles in the range. An empty range is Valid when the operand is checked.
     */
    [[nodiscard]] friend constexpr AccessValidity check_memory_access(
        const LLKOperand& op, TileOffset offset, std::uint32_t extent = 1) {
#if defined(ENABLE_LLK_ASSERT)
        // tile_stride_words is in 16-byte L1 words.
        constexpr std::uint64_t tile_bytes = tile_stride_words(descriptor) * 16;
        return detail::check_bytes(op.page_check, offset.num_tiles * tile_bytes, extent * tile_bytes);
#else
        (void)op;
        (void)offset;
        (void)extent;
        return AccessValidity::Unknown;
#endif
    }
};

namespace detail {
// Absolute per-tile L1 base for operand `op` at `tile_index` (16B words). Stride folds to a compile-time
// constant via tile_stride_words (one tile's L1 size). Shared by every block/absolute-addressing op.
// In LLK debug mode, LLK_ASSERT checks that the tile passes the operand's bounds check.
template <DataFormat Format, TensorShape Shape>
ALWI std::uint32_t tile_address(const LLKOperand<Format, Shape>& op, std::uint32_t tile_index) {
    constexpr std::uint32_t stride = tile_stride_words(Format, Shape);
    LLK_ASSERT(
        check_memory_access(op, TileOffset{tile_index}) != AccessValidity::Invalid,
        "LLK operand tile fails the operand's bounds check");
    return op.l1_address + tile_index * stride;
}
}  // namespace detail

}  // namespace experimental
}  // namespace ckernel
