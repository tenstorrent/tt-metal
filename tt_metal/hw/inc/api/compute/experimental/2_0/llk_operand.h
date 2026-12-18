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
#include <optional>

#include "api/compute/common_globals.h"                            // DataFormat enum
#include "api/compute/experimental/2_0/internal/llk_descriptor.h"  // LLKMemDescriptor (the ::descriptor NTTP)
#include "llk_assert.h"

#if defined(ENABLE_LLK_ASSERT)
#include <variant>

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

// An operand whose source does not say which of its pages hold data: every tile passes the page check.
struct UncheckedPages {};

// An operand that starts `base_offset_bytes` bytes into the L1 region of a LocalTensorAccessor, whose pages are laid
// out as `layout`.
struct LtaPages {
    tensor_accessor::LtaLayout layout;
    std::uint32_t page_size_bytes;
    std::uint32_t base_offset_bytes;
};

// An operand on an L1 region of `size_bytes` bytes from its base, all of which hold data.
struct RegionBytes {
    std::uint32_t size_bytes;
};

// What an operand knows about which of its pages hold data. Plain data, copied with the operand.
using PageCheck = std::variant<UncheckedPages, LtaPages, RegionBytes>;

// Returns whether the `num_bytes` bytes at `byte_offset` from the operand's base hold data, or no value when the
// operand does not say which of its pages hold data. On a LocalTensorAccessor region, the range holds data when its
// first byte is in a page that holds data.
inline std::optional<bool> holds_data_at(const PageCheck& check, std::uint32_t byte_offset, std::uint32_t num_bytes) {
    if (const LtaPages* lta = std::get_if<LtaPages>(&check)) {
        return tensor_accessor::is_local_page_valid(
            lta->layout, (lta->base_offset_bytes + byte_offset) / lta->page_size_bytes);
    }
    if (const RegionBytes* region = std::get_if<RegionBytes>(&check)) {
        return num_bytes <= region->size_bytes && byte_offset <= region->size_bytes - num_bytes;
    }
    return std::nullopt;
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
    // In LLK debug mode: which of the operand's pages hold data, checked for each tile an op touches.
    detail::PageCheck page_check{};

    // Construct an operand that starts `base_offset_bytes` bytes into the L1 region of a LocalTensorAccessor, whose
    // pages of `page_size_bytes` bytes are laid out as `layout`.
    LLKOperand(
        std::uint32_t addr,
        const tensor_accessor::LtaLayout& layout,
        std::uint32_t page_size_bytes,
        std::uint32_t base_offset_bytes) :
        l1_address(addr), page_check(detail::LtaPages{layout, page_size_bytes, base_offset_bytes}) {}

    // Construct an operand on an L1 region of `region_size_bytes` bytes, all of which hold data (e.g. a Scratchpad).
    LLKOperand(std::uint32_t addr, std::uint32_t region_size_bytes) :
        l1_address(addr), page_check(detail::RegionBytes{region_size_bytes}) {}
#endif

    // The descriptor the LLK APIs accept (buffer L1 format + geometry).
    static constexpr LLKMemDescriptor descriptor = LLKMemDescriptor{Format, Shape};

    /** @brief Whether tile `tile_index` of `op` is in a page that holds data, as LLK ops check in LLK debug mode.
     *
     * Found by argument-dependent lookup: call it unqualified, as is_access_valid(op, tile_index).
     * For an operand that a Scratchpad makes, it returns whether the whole tile is inside the scratchpad.
     * Returns no value outside LLK debug mode, and for an operand that does not say which of its pages hold data
     * (an operand made from a raw L1 address). Unlike an LLK op, it does not assert.
     *
     * @param op         The operand.
     * @param tile_index Index of the tile from the operand's base.
     */
    [[nodiscard]] friend std::optional<bool> is_access_valid(const LLKOperand& op, std::uint32_t tile_index) {
#if defined(ENABLE_LLK_ASSERT)
        constexpr std::uint32_t stride_bytes = tile_stride_words(Format, Shape) * 16;
        return detail::holds_data_at(op.page_check, tile_index * stride_bytes, stride_bytes);
#else
        (void)op;
        (void)tile_index;
        return std::nullopt;
#endif
    }
};

namespace detail {
// Absolute per-tile L1 base for operand `op` at `tile_index` (16B words). Stride folds to a compile-time
// constant via tile_stride_words (one tile's L1 size). Shared by every block/absolute-addressing op.
// In LLK debug mode, LLK_ASSERT checks that the tile is in a page of the operand that holds data.
template <DataFormat Format, TensorShape Shape>
ALWI std::uint32_t tile_address(const LLKOperand<Format, Shape>& op, std::uint32_t tile_index) {
    constexpr std::uint32_t stride = tile_stride_words(Format, Shape);
    LLK_ASSERT(is_access_valid(op, tile_index).value_or(true), "LLK operand tile is in a page with no data");
    return op.l1_address + tile_index * stride;
}
}  // namespace detail

}  // namespace experimental
}  // namespace ckernel
