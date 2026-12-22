// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

/**
 * @brief Offsets into a memory region, each in its own unit: TileOffset counts tiles, ElementOffset counts elements and
 * ByteOffset counts bytes.
 *
 * In a compute kernel, pass a TileOffset to operand() of a LocalTensorAccessor or a Scratchpad to make an LLK operand
 * that starts that many tiles into the region:
 * @code
 *   LocalTensorAccessor<uint32_t> t(tensor::t);
 *   using Op = LLKOperandFrom<tensor::t>;
 *   Op second_tile = t.operand<Op>(TileOffset{1});
 * @endcode
 * The constructors are explicit, so a call site must spell out the unit, as in TileOffset{n}: operand<Op>({1}) and
 * operand<Op>({}) do not compile. TileOffset{} is offset 0, and so are ElementOffset{} and ByteOffset{}.
 */
struct TileOffset {
    explicit TileOffset() = default;
    constexpr explicit TileOffset(std::uint32_t count) : num_tiles(count) {}

    std::uint32_t num_tiles;
};

// An offset in elements of the region's element type T.
struct ElementOffset {
    explicit ElementOffset() = default;
    constexpr explicit ElementOffset(std::uint32_t count) : num_elements(count) {}

    std::uint32_t num_elements;
};

// An offset in bytes.
struct ByteOffset {
    explicit ByteOffset() = default;
    constexpr explicit ByteOffset(std::uint32_t count) : num_bytes(count) {}

    std::uint32_t num_bytes;
};

static_assert(
    std::is_trivial_v<TileOffset> && std::is_standard_layout_v<TileOffset>, "TileOffset is plain old data (POD)");
static_assert(
    std::is_trivial_v<ElementOffset> && std::is_standard_layout_v<ElementOffset>,
    "ElementOffset is plain old data (POD)");
static_assert(
    std::is_trivial_v<ByteOffset> && std::is_standard_layout_v<ByteOffset>, "ByteOffset is plain old data (POD)");
