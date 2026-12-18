// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

/**
 * @brief An offset from the base of an L1 region, in tiles of the LLK operand made at it.
 *
 * In a compute kernel, pass it to operand() of a LocalTensorAccessor or a Scratchpad to make an LLK operand that
 * starts that many tiles into the region:
 * @code
 *   LocalTensorAccessor<uint32_t> t(tensor::t);
 *   using Op = LLKOperandFrom<tensor::t>;
 *   Op second_tile = t.operand<Op>(TileOffset{1});
 * @endcode
 * The constructors are explicit, so a call site must spell out TileOffset{n}: operand<Op>({1}) and operand<Op>({}) do
 * not compile. TileOffset{} is offset 0.
 */
struct TileOffset {
    explicit TileOffset() = default;
    constexpr explicit TileOffset(std::uint32_t count) : num_tiles(count) {}

    std::uint32_t num_tiles;
};

static_assert(
    std::is_trivial_v<TileOffset> && std::is_standard_layout_v<TileOffset>, "TileOffset is plain old data (POD)");
