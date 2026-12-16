// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../../utils/helpers.h"
#include "../../utils/validate.h"
#include "../buffer_descriptor.h"
#include "../types.h"
#include "tensix_types.h"

namespace hal::tdma::detail
{

/** @brief Maximum L1 base address in 16-byte units accepted by live-register `RV_UNPACR` / `RV_PACR`. */
inline constexpr std::uint32_t RV_L1_BASE_ADDR_MAX = RV_L1_ADDR_16B_MAX < L1_ADDR_16B_MAX ? RV_L1_ADDR_16B_MAX : L1_ADDR_16B_MAX;

/** @brief Three 32-bit RISC-V register operands consumed by `ttrv_unpacr` and `ttrv_pacr`. */
struct RvWords
{
    std::uint32_t word0 = 0u;
    std::uint32_t word1 = 0u;
    std::uint32_t word2 = 0u;
};

inline constexpr __attribute__((always_inline)) void validate_bd(const BufferDescriptorId bd)
{
    hal::detail::require(is_valid(bd), "BufferDescriptorId must be in [D0, D31]");
}

constexpr std::uint32_t format_bit(const DataFormat format)
{
    const std::uint32_t raw = hal::to_underlying(format);
    return raw < 32u ? (1u << raw) : 0u;
}

/**
 * @brief Validate common bounds and pack the 3-word `RV_UNPACR` / `RV_PACR` payload in physical L1/register terms.
 *
 * Both instructions share the identical physical bit layout:
 * - `word0`: `[28:11]` direct 16B L1 address (non-transform direct mode) or 16-datum L1 row offset (transform mode), `[10:1]` register row, `[0]` dvalid.
 * - `word1`: `[31:16]` 16-datum tilize/untilize stride, `[15:8]` register format, `[7:0]` L1 format.
 * - `word2`: `[26]` L1 tile counter increment, `[25]` register tile counter increment, `[24]` inc_mode,
 *            `[23]` tilize/untilize transform, `[22:20]` tile_size, `[19:2]` 16B L1 base address, `[1:0]` route/engine selector.
 */
template <bool Transform>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_words(
    const std::uint32_t l1_base_addr_16b,
    const std::uint32_t l1_addr_or_row_offset,
    const std::uint32_t reg_row,
    const std::uint32_t dvalid_bit,
    const DataFormat l1_format,
    const DataFormat reg_format,
    const TileSize tile_size,
    const std::uint32_t stride,
    const bool inc_mode,
    const bool inc_l1,
    const bool inc_reg,
    const std::uint32_t selector)
{
    hal::detail::require(reg_row <= RV_REG_ROW_MAX, "RV transfer register row must fit in 10 bits (<= 1023)");
    hal::detail::require(!inc_mode || reg_row == 0u, "RV transfer register row must be 0 when inc_mode is true");
    constexpr std::uint32_t l1_field_limit = Transform ? RV_L1_ROW_OFFSET_MAX : RV_L1_BASE_ADDR_MAX;
    hal::detail::require(l1_addr_or_row_offset <= l1_field_limit, "RV transfer L1 address / row offset exceeds 18-bit hardware limit");
    hal::detail::require(l1_base_addr_16b <= RV_L1_BASE_ADDR_MAX, "RV transfer l1_base_addr_16b must fit in 18 bits and lie within Quasar L1");
    hal::detail::require(is_valid_tile_size(tile_size), "RV transfer tile_size must be a valid hal::tdma::TileSize");
    hal::detail::require(is_valid_format_for_tile_size(l1_format, tile_size), "RV transfer MX L1 formats cannot use TileSize::Face1x16");
    hal::detail::require(stride <= RV_STRIDE_MAX, "RV transfer stride must fit in 16 bits (<= 65535)");

    const std::uint32_t word0 = (l1_addr_or_row_offset << 11u) | (reg_row << 1u) | dvalid_bit;
    const std::uint32_t word1 =
        (stride << 16u) | (static_cast<std::uint32_t>(hal::to_underlying(reg_format)) << 8u) | static_cast<std::uint32_t>(hal::to_underlying(l1_format));
    const std::uint32_t word2 = (static_cast<std::uint32_t>(inc_l1) << 26u) | (static_cast<std::uint32_t>(inc_reg) << 25u) |
                                (static_cast<std::uint32_t>(inc_mode) << 24u) | (static_cast<std::uint32_t>(Transform) << 23u) |
                                (static_cast<std::uint32_t>(hal::to_underlying(tile_size)) << 20u) | (l1_base_addr_16b << 2u) | selector;
    return {word0, word1, word2};
}

} // namespace hal::tdma::detail
