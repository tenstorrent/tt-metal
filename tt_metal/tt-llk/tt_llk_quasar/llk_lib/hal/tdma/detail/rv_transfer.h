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

namespace hal::tdma
{

/**
 * @brief Fixed configuration of an RV_PACR or RV_UNPACR transfer. The operation selects the transform and addressing mode.
 *
 * `inc_src` and `inc_dst` independently advance the respective tile counters after the transfer;
 * neither selects counter-indexed addressing (`_inc`).
 */
struct RvConfig
{
    DataFormat src_format = DataFormat::Float16_b;
    DataFormat dst_format = DataFormat::Float16_b;
    TileSize tile_size    = TileSize::Tile32x32;
    bool inc_src          = false;
    bool inc_dst          = false;
};

namespace detail
{

enum class RvDirection
{
    Pack,
    Unpack,
};

/** @brief Maximum L1 base address in 16-byte units accepted by live-register `RV_UNPACR` / `RV_PACR`. */
inline constexpr std::uint32_t RV_L1_BASE_ADDR_MAX = RV_L1_ADDR_16B_MAX < L1_ADDR_16B_MAX ? RV_L1_ADDR_16B_MAX : L1_ADDR_16B_MAX;

/** @brief Three 32-bit RISC-V register operands consumed by `ttrv_unpacr` and `ttrv_pacr`. */
struct RvWords
{
    std::uint32_t word0 = 0u;
    std::uint32_t word1 = 0u;
    std::uint32_t word2 = 0u;
};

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
template <RvDirection Direction, RvConfig Config, bool Transform, bool Increment, std::uint32_t DValid, std::uint32_t Selector>
inline constexpr __attribute__((always_inline)) RvWords
encode_rv_words(const std::uint32_t l1_base_addr_16b, const std::uint32_t l1_addr_or_row_offset, const std::uint32_t reg_row, const std::uint32_t stride)
{
    constexpr bool pack             = Direction == RvDirection::Pack;
    constexpr DataFormat l1_format  = pack ? Config.dst_format : Config.src_format;
    constexpr DataFormat reg_format = pack ? Config.src_format : Config.dst_format;
    constexpr bool inc_l1           = pack ? Config.inc_dst : Config.inc_src;
    constexpr bool inc_reg          = pack ? Config.inc_src : Config.inc_dst;
    static_assert(is_valid_tile_size(Config.tile_size), "RV transfer tile_size must be a valid hal::tdma::TileSize");
    static_assert(is_valid_format_for_tile_size(l1_format, Config.tile_size), "RV transfer MX L1 formats cannot use TileSize::Face1x16");
    static_assert(!Transform || Config.tile_size == TileSize::Tile32x32, "RV tilize and untilize require TileSize::Tile32x32");

    if constexpr (!Increment)
    {
        hal::detail::require(reg_row <= RV_REG_ROW_MAX, "RV transfer register row must fit in 10 bits (<= 1023)");
    }
    constexpr std::uint32_t l1_field_limit = Transform ? RV_L1_ROW_OFFSET_MAX : RV_L1_BASE_ADDR_MAX;
    hal::detail::require(l1_addr_or_row_offset <= l1_field_limit, "RV transfer L1 address / row offset exceeds 18-bit hardware limit");
    hal::detail::require(l1_base_addr_16b <= RV_L1_BASE_ADDR_MAX, "RV transfer l1_base_addr_16b must fit in 18 bits and lie within Quasar L1");
    hal::detail::require(stride <= RV_STRIDE_MAX, "RV transfer stride must fit in 16 bits (<= 65535)");

    constexpr std::uint32_t formats  = (static_cast<std::uint32_t>(hal::to_underlying(reg_format)) << 8u) | hal::to_underlying(l1_format);
    constexpr std::uint32_t controls = (static_cast<std::uint32_t>(inc_l1) << 26u) | (static_cast<std::uint32_t>(inc_reg) << 25u) |
                                       (static_cast<std::uint32_t>(Increment) << 24u) | (static_cast<std::uint32_t>(Transform) << 23u) |
                                       (static_cast<std::uint32_t>(hal::to_underlying(Config.tile_size)) << 20u) | Selector;
    return {(l1_addr_or_row_offset << 11u) | (Increment ? 0u : reg_row << 1u) | DValid, (stride << 16u) | formats, (l1_base_addr_16b << 2u) | controls};
}

} // namespace detail
} // namespace hal::tdma
