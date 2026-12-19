// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../utils/helpers.h"

namespace hal::tdma
{

/** @brief Maximum 8-bit L1-side tile offset / increment (`UNPACR*_TILE` src, `PACR*_TILE` dst; `0..255`). */
inline constexpr std::uint32_t L1_TILE_IDX_MAX = 0xffu;

/** @brief Maximum 9-bit register-side tile offset / increment (`UNPACR*_TILE` dst, `PACR*_TILE` src; `0..511`). */
inline constexpr std::uint32_t REG_TILE_IDX_MAX = 0x1ffu;

/** @brief Maximum 2-bit face offset / increment (`0..3`). */
inline constexpr std::uint32_t FACE_IDX_MAX = 0x3u;

/** @brief Maximum 4-bit row offset / increment (`0..15`). */
inline constexpr std::uint32_t ROW_IDX_MAX = 0xfu;

/** @brief Maximum 6-bit 16-datum L1 row index for STRIDE (`0..63`). */
inline constexpr std::uint32_t STRIDE_L1_ROW_MAX = 0x3fu;

/** @brief Maximum 3-bit non-incrementing L1 tile offset for STRIDE (`0..7`). */
inline constexpr std::uint32_t STRIDE_L1_TILE_MAX = 0x7u;

/** @brief Maximum 2-bit Z-counter post-increment for UNPACR_TILIZE and PACR_UNTILIZE (`0..3`). */
inline constexpr std::uint32_t Z_INC_MAX = 0x3u;

/** @brief Maximum 18-bit L1 address (in 16-byte units) for RV_UNPACR / RV_PACR (`0..0x3ffff`). */
inline constexpr std::uint32_t RV_L1_ADDR_16B_MAX = (1u << 18u) - 1u;

/** @brief Maximum 18-bit L1 row offset (in 16-datum units) for RV_UNPACR tilize and RV_PACR untilize (`0..0x3ffff`). */
inline constexpr std::uint32_t RV_L1_ROW_OFFSET_MAX = (1u << 18u) - 1u;

/** @brief Maximum 10-bit register row address (in 16-datum rows) for RV_UNPACR / RV_PACR (`0..1023`). */
inline constexpr std::uint32_t RV_REG_ROW_MAX = 0x3ffu;

/** @brief Maximum 16-bit row stride (in 16-datum units) for RV_UNPACR tilize and RV_PACR untilize (`0..65535`). */
inline constexpr std::uint32_t RV_STRIDE_MAX = 0xffffu;

/** @brief Power-of-2 L1-side tile-offset step (3-bit: `src_tile_inc` on unpack, `dst_tile_inc` on pack FACE/ROW). */
enum class L1TileStep : std::uint32_t
{
    Step0  = 0u,
    Step1  = 1u,
    Step2  = 2u,
    Step4  = 3u,
    Step8  = 4u,
    Step16 = 5u,
    Step32 = 6u,
    Step64 = 7u,
};

/** @brief Power-of-2 register-side tile-offset step (2-bit: `dst_tile_inc` on unpack, `src_tile_inc` on pack FACE/ROW). */
enum class RegTileStep : std::uint32_t
{
    Step0 = 0u,
    Step1 = 1u,
    Step2 = 2u,
    Step4 = 3u,
};

/** @brief Power-of-2 L1 tile-index step for STRIDE in increment mode (`Step1` encodes `0b000`). */
enum class StrideTileStep : std::uint32_t
{
    Step1   = 0u,
    Step2   = 1u,
    Step4   = 2u,
    Step8   = 3u,
    Step16  = 4u,
    Step32  = 5u,
    Step64  = 6u,
    Step128 = 7u,
};

/** @brief Z-counter reset mask for UNPACR_TILIZE and PACR_UNTILIZE (`{DstZ, SrcZ}`). */
enum class ZCounterReset : std::uint32_t
{
    None = 0b00u,
    SrcZ = 0b01u,
    DstZ = 0b10u,
    Both = 0b11u,
};

namespace detail
{

constexpr bool is_valid(const L1TileStep step)
{
    return hal::to_underlying(step) <= hal::to_underlying(L1TileStep::Step64);
}

constexpr bool is_valid(const RegTileStep step)
{
    return hal::to_underlying(step) <= hal::to_underlying(RegTileStep::Step4);
}

constexpr bool is_valid(const StrideTileStep step)
{
    return hal::to_underlying(step) <= hal::to_underlying(StrideTileStep::Step128);
}

constexpr bool is_valid(const ZCounterReset reset)
{
    return hal::to_underlying(reset) <= hal::to_underlying(ZCounterReset::Both);
}

} // namespace detail

} // namespace hal::tdma
