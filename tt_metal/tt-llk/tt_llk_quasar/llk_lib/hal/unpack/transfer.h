// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../tdma/buffer_descriptor.h"
#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "../utils/validate.h"
#include "arg_fifo.h"
#include "ckernel_ops.h"
#include "ckernel_proj_params.h"
#include "tensix_types.h"
#include "types.h"

namespace hal::unpack
{

/** @brief Maximum 8-bit source tile index / increment for TILE / TILE_INC (`0..255`). */
inline constexpr std::uint32_t TILE_SRC_MAX = 0xffu;

/** @brief Maximum 9-bit destination tile index / increment for TILE / TILE_INC (`0..511`). */
inline constexpr std::uint32_t TILE_DST_MAX = 0x1ffu;

/** @brief Maximum 2-bit face index / increment (`0..3`). */
inline constexpr std::uint32_t FACE_IDX_MAX = 0x3u;

/** @brief Maximum 4-bit row index / increment (`0..15`). */
inline constexpr std::uint32_t ROW_IDX_MAX = 0xfu;

/** @brief Maximum 6-bit 16-datum L1 row index for STRIDE (`0..63`). */
inline constexpr std::uint32_t STRIDE_L1_ROW_MAX = 0x3fu;

/** @brief Maximum 3-bit row-mask register index for STRIDE (`0..7`, `UnpackStrideRowMask[0..7]`). */
inline constexpr std::uint32_t STRIDE_ROW_MASK_REG_MAX = 0x7u;

/** @brief Maximum 3-bit non-incrementing L1 tile offset for STRIDE (`0..7`). */
inline constexpr std::uint32_t STRIDE_L1_TILE_MAX = 0x7u;

/** @brief Maximum 4-bit destination row/Y counter increment for STRIDE (`0` resets counter; `1..15` increments). */
inline constexpr std::uint32_t STRIDE_DST_ROW_INC_MAX = 0xfu;

/** @brief Maximum 2-bit Z-counter increment for UNPACR_TILIZE (`0..3`). */
inline constexpr std::uint32_t TILIZE_Z_INC_MAX = 0x3u;

/** @brief Maximum 5-bit source tile offset / increment for UNPACR_TILE_MISC (`0..31`). */
inline constexpr std::uint32_t MISC_SRC_TILE_MAX = 0x1fu;

/** @brief Maximum 2-bit destination tile offset / increment for UNPACR_TILE_MISC (`0..3`). */
inline constexpr std::uint32_t MISC_DST_TILE_MAX = 0x3u;

/** @brief Maximum 18-bit L1 address (16-byte units) or tilize row offset (16-datum units) for RV_UNPACR (`0..0x3ffff`). */
inline constexpr std::uint32_t RV_L1_ADDR_16B_MAX = (1u << 18u) - 1u;

/** @brief Maximum 10-bit destination row address (in 16-datum rows) for RV_UNPACR (`0..1023`). */
inline constexpr std::uint32_t RV_DST_ROW_MAX = 0x3ffu;

/** @brief Maximum 16-bit tilize stride for RV_UNPACR (`0..65535`). */
inline constexpr std::uint32_t RV_TILIZE_STRIDE_MAX = 0xffffu;

/** @brief Tile offsets (non-incrementing mode) or post-increments (increment mode) for `tile` / `tile_inc` and `SrcBMetadata`. */
struct Tile
{
    std::uint32_t src_tile = 0u; ///< Source L1 tile offset / post-increment (`0..255`; `0..31` on @ref SrcBMetadata).
    std::uint32_t dst_tile = 0u; ///< Destination register tile offset / post-increment (`0..511`; `0..3` on @ref SrcBMetadata).
};

/** @brief Face offsets / post-increments and power-of-2 tile-offset steps for `face` / `face_inc`. */
struct Face
{
    std::uint32_t src_face   = 0u;                 ///< Source face offset / post-increment (`0..3`).
    std::uint32_t dst_face   = 0u;                 ///< Destination face offset / post-increment (`0..3`).
    SrcTileStep src_tile_inc = SrcTileStep::Step0; ///< Post-transfer source tile-offset step (`{0, 1, 2, 4, 8, 16, 32, 64}`).
    DstTileStep dst_tile_inc = DstTileStep::Step0; ///< Post-transfer destination tile-offset step (`{0, 1, 2, 4}`).
};

/** @brief Row and face offsets / post-increments and power-of-2 tile-offset steps for `row` / `row_inc`. */
struct Row
{
    std::uint32_t src_row    = 0u;                 ///< Source row offset / post-increment (`0..15`).
    std::uint32_t dst_row    = 0u;                 ///< Destination row offset / post-increment (`0..15`).
    std::uint32_t src_face   = 0u;                 ///< Source face offset / post-increment (`0..3`).
    std::uint32_t dst_face   = 0u;                 ///< Destination face offset / post-increment (`0..3`).
    SrcTileStep src_tile_inc = SrcTileStep::Step0; ///< Post-transfer source tile-offset step (`{0, 1, 2, 4, 8, 16, 32, 64}`).
    DstTileStep dst_tile_inc = DstTileStep::Step0; ///< Post-transfer destination tile-offset step (`{0, 1, 2, 4}`).
};

/**
 * @brief Runtime arguments for non-incrementing-tile `stride` (`Tile_Idx_Inc = 0`).
 *
 * @note `dst_row_inc == 0` resets the destination row (Y) counter to 0; values `1..15` increment it.
 */
struct Stride
{
    std::uint32_t l1_row      = 0u; ///< Starting 16-datum row index within the L1 tile (`0..63`).
    std::uint32_t l1_tile     = 0u; ///< Non-incrementing L1 tile offset added onto the source tile counter (`0..7`).
    std::uint32_t dst_row_inc = 0u; ///< Destination row/Y counter update (`0` = reset to 0, `1..15` = increment).
};

/**
 * @brief Runtime arguments for incrementing-tile `stride_inc` (`Tile_Idx_Inc = 1`).
 *
 * @note `l1_tile_inc` uses power-of-2 encoding where `Step1` (`0b000`) advances by 1 (not 0).
 * @note `dst_row_inc == 0` resets the destination row (Y) counter to 0; values `1..15` increment it.
 */
struct StrideInc
{
    std::uint32_t l1_row       = 0u;                    ///< Starting 16-datum row index within the L1 tile (`0..63`).
    StrideTileStep l1_tile_inc = StrideTileStep::Step1; ///< Post-transfer L1 tile-index increment (`{1, 2, 4, 8, 16, 32, 64, 128}`).
    std::uint32_t dst_row_inc  = 0u;                    ///< Destination row/Y counter update (`0` = reset to 0, `1..15` = increment).
};

/** @brief Tile and source face/row selection for `row_broadcast` / `row_broadcast_inc` (`UNPACR_TILE_MISC`). */
struct RowBroadcast
{
    std::uint32_t src_tile = 0u; ///< Source L1 tile index / increment (`0..31`, 5-bit field).
    std::uint32_t dst_tile = 0u; ///< Destination tile index / increment (`0..3`).
    std::uint32_t src_face = 0u; ///< Source face containing the broadcast row (`0..3`).
    std::uint32_t src_row  = 0u; ///< Source row within @ref src_face (`0..15`).
};

/**
 * @brief Descriptor for a whole-tile `RV_UNPACR` transfer (`rv_unpack` / `rv_unpack_inc`).
 *
 * Supplies L1 address, formats, tile geometry, and counter increments directly from live RISC-V
 * registers without reprogramming a buffer descriptor entry:
 * - `rv_unpack<DV>(RvTile)` (`inc_mode = 0`): @ref l1_addr_16b is the direct L1 tile address and
 *   @ref dst_row is the explicit destination start row.
 * - `rv_unpack_inc<DV>(RvTile)` (`inc_mode = 1`): @ref l1_addr_16b is the L1 buffer base address
 *   indexed by the engine's TDMA counters (leave @ref dst_row as 0).
 *
 * @note `RV_UNPACR` cannot be recorded in `REPLAY` or `MOP` buffers.
 */
struct RvTile
{
    std::uint32_t l1_addr_16b =
        0u; ///< Direct L1 tile address (`rv_unpack`) or buffer base (`rv_unpack_inc`) in 16-byte units (`<= RV_L1_ADDR_16B_MAX`, within Quasar L1).
    std::uint32_t dst_row         = 0u;                             ///< Destination start row in 16-datum units (`0..1023`; must be 0 for `rv_unpack_inc`).
    DataFormat src_format         = DataFormat::Float16_b;          ///< Hardware-legal Quasar L1 source format.
    DataFormat dst_format         = DataFormat::Float16_b;          ///< Hardware-legal Quasar unpacker output format (route- and pair-validated).
    hal::tdma::TileSize tile_size = hal::tdma::TileSize::Tile32x32; ///< Hardware-legal `{X, Y, Z}` tile dimensions.
    bool inc_src                  = false;                          ///< Post-increment the source tile counter by 1.
    bool inc_dst                  = false;                          ///< Post-increment the destination tile counter by 1.
};

/**
 * @brief Descriptor for a tilize `RV_UNPACR` transfer (`rv_tilize` / `rv_tilize_inc`, always `TileSize::Tile32x32`).
 *
 * Supplies L1 buffer base, a 16-datum row offset from base, formats, a 16-bit tilize stride, and
 * counter increments directly from live RISC-V registers (`SrcA`, `SrcB`, and `Dest` only):
 * - `rv_tilize<DV>(RvTilize)` (`inc_mode = 0`): writes to explicit @ref dst_row.
 * - `rv_tilize_inc<DV>(RvTilize)` (`inc_mode = 1`): uses the TDMA destination counter (leave @ref dst_row as 0).
 *
 * @note Both @ref l1_row_offset and @ref tilize_stride are measured in 16-datum row units
 *       (16, 32, or 64 bytes per unit depending on @ref src_format), not 16-byte L1 lines.
 * @note `RV_UNPACR` cannot be recorded in `REPLAY` or `MOP` buffers.
 */
struct RvTilize
{
    std::uint32_t l1_base_addr_16b = 0u;                    ///< L1 buffer base address in 16-byte units (`<= RV_L1_ADDR_16B_MAX`).
    std::uint32_t l1_row_offset    = 0u;                    ///< Starting L1 row offset from base in 16-datum units (`<= RV_L1_ADDR_16B_MAX`).
    std::uint32_t dst_row          = 0u;                    ///< Destination start row in 16-datum units (`0..1023`; must be 0 for `rv_tilize_inc`).
    DataFormat src_format          = DataFormat::Float16_b; ///< Hardware-legal Quasar L1 source format.
    DataFormat dst_format          = DataFormat::Float16_b; ///< Hardware-legal Quasar unpacker output format (route- and pair-validated).
    std::uint32_t tilize_stride    = 0u;                    ///< 16-bit tilize row stride in 16-datum units (`0..65535`).
    bool inc_src                   = false;                 ///< Post-increment the source tile counter by 1.
    bool inc_dst                   = false;                 ///< Post-increment the destination tile counter by 1.
};

namespace detail
{

inline constexpr std::uint32_t MISC_TYPE_METADATA   = 0u;
inline constexpr std::uint32_t MISC_TYPE_BCAST_BASE = 3u; // 3 = SrcA, 4 = SrcB, 5 = SrcS, 6 = Dest.

inline constexpr __attribute__((always_inline)) void validate_bd(const hal::tdma::BufferDescriptorId bd)
{
    hal::detail::require(hal::tdma::detail::is_valid(bd), "BufferDescriptorId must be in [D0, D31]");
}

template <Destination Route, std::uint32_t Op0, std::uint32_t Op1, std::uint32_t Op2, std::uint32_t OpDest>
constexpr std::uint32_t route_opcode_delta()
{
    if constexpr (Route == Destination::SrcA)
    {
        return 0u;
    }
    else if constexpr (Route == Destination::SrcB)
    {
        return (Op1 & 0xff000000u) - (Op0 & 0xff000000u);
    }
    else if constexpr (Route == Destination::SrcS)
    {
        return (Op2 & 0xff000000u) - (Op0 & 0xff000000u);
    }
    else
    {
        return (OpDest & 0xff000000u) - (Op0 & 0xff000000u);
    }
}

template <Destination Route, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_tile(const hal::tdma::BufferDescriptorId bd, const Tile params)
{
    static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
    validate_bd(bd);
    hal::detail::require(params.src_tile <= TILE_SRC_MAX, "UNPACR TILE src_tile must fit in 8 bits (<= 255)");
    hal::detail::require(params.dst_tile <= TILE_DST_MAX, "UNPACR TILE dst_tile must fit in 9 bits (<= 511)");

    const std::uint32_t bd_bits     = hal::to_underlying(bd);
    constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

    if constexpr (Increment)
    {
        constexpr std::uint32_t delta = route_opcode_delta<
            Route,
            TT_OP_UNPACR0_TILE_INC(0u, 0u, 0u, 0u),
            TT_OP_UNPACR1_TILE_INC(0u, 0u, 0u, 0u),
            TT_OP_UNPACR2_TILE_INC(0u, 0u, 0u, 0u),
            TT_OP_UNPACR_DEST_TILE_INC(0u, 0u, 0u, 0u)>();
        return hal::detail::make_operation(delta + TT_OP_UNPACR0_TILE_INC(params.dst_tile, params.src_tile, bd_bits, dv_bits));
    }
    else
    {
        constexpr std::uint32_t delta = route_opcode_delta<
            Route,
            TT_OP_UNPACR0_TILE(0u, 0u, 0u, 0u),
            TT_OP_UNPACR1_TILE(0u, 0u, 0u, 0u),
            TT_OP_UNPACR2_TILE(0u, 0u, 0u, 0u),
            TT_OP_UNPACR_DEST_TILE(0u, 0u, 0u, 0u)>();
        return hal::detail::make_operation(delta + TT_OP_UNPACR0_TILE(params.dst_tile, params.src_tile, bd_bits, dv_bits));
    }
}

template <Destination Route, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_face(const hal::tdma::BufferDescriptorId bd, const Face params)
{
    static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
    validate_bd(bd);
    hal::detail::require(params.src_face <= FACE_IDX_MAX, "UNPACR FACE src_face must be in [0, 3]");
    hal::detail::require(params.dst_face <= FACE_IDX_MAX, "UNPACR FACE dst_face must be in [0, 3]");
    hal::detail::require(is_valid(params.src_tile_inc), "UNPACR FACE src_tile_inc must be a valid SrcTileStep");
    hal::detail::require(is_valid(params.dst_tile_inc), "UNPACR FACE dst_tile_inc must be a valid DstTileStep");

    const std::uint32_t bd_bits     = hal::to_underlying(bd);
    const std::uint32_t src_step    = hal::to_underlying(params.src_tile_inc);
    const std::uint32_t dst_step    = hal::to_underlying(params.dst_tile_inc);
    constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

    if constexpr (Increment)
    {
        constexpr std::uint32_t delta = route_opcode_delta<
            Route,
            TT_OP_UNPACR0_FACE_INC(0u, 0u, 0u, 0u, 0u, 0u),
            TT_OP_UNPACR1_FACE_INC(0u, 0u, 0u, 0u, 0u, 0u),
            TT_OP_UNPACR2_FACE_INC(0u, 0u, 0u, 0u, 0u, 0u),
            TT_OP_UNPACR_DEST_FACE_INC(0u, 0u, 0u, 0u, 0u, 0u)>();
        return hal::detail::make_operation(delta + TT_OP_UNPACR0_FACE_INC(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
    }
    else
    {
        constexpr std::uint32_t delta = route_opcode_delta<
            Route,
            TT_OP_UNPACR0_FACE(0u, 0u, 0u, 0u, 0u, 0u),
            TT_OP_UNPACR1_FACE(0u, 0u, 0u, 0u, 0u, 0u),
            TT_OP_UNPACR2_FACE(0u, 0u, 0u, 0u, 0u, 0u),
            TT_OP_UNPACR_DEST_FACE(0u, 0u, 0u, 0u, 0u, 0u)>();
        return hal::detail::make_operation(delta + TT_OP_UNPACR0_FACE(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
    }
}

template <Destination Route, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_row(const hal::tdma::BufferDescriptorId bd, const Row params)
{
    static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
    validate_bd(bd);
    hal::detail::require(params.src_row <= ROW_IDX_MAX, "UNPACR ROW src_row must be in [0, 15]");
    hal::detail::require(params.dst_row <= ROW_IDX_MAX, "UNPACR ROW dst_row must be in [0, 15]");
    hal::detail::require(params.src_face <= FACE_IDX_MAX, "UNPACR ROW src_face must be in [0, 3]");
    hal::detail::require(params.dst_face <= FACE_IDX_MAX, "UNPACR ROW dst_face must be in [0, 3]");
    hal::detail::require(is_valid(params.src_tile_inc), "UNPACR ROW src_tile_inc must be a valid SrcTileStep");
    hal::detail::require(is_valid(params.dst_tile_inc), "UNPACR ROW dst_tile_inc must be a valid DstTileStep");

    const std::uint32_t bd_bits     = hal::to_underlying(bd);
    const std::uint32_t src_step    = hal::to_underlying(params.src_tile_inc);
    const std::uint32_t dst_step    = hal::to_underlying(params.dst_tile_inc);
    constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

    if constexpr (Increment)
    {
        constexpr std::uint32_t delta = route_opcode_delta<
            Route,
            TT_OP_UNPACR0_ROW_INC(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u),
            TT_OP_UNPACR1_ROW_INC(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u),
            TT_OP_UNPACR2_ROW_INC(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u),
            TT_OP_UNPACR_DEST_ROW_INC(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u)>();
        return hal::detail::make_operation(
            delta + TT_OP_UNPACR0_ROW_INC(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
    }
    else
    {
        constexpr std::uint32_t delta = route_opcode_delta<
            Route,
            TT_OP_UNPACR0_ROW(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u),
            TT_OP_UNPACR1_ROW(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u),
            TT_OP_UNPACR2_ROW(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u),
            TT_OP_UNPACR_DEST_ROW(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u)>();
        return hal::detail::make_operation(
            delta + TT_OP_UNPACR0_ROW(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
    }
}

template <Destination Route, DataValid DV, std::uint32_t RowMaskReg, std::uint32_t TileIdxInc>
inline constexpr __attribute__((always_inline)) hal::Operation encode_stride_raw(
    const hal::tdma::BufferDescriptorId bd, const std::uint32_t l1_row, const std::uint32_t l1_tile_field, const std::uint32_t dst_row_inc)
{
    static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
    static_assert(RowMaskReg <= STRIDE_ROW_MASK_REG_MAX, "UNPACR STRIDE RowMaskReg must be in [0, 7]");
    validate_bd(bd);
    hal::detail::require(l1_row <= STRIDE_L1_ROW_MAX, "UNPACR STRIDE l1_row must be in [0, 63]");
    hal::detail::require(dst_row_inc <= STRIDE_DST_ROW_INC_MAX, "UNPACR STRIDE dst_row_inc must be in [0, 15]");

    constexpr std::uint32_t delta = route_opcode_delta<
        Route,
        TT_OP_UNPACR0_STRIDE(0u, 0u, 0u, 0u, 0u, 0u, 0u),
        TT_OP_UNPACR1_STRIDE(0u, 0u, 0u, 0u, 0u, 0u, 0u),
        TT_OP_UNPACR2_STRIDE(0u, 0u, 0u, 0u, 0u, 0u, 0u),
        TT_OP_UNPACR_DEST_STRIDE(0u, 0u, 0u, 0u, 0u, 0u, 0u)>();
    return hal::detail::make_operation(
        delta + TT_OP_UNPACR0_STRIDE(dst_row_inc, l1_tile_field, TileIdxInc, RowMaskReg, l1_row, hal::to_underlying(bd), hal::to_underlying(DV)));
}

template <DataValid DV, std::uint32_t UnpackType, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_tile_misc(
    const hal::tdma::BufferDescriptorId bd, const std::uint32_t src_tile, const std::uint32_t dst_tile, const std::uint32_t row_bcast_idx)
{
    static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
    validate_bd(bd);
    hal::detail::require(src_tile <= MISC_SRC_TILE_MAX, "UNPACR_TILE_MISC src_tile must fit in 5 bits (<= 31)");
    hal::detail::require(dst_tile <= MISC_DST_TILE_MAX, "UNPACR_TILE_MISC dst_tile must fit in 2 bits (<= 3)");

    return hal::detail::make_operation(
        TT_OP_UNPACR_TILE_MISC(UnpackType, row_bcast_idx, Increment ? 1u : 0u, dst_tile, src_tile, hal::to_underlying(bd), hal::to_underlying(DV)));
}

template <Destination Route, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_row_broadcast(const hal::tdma::BufferDescriptorId bd, const RowBroadcast params)
{
    hal::detail::require(params.src_face <= FACE_IDX_MAX, "UNPACR_TILE_MISC src_face must be in [0, 3]");
    hal::detail::require(params.src_row <= ROW_IDX_MAX, "UNPACR_TILE_MISC src_row must be in [0, 15]");

    constexpr std::uint32_t unpack_type = MISC_TYPE_BCAST_BASE + hal::to_underlying(Route);
    const std::uint32_t row_bcast_idx   = (params.src_row << 2u) | params.src_face;
    return encode_tile_misc<DV, unpack_type, Increment>(bd, params.src_tile, params.dst_tile, row_bcast_idx);
}

template <DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_metadata(const hal::tdma::BufferDescriptorId bd, const Tile params)
{
    return encode_tile_misc<DV, MISC_TYPE_METADATA, Increment>(bd, params.src_tile, params.dst_tile, 0u /*Row_Bcast_Row_Idx*/);
}

struct RvWords
{
    std::uint32_t word0 = 0u; ///< `[28:11]` l1_tile_addr_16b, `[10:1]` dst_row, `[0]` dvalid.
    std::uint32_t word1 = 0u; ///< `[31:16]` tilize_stride, `[15:8]` dst_format, `[7:0]` src_format.
    std::uint32_t word2 = 0u; ///< `[26]` inc_src, `[25]` inc_dst, `[24]` inc_mode, `[23]` tilize, `[22:20]` tile_size, `[19:2]` l1_base_addr_16b, `[1:0]` dest.
};

inline constexpr std::uint32_t RV_L1_BASE_ADDR_MAX = RV_L1_ADDR_16B_MAX < hal::tdma::L1_ADDR_16B_MAX ? RV_L1_ADDR_16B_MAX : hal::tdma::L1_ADDR_16B_MAX;

constexpr std::uint32_t format_bit(const DataFormat format)
{
    const std::uint32_t raw = hal::to_underlying(format);
    return raw < 32u ? (1u << raw) : 0u;
}

/** @brief Return whether `(src, dst)` is a hardware-legal Quasar unpacker gasket format conversion for @p route. */
constexpr bool is_valid_unpack_conversion(const Destination route, const DataFormat src, const DataFormat dst)
{
    const std::uint32_t src_bit = format_bit(src);
    const std::uint32_t dst_bit = format_bit(dst);
    if (src_bit == 0u || dst_bit == 0u)
    {
        return false;
    }

    const bool dest_or_srcs           = (route == Destination::Dest || route == Destination::SrcS);
    constexpr std::uint32_t fp16_pair = (1u << hal::to_underlying(DataFormat::Float16)) | (1u << hal::to_underlying(DataFormat::Float16_b));
    constexpr std::uint32_t tf32_bit  = 1u << hal::to_underlying(DataFormat::Tf32);
    constexpr std::uint32_t fp32_bit  = 1u << hal::to_underlying(DataFormat::Float32);
    constexpr std::uint32_t int32_bit = 1u << hal::to_underlying(DataFormat::Int32);
    constexpr std::uint32_t int16_bit = 1u << hal::to_underlying(DataFormat::Int16);
    constexpr std::uint32_t int8_bit  = 1u << hal::to_underlying(DataFormat::Int8);
    constexpr std::uint32_t uint8_bit = 1u << hal::to_underlying(DataFormat::UInt8);
    constexpr std::uint32_t mxfp4_2x_bits =
        (MATH_ROWS == 8) ? ((1u << hal::to_underlying(DataFormat::MxFp4_2x_A)) | (1u << hal::to_underlying(DataFormat::MxFp4_2x_B))) : 0u;
    constexpr std::uint32_t int8_2x_bit  = (MATH_ROWS == 4) ? (1u << hal::to_underlying(DataFormat::Int8_2x)) : 0u;
    constexpr std::uint32_t uint8_2x_bit = (MATH_ROWS == 4) ? (1u << hal::to_underlying(DataFormat::UInt8_2x)) : 0u;

    constexpr std::uint32_t fp_low_src_mask =
        (1u << hal::to_underlying(DataFormat::Float16)) | (1u << hal::to_underlying(DataFormat::Float16_b)) | (1u << hal::to_underlying(DataFormat::Fp8R)) |
        (1u << hal::to_underlying(DataFormat::Fp8P)) | (1u << hal::to_underlying(DataFormat::MxFp8R)) | (1u << hal::to_underlying(DataFormat::MxFp8P)) |
        (1u << hal::to_underlying(DataFormat::MxFp6R)) | (1u << hal::to_underlying(DataFormat::MxFp6P)) | (1u << hal::to_underlying(DataFormat::MxInt8)) |
        (1u << hal::to_underlying(DataFormat::MxInt4)) | (1u << hal::to_underlying(DataFormat::MxInt2));

    std::uint32_t allowed = 0u;
    if (src == DataFormat::Float32)
    {
        allowed = fp16_pair | tf32_bit | (dest_or_srcs ? fp32_bit : 0u);
    }
    else if (src == DataFormat::Tf32)
    {
        allowed = fp16_pair | tf32_bit;
    }
    else if ((src_bit & fp_low_src_mask) != 0u)
    {
        allowed = fp16_pair | (dest_or_srcs ? 0u : tf32_bit);
    }
    else if (src == DataFormat::MxFp4)
    {
        allowed = fp16_pair | (dest_or_srcs ? 0u : (tf32_bit | mxfp4_2x_bits));
    }
    else if (src == DataFormat::Int32)
    {
        allowed = dest_or_srcs ? int32_bit : 0u;
    }
    else if (src == DataFormat::Int16)
    {
        allowed = int16_bit;
    }
    else if (src == DataFormat::Int8 || src == DataFormat::Int4)
    {
        allowed = int8_bit | (dest_or_srcs ? 0u : int8_2x_bit);
    }
    else if (src == DataFormat::UInt8)
    {
        allowed = uint8_bit | (dest_or_srcs ? 0u : uint8_2x_bit);
    }
    else if (src == DataFormat::UInt4)
    {
        allowed = int8_bit | uint8_bit | (dest_or_srcs ? 0u : (int8_2x_bit | uint8_2x_bit));
    }
    return (dst_bit & allowed) != 0u;
}

template <Destination Route, DataValid DV, bool Tilize>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_common(
    const std::uint32_t l1_base_addr_16b,
    const std::uint32_t l1_tile_addr_16b,
    const std::uint32_t dst_row,
    const DataFormat src_format,
    const DataFormat dst_format,
    const hal::tdma::TileSize tile_size,
    const std::uint32_t tilize_stride,
    const bool inc_mode,
    const bool inc_src,
    const bool inc_dst)
{
    static_assert(is_valid(Route), "RV_UNPACR Destination must be SrcA, SrcB, SrcS, or Dest");
    static_assert(is_valid(DV), "RV_UNPACR DataValid must be Keep or Set");
    static_assert(!Tilize || Route != Destination::SrcS, "RV_UNPACR tilize does not support Destination::SrcS");
    hal::detail::require(dst_row <= RV_DST_ROW_MAX, "RV_UNPACR dst_row must fit in 10 bits (<= 1023)");
    hal::detail::require(!inc_mode || dst_row == 0u, "RV_UNPACR dst_row must be 0 when inc_mode is true");
    constexpr std::uint32_t l1_tile_limit = Tilize ? RV_L1_ADDR_16B_MAX : RV_L1_BASE_ADDR_MAX;
    hal::detail::require(l1_tile_addr_16b <= l1_tile_limit, "RV_UNPACR l1_tile_addr / l1_row_offset exceeds 18-bit hardware limit");
    hal::detail::require(l1_base_addr_16b <= RV_L1_BASE_ADDR_MAX, "RV_UNPACR l1_base_addr_16b must fit in 18 bits and lie within Quasar L1");
    hal::detail::require(
        is_valid_unpack_conversion(Route, src_format, dst_format),
        "RV_UNPACR (src_format, dst_format) pair is not a legal Quasar unpacker conversion for this route");
    hal::detail::require(hal::tdma::detail::is_valid_tile_size(tile_size), "RV_UNPACR tile_size must be a valid hal::tdma::TileSize");
    hal::detail::require(
        hal::tdma::detail::is_valid_format_for_tile_size(src_format, tile_size) && (tile_size != hal::tdma::TileSize::Face1x16 || !is_2x_format(dst_format)),
        "RV_UNPACR MX and 2x formats cannot use TileSize::Face1x16");
    hal::detail::require(tilize_stride <= RV_TILIZE_STRIDE_MAX, "RV_UNPACR tilize_stride must fit in 16 bits (<= 65535)");

    const std::uint32_t word0 = (l1_tile_addr_16b << 11u) | (dst_row << 1u) | hal::to_underlying(DV);
    const std::uint32_t word1 = (tilize_stride << 16u) | (static_cast<std::uint32_t>(hal::to_underlying(dst_format)) << 8u) |
                                static_cast<std::uint32_t>(hal::to_underlying(src_format));
    const std::uint32_t word2 = (static_cast<std::uint32_t>(inc_src) << 26u) | (static_cast<std::uint32_t>(inc_dst) << 25u) |
                                (static_cast<std::uint32_t>(inc_mode) << 24u) | (static_cast<std::uint32_t>(Tilize) << 23u) |
                                (static_cast<std::uint32_t>(hal::to_underlying(tile_size)) << 20u) | (l1_base_addr_16b << 2u) | hal::to_underlying(Route);
    return {word0, word1, word2};
}

template <Destination Route, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_tile(const RvTile transfer)
{
    return encode_rv_common<Route, DV, false>(
        Increment ? transfer.l1_addr_16b : 0u,
        Increment ? 0u : transfer.l1_addr_16b,
        transfer.dst_row,
        transfer.src_format,
        transfer.dst_format,
        transfer.tile_size,
        0u /*tilize_stride*/,
        Increment,
        transfer.inc_src,
        transfer.inc_dst);
}

template <Destination Route, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_tilize(const RvTilize transfer)
{
    return encode_rv_common<Route, DV, true>(
        transfer.l1_base_addr_16b,
        transfer.l1_row_offset,
        transfer.dst_row,
        transfer.src_format,
        transfer.dst_format,
        hal::tdma::TileSize::Tile32x32,
        transfer.tilize_stride,
        Increment,
        transfer.inc_src,
        transfer.inc_dst);
}

} // namespace detail

/**
 * @brief Zero-size handle for one Quasar L1-to-register unpack route (`SrcA`, `SrcB`, `SrcS`, or `Dest`).
 *
 * Exposes `.operation()` for `constexpr` `hal::Operation` encoding (MOP templates and replay buffers),
 * direct issue methods, `.engine()` and `.arg_fifo()` projecting down to the physical unpacker engine,
 * and `RV_UNPACR` live-register unpack via @ref rv_unpack, @ref rv_unpack_inc, @ref rv_tilize, and @ref rv_tilize_inc.
 *
 * @tparam Route: Target register route (@ref Destination::SrcA, SrcB, SrcS, or Dest).
 *
 * @note Addressing convention: non-`_inc` ops (`tile`, `face`, `row`, `stride`, `row_broadcast`)
 *       add their operand as a non-persistent offset onto the engine's current TDMA counter without
 *       modifying that counter (and consume `ArgFifo` when enabled). `*_inc` ops address at the
 *       current TDMA counter and apply their operand as a post-increment afterward (`0` holds the
 *       counter in place, except `stride_inc` whose minimum `StrideTileStep` is `Step1`).
 * @note Output data formats, transpose, `WrapTileDim`, `Unpacker2` auto-loop, stride row masks /
 *       offsets / fill value, and `EnableArgFifo` / `ArgFifoMode` live in `hal::cfg::Unpacker0..2`
 *       so callers can coalesce sibling fields in the same 32-bit CFG word.
 * @note `Destination::Dest` shares @ref Engine::Unpacker0 (and its TDMA counters and argument FIFO)
 *       with @ref Destination::SrcA; pass `Destination::Dest` or `Dest.engine()` to `hal::tdma::counters`
 *       so counter updates route to `Unpacker0` (selector 0), never `Packer0` (selector 3).
 * @note Partial-column `UNPACR_DEST_STRIDE` writes to a `ZEROACC` zero-flagged Dest row produce
 *       undefined behavior, and any `UNPACR_DEST_*` write issued concurrently with `ZEROACC` drops
 *       the regular zero-flag clear (even on disjoint rows); drain `hal::tensix_registers::Dest`
 *       clears before unpacking to Dest.
 * @note `UNPACR_TILE_MISC` set-stride modes (SrcA/SrcB strided register writes) are intentionally
 *       omitted because strided Src register state can scatter subsequent Dest-to-Src register moves;
 *       plain `stride` / `stride_inc` (strided L1 reads) remain supported.
 */
template <Destination Route>
class DestinationHandle
{
    static_assert(detail::is_valid(Route), "Unpack Destination must be SrcA, SrcB, SrcS, or Dest");

public:
    /** @brief Return the @ref Destination route represented by this handle. */
    static constexpr Destination destination()
    {
        return Route;
    }

    /** @brief Return the physical @ref Engine executing this route (`Dest` maps to `Unpacker0`). */
    static constexpr Engine engine()
    {
        return engine_of(Route);
    }

    /** @brief Return the TRISC MMIO @ref ArgFifo handle for this route's physical engine. */
    static constexpr ArgFifo<engine()> arg_fifo()
    {
        return {};
    }

    /** @brief Encode unpack instructions for @p Route without issuing them (for MOP or replay use). */
    class Operations
    {
    public:
        /** @brief Encode an non-incrementing tile transfer (`UNPACR{0,1,2,_DEST}_TILE`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation tile(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
        {
            return detail::encode_tile<Route, DV, false>(bd, params);
        }

        /** @brief Encode an incrementing-index tile transfer (`UNPACR{0,1,2,_DEST}_TILE_INC`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation tile_inc(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
        {
            return detail::encode_tile<Route, DV, true>(bd, params);
        }

        /** @brief Encode an non-incrementing face transfer (`UNPACR{0,1,2,_DEST}_FACE`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation face(const hal::tdma::BufferDescriptorId bd, const Face params = {}) const
        {
            return detail::encode_face<Route, DV, false>(bd, params);
        }

        /** @brief Encode an incrementing-index face transfer (`UNPACR{0,1,2,_DEST}_FACE_INC`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation face_inc(const hal::tdma::BufferDescriptorId bd, const Face params = {}) const
        {
            return detail::encode_face<Route, DV, true>(bd, params);
        }

        /** @brief Encode an non-incrementing 16-datum row transfer (`UNPACR{0,1,2,_DEST}_ROW`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation row(const hal::tdma::BufferDescriptorId bd, const Row params = {}) const
        {
            return detail::encode_row<Route, DV, false>(bd, params);
        }

        /** @brief Encode an incrementing-index 16-datum row transfer (`UNPACR{0,1,2,_DEST}_ROW_INC`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation row_inc(const hal::tdma::BufferDescriptorId bd, const Row params = {}) const
        {
            return detail::encode_row<Route, DV, true>(bd, params);
        }

        /**
         * @brief Encode an non-incrementing-tile strided transfer (`UNPACR{0,1,2,_DEST}_STRIDE`, `Tile_Idx_Inc = 0`).
         *
         * @tparam DV: Whether to set data-valid on completion.
         * @tparam RowMaskReg: Index into `THCON_UNPACKER*_REG1.UnpackStrideRowMask` (`0..7`).
         * @note `STRIDE` disables face/row (Y/Z) counter wraparound; tile counters still wrap at `WrapTileDim` when non-zero.
         */
        template <DataValid DV, std::uint32_t RowMaskReg = 0u>
        constexpr __attribute__((always_inline)) hal::Operation stride(const hal::tdma::BufferDescriptorId bd, const Stride params = {}) const
        {
            hal::detail::require(params.l1_tile <= STRIDE_L1_TILE_MAX, "UNPACR STRIDE l1_tile must be in [0, 7]");
            return detail::encode_stride_raw<Route, DV, RowMaskReg, 0u>(bd, params.l1_row, params.l1_tile, params.dst_row_inc);
        }

        /**
         * @brief Encode an incrementing-tile strided transfer (`UNPACR{0,1,2,_DEST}_STRIDE`, `Tile_Idx_Inc = 1`).
         *
         * @tparam DV: Whether to set data-valid on completion.
         * @tparam RowMaskReg: Index into `THCON_UNPACKER*_REG1.UnpackStrideRowMask` (`0..7`).
         * @note `STRIDE` disables face/row (Y/Z) counter wraparound; tile counters still wrap at `WrapTileDim` when non-zero.
         */
        template <DataValid DV, std::uint32_t RowMaskReg = 0u>
        constexpr __attribute__((always_inline)) hal::Operation stride_inc(const hal::tdma::BufferDescriptorId bd, const StrideInc params = {}) const
        {
            hal::detail::require(detail::is_valid(params.l1_tile_inc), "UNPACR STRIDE l1_tile_inc must be a valid StrideTileStep");
            return detail::encode_stride_raw<Route, DV, RowMaskReg, 1u>(bd, params.l1_row, hal::to_underlying(params.l1_tile_inc), params.dst_row_inc);
        }

        /**
         * @brief Encode a multi-cycle hardware tilize transfer (`UNPACR_TILIZE`).
         *
         * Available on `SrcA`, `SrcB`, and `Dest` only (`SrcS` is reserved on Quasar hardware).
         *
         * @tparam DV: Whether to set data-valid on completion.
         * @tparam Reset: Z-counter reset mask applied after the transfer.
         * @tparam SrcZInc: Source Z-counter post-increment (`0..3`).
         * @tparam DstZInc: Destination Z-counter post-increment (`0..3`).
         * @note Requires @p bd to be configured with `hal::tdma::TileSize::Tile32x32`; disables face/row (Y/Z) counter wraparound.
         */
        template <DataValid DV, TilizeReset Reset = TilizeReset::None, std::uint32_t SrcZInc = 0u, std::uint32_t DstZInc = 0u>
        constexpr __attribute__((always_inline)) hal::Operation tilize(const hal::tdma::BufferDescriptorId bd) const
        {
            static_assert(Route != Destination::SrcS, "UNPACR_TILIZE does not support Destination::SrcS");
            static_assert(detail::is_valid(DV), "UNPACR_TILIZE DataValid must be Keep or Set");
            static_assert(detail::is_valid(Reset), "UNPACR_TILIZE TilizeReset must be None, SrcZ, DstZ, or Both");
            static_assert(SrcZInc <= TILIZE_Z_INC_MAX, "UNPACR_TILIZE SrcZInc must be in [0, 3]");
            static_assert(DstZInc <= TILIZE_Z_INC_MAX, "UNPACR_TILIZE DstZInc must be in [0, 3]");
            detail::validate_bd(bd);

            return hal::detail::make_operation(TT_OP_UNPACR_TILIZE(
                0u /*Reserved*/, hal::to_underlying(Reset), DstZInc, SrcZInc, hal::to_underlying(Route), hal::to_underlying(bd), hal::to_underlying(DV)));
        }

        /** @brief Encode an non-incrementing row broadcast (`UNPACR_TILE_MISC`, modes 3..6). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation row_broadcast(const hal::tdma::BufferDescriptorId bd, const RowBroadcast params = {}) const
        {
            return detail::encode_row_broadcast<Route, DV, false>(bd, params);
        }

        /** @brief Encode an incrementing-index row broadcast (`UNPACR_TILE_MISC`, modes 3..6). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation row_broadcast_inc(const hal::tdma::BufferDescriptorId bd, const RowBroadcast params = {}) const
        {
            return detail::encode_row_broadcast<Route, DV, true>(bd, params);
        }

        /**
         * @brief Encode an unpack-pipeline source bank clear (`UNPACR_NOP`, `ClearSrc` mode).
         *
         * Available on `SrcA` (`Unpacker0`) and `SrcB` (`Unpacker1`) only. Queues in unpacker order
         * behind earlier transfers on the same engine, updates implied format from `OutDataFormat`,
         * and optionally sets data-valid and flips bank on completion.
         */
        template <DataValid DV, ClearValue Val = ClearValue::Zero, BankScope Banks = BankScope::Current, BankWait Wait = BankWait::FpuBank>
        constexpr hal::Operation clear() const
        {
            static_assert(Route == Destination::SrcA || Route == Destination::SrcB, "UNPACR_NOP only supports SrcA and SrcB");
            static_assert(detail::is_valid(DV), "UNPACR_NOP DataValid must be Keep or Set");
            static_assert(detail::is_valid(Val), "UNPACR_NOP ClearValue must be Zero or NegativeInfinity");
            static_assert(detail::is_valid(Banks), "UNPACR_NOP BankScope must be Current or All");
            static_assert(detail::is_valid(Wait), "UNPACR_NOP BankWait must be FpuBank or UnpackerBank");

            return hal::detail::make_operation(TT_OP_UNPACR_NOP(
                hal::to_underlying(engine()),
                hal::to_underlying(DV),
                hal::to_underlying(Wait),
                hal::to_underlying(Banks),
                hal::to_underlying(Val),
                hal::to_underlying(detail::NopMode::ClearSrc)));
        }

        /**
         * @brief Encode an unpack-pipeline data-valid handoff (`UNPACR_NOP`, `SetDataValid` mode).
         *
         * Available on `SrcA` (`Unpacker0`) and `SrcB` (`Unpacker1`) only. Waits on @p Wait, sets
         * data-valid, and latches the configured `OutDataFormat` without writing source register datums.
         */
        template <BankWait Wait = BankWait::FpuBank>
        constexpr hal::Operation set_dvalid() const
        {
            static_assert(Route == Destination::SrcA || Route == Destination::SrcB, "UNPACR_NOP only supports SrcA and SrcB");
            static_assert(detail::is_valid(Wait), "UNPACR_NOP BankWait must be FpuBank or UnpackerBank");
            return hal::detail::make_operation(TT_OP_UNPACR_NOP(
                hal::to_underlying(engine()),
                0u /*Set_Dvalid: implicitly asserted by SetDataValid mode*/,
                hal::to_underlying(Wait),
                0u /*Bank_Clr_Ctrl*/,
                0u /*Src_ClrVal_Ctrl*/,
                hal::to_underlying(detail::NopMode::SetDataValid)));
        }
    };

    /** @brief Return an encoding view for @p Route. */
    constexpr Operations operation() const
    {
        return {};
    }

    /** @brief Issue an non-incrementing tile transfer (`UNPACR{0,1,2,_DEST}_TILE`). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void tile(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
    {
        hal::run(Operations {}.template tile<DV>(bd, params));
    }

    /** @brief Issue an incrementing-index tile transfer (`UNPACR{0,1,2,_DEST}_TILE_INC`). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void tile_inc(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
    {
        hal::run(Operations {}.template tile_inc<DV>(bd, params));
    }

    /** @brief Issue an non-incrementing face transfer (`UNPACR{0,1,2,_DEST}_FACE`). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void face(const hal::tdma::BufferDescriptorId bd, const Face params = {}) const
    {
        hal::run(Operations {}.template face<DV>(bd, params));
    }

    /** @brief Issue an incrementing-index face transfer (`UNPACR{0,1,2,_DEST}_FACE_INC`). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void face_inc(const hal::tdma::BufferDescriptorId bd, const Face params = {}) const
    {
        hal::run(Operations {}.template face_inc<DV>(bd, params));
    }

    /** @brief Issue an non-incrementing 16-datum row transfer (`UNPACR{0,1,2,_DEST}_ROW`). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void row(const hal::tdma::BufferDescriptorId bd, const Row params = {}) const
    {
        hal::run(Operations {}.template row<DV>(bd, params));
    }

    /** @brief Issue an incrementing-index 16-datum row transfer (`UNPACR{0,1,2,_DEST}_ROW_INC`). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void row_inc(const hal::tdma::BufferDescriptorId bd, const Row params = {}) const
    {
        hal::run(Operations {}.template row_inc<DV>(bd, params));
    }

    /** @brief Issue an non-incrementing-tile strided transfer (`UNPACR{0,1,2,_DEST}_STRIDE`, `Tile_Idx_Inc = 0`). */
    template <DataValid DV, std::uint32_t RowMaskReg = 0u>
    inline __attribute__((always_inline)) void stride(const hal::tdma::BufferDescriptorId bd, const Stride params = {}) const
    {
        hal::run(Operations {}.template stride<DV, RowMaskReg>(bd, params));
    }

    /** @brief Issue an incrementing-tile strided transfer (`UNPACR{0,1,2,_DEST}_STRIDE`, `Tile_Idx_Inc = 1`). */
    template <DataValid DV, std::uint32_t RowMaskReg = 0u>
    inline __attribute__((always_inline)) void stride_inc(const hal::tdma::BufferDescriptorId bd, const StrideInc params = {}) const
    {
        hal::run(Operations {}.template stride_inc<DV, RowMaskReg>(bd, params));
    }

    /** @brief Issue a multi-cycle hardware tilize transfer (`UNPACR_TILIZE`; `SrcA`, `SrcB`, `Dest` only). */
    template <DataValid DV, TilizeReset Reset = TilizeReset::None, std::uint32_t SrcZInc = 0u, std::uint32_t DstZInc = 0u>
    inline __attribute__((always_inline)) void tilize(const hal::tdma::BufferDescriptorId bd) const
    {
        hal::run(Operations {}.template tilize<DV, Reset, SrcZInc, DstZInc>(bd));
    }

    /** @brief Issue an non-incrementing row broadcast (`UNPACR_TILE_MISC`, modes 3..6). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void row_broadcast(const hal::tdma::BufferDescriptorId bd, const RowBroadcast params = {}) const
    {
        hal::run(Operations {}.template row_broadcast<DV>(bd, params));
    }

    /** @brief Issue an incrementing-index row broadcast (`UNPACR_TILE_MISC`, modes 3..6). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void row_broadcast_inc(const hal::tdma::BufferDescriptorId bd, const RowBroadcast params = {}) const
    {
        hal::run(Operations {}.template row_broadcast_inc<DV>(bd, params));
    }

    /** @brief Issue an immediate unpack-pipeline source clear (`UNPACR_NOP`, `SrcA` and `SrcB` only). */
    template <DataValid DV, ClearValue Val = ClearValue::Zero, BankScope Banks = BankScope::Current, BankWait Wait = BankWait::FpuBank>
    inline __attribute__((always_inline)) void clear() const
    {
        hal::detail::run_immediate<Operations {}.template clear<DV, Val, Banks, Wait>()>();
    }

    /** @brief Issue an immediate unpack-pipeline data-valid handoff (`UNPACR_NOP`, `SrcA` and `SrcB` only). */
    template <BankWait Wait = BankWait::FpuBank>
    inline __attribute__((always_inline)) void set_dvalid() const
    {
        hal::detail::run_immediate<Operations {}.template set_dvalid<Wait>()>();
    }

    /**
     * @brief Encode @p transfer for @p Route and issue direct whole-tile `RV_UNPACR` (`ttrv_unpacr`) from live RISC-V registers.
     *
     * @note `RV_UNPACR` cannot be recorded in `REPLAY` or `MOP` buffers.
     */
    template <DataValid DV>
    inline __attribute__((always_inline)) void rv_unpack(const RvTile transfer) const
    {
        const detail::RvWords words = detail::encode_rv_tile<Route, DV, false>(transfer);
        asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /**
     * @brief Encode @p transfer for @p Route and issue counter-indexed whole-tile `RV_UNPACR` (`ttrv_unpacr`) from live RISC-V registers.
     *
     * @note `RV_UNPACR` cannot be recorded in `REPLAY` or `MOP` buffers.
     */
    template <DataValid DV>
    inline __attribute__((always_inline)) void rv_unpack_inc(const RvTile transfer) const
    {
        const detail::RvWords words = detail::encode_rv_tile<Route, DV, true>(transfer);
        asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /**
     * @brief Encode @p transfer for @p Route and issue direct-destination tilize `RV_UNPACR` (`ttrv_unpacr`) from live RISC-V registers.
     *
     * Available on `SrcA`, `SrcB`, and `Dest` only (`SrcS` is rejected at compile time).
     *
     * @note `RV_UNPACR` cannot be recorded in `REPLAY` or `MOP` buffers.
     */
    template <DataValid DV>
    inline __attribute__((always_inline)) void rv_tilize(const RvTilize transfer) const
    {
        const detail::RvWords words = detail::encode_rv_tilize<Route, DV, false>(transfer);
        asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /**
     * @brief Encode @p transfer for @p Route and issue counter-indexed-destination tilize `RV_UNPACR` (`ttrv_unpacr`) from live RISC-V registers.
     *
     * Available on `SrcA`, `SrcB`, and `Dest` only (`SrcS` is rejected at compile time).
     *
     * @note `RV_UNPACR` cannot be recorded in `REPLAY` or `MOP` buffers.
     */
    template <DataValid DV>
    inline __attribute__((always_inline)) void rv_tilize_inc(const RvTilize transfer) const
    {
        const detail::RvWords words = detail::encode_rv_tilize<Route, DV, true>(transfer);
        asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }
};

/**
 * @brief Zero-size handle for sparse-matmul metadata unpacking (`UNPACR_TILE_MISC`, mode 0).
 *
 * Executes on @ref Engine::Unpacker0 and unpacks into the SrcB metadata buffer. Both the buffer
 * descriptor format and `THCON_UNPACKER0_REG0.OutDataFormat` must be configured to `DataFormat::UInt8`.
 * Pair with `hal::tensix_registers::(SrcB | SrcBMetadata)` when setting data-valid from the sync
 * unit so SrcB data and metadata bank pointers stay aligned.
 */
class SrcBMetadataHandle
{
public:
    /** @brief Return the physical @ref Engine executing metadata unpack (`Unpacker0`). */
    static constexpr Engine engine()
    {
        return Engine::Unpacker0;
    }

    /** @brief Return the TRISC MMIO @ref ArgFifo handle for `Unpacker0`. */
    static constexpr ArgFifo<Engine::Unpacker0> arg_fifo()
    {
        return {};
    }

    /** @brief Encode metadata unpack instructions without issuing them (for MOP or replay use). */
    class Operations
    {
    public:
        /** @brief Encode an non-incrementing metadata tile unpack (`UNPACR_TILE_MISC`, mode 0). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation tile(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
        {
            return detail::encode_metadata<DV, false>(bd, params);
        }

        /** @brief Encode an incrementing-index metadata tile unpack (`UNPACR_TILE_MISC`, mode 0). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation tile_inc(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
        {
            return detail::encode_metadata<DV, true>(bd, params);
        }
    };

    /** @brief Return an encoding view for @ref SrcBMetadata. */
    constexpr Operations operation() const
    {
        return {};
    }

    /** @brief Issue an non-incrementing metadata tile unpack (`UNPACR_TILE_MISC`, mode 0). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void tile(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
    {
        hal::run(Operations {}.template tile<DV>(bd, params));
    }

    /** @brief Issue an incrementing-index metadata tile unpack (`UNPACR_TILE_MISC`, mode 0). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void tile_inc(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
    {
        hal::run(Operations {}.template tile_inc<DV>(bd, params));
    }
};

/** @brief Generic accessor for destination handle @p Route (for templated callers). */
template <Destination Route>
inline constexpr DestinationHandle<Route> target {};

/** @brief Unpacker 0 -> SrcA handle. */
inline constexpr DestinationHandle<Destination::SrcA> SrcA {};

/** @brief Unpacker 1 -> SrcB handle. */
inline constexpr DestinationHandle<Destination::SrcB> SrcB {};

/** @brief Unpacker 2 -> SrcS handle. */
inline constexpr DestinationHandle<Destination::SrcS> SrcS {};

/** @brief Unpacker 0 -> Dest handle. */
inline constexpr DestinationHandle<Destination::Dest> Dest {};

/** @brief Unpacker 0 -> SrcB sparse-matmul metadata handle. */
inline constexpr SrcBMetadataHandle SrcBMetadata {};

} // namespace hal::unpack
