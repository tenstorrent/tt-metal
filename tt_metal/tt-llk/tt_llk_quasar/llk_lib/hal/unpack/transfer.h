// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../tdma/buffer_descriptor.h"
#include "../tdma/counters.h"
#include "../tdma/detail/rv_transfer.h"
#include "../tdma/types.h"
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

/** @brief Maximum 3-bit row-mask register index for UNPACR*_STRIDE (`0..7`, `UnpackStrideRowMask[0..7]`). */
inline constexpr std::uint32_t STRIDE_ROW_MASK_REG_MAX = 0x7u;

/** @brief Maximum 4-bit destination row/Y counter increment for UNPACR*_STRIDE (`0` resets counter; `1..15` increments). */
inline constexpr std::uint32_t STRIDE_DST_ROW_INC_MAX = 0xfu;

/** @brief Maximum 5-bit source tile offset / increment for UNPACR_TILE_MISC (`0..31`). */
inline constexpr std::uint32_t MISC_SRC_TILE_MAX = 0x1fu;

/** @brief Maximum 2-bit destination tile offset / increment for UNPACR_TILE_MISC (`0..3`). */
inline constexpr std::uint32_t MISC_DST_TILE_MAX = 0x3u;

/** @brief Tile offsets (non-incrementing mode) or post-increments (increment mode) for `tile` / `tile_inc` and `.to_metadata()`. */
struct Tile
{
    std::uint32_t src_tile = 0u; ///< Source L1 tile offset / post-increment (`0..255`; `0..31` on `.to_metadata()`).
    std::uint32_t dst_tile = 0u; ///< Destination register tile offset / post-increment (`0..511`; `0..3` on `.to_metadata()`).
};

/** @brief Face offsets / post-increments and power-of-2 tile-offset steps for `face` / `face_inc`. */
struct Face
{
    std::uint32_t src_face              = 0u;                            ///< Source face offset / post-increment (`0..3`).
    std::uint32_t dst_face              = 0u;                            ///< Destination face offset / post-increment (`0..3`).
    hal::tdma::L1TileStep src_tile_inc  = hal::tdma::L1TileStep::Step0;  ///< Post-transfer L1 source tile-offset step (`{0, 1, 2, 4, 8, 16, 32, 64}`).
    hal::tdma::RegTileStep dst_tile_inc = hal::tdma::RegTileStep::Step0; ///< Post-transfer register destination tile-offset step (`{0, 1, 2, 4}`).
};

/** @brief Row and face offsets / post-increments and power-of-2 tile-offset steps for `row` / `row_inc`. */
struct Row
{
    std::uint32_t src_row               = 0u;                            ///< Source row offset / post-increment (`0..15`).
    std::uint32_t dst_row               = 0u;                            ///< Destination row offset / post-increment (`0..15`).
    std::uint32_t src_face              = 0u;                            ///< Source face offset / post-increment (`0..3`).
    std::uint32_t dst_face              = 0u;                            ///< Destination face offset / post-increment (`0..3`).
    hal::tdma::L1TileStep src_tile_inc  = hal::tdma::L1TileStep::Step0;  ///< Post-transfer L1 source tile-offset step (`{0, 1, 2, 4, 8, 16, 32, 64}`).
    hal::tdma::RegTileStep dst_tile_inc = hal::tdma::RegTileStep::Step0; ///< Post-transfer register destination tile-offset step (`{0, 1, 2, 4}`).
};

/** @brief Runtime arguments for non-incrementing-tile `stride` (`Tile_Idx_Inc = 0`). */
struct Stride
{
    std::uint32_t l1_row      = 0u; ///< Starting 16-datum L1 row index (`0..63`).
    std::uint32_t l1_tile     = 0u; ///< Non-incrementing L1 tile offset added onto the source tile counter (`0..7`).
    std::uint32_t dst_row_inc = 0u; ///< Destination row/Y counter update (`0` resets to 0, `1..15` increments).
};

/** @brief Runtime arguments for incrementing-tile `stride_inc` (`Tile_Idx_Inc = 1`). */
struct StrideInc
{
    std::uint32_t l1_row                  = 0u;                               ///< Starting 16-datum L1 row index (`0..63`).
    hal::tdma::StrideTileStep l1_tile_inc = hal::tdma::StrideTileStep::Step1; ///< Post-transfer L1 tile increment (`Step1..Step128`).
    std::uint32_t dst_row_inc             = 0u;                               ///< Destination row/Y counter update (`0` resets to 0, `1..15` increments).
};

/** @brief Tile and source face/row selection for `row_broadcast` / `row_broadcast_inc` (`UNPACR_TILE_MISC`). */
struct RowBroadcast
{
    std::uint32_t src_tile = 0u; ///< Source L1 tile offset / post-increment (`0..31`, 5-bit field).
    std::uint32_t dst_tile = 0u; ///< Destination tile offset / post-increment (`0..3`).
    std::uint32_t src_face = 0u; ///< Source face containing the broadcast row (`0..3`).
    std::uint32_t src_row  = 0u; ///< Source row within @ref src_face (`0..15`).
};

/**
 * @brief Descriptor for a whole-tile `RV_UNPACR` transfer (`rv_unpack` / `rv_unpack_inc`).
 *
 * - `rv_unpack`: @ref l1_addr_16b is the direct L1 tile address; @ref dst_row is explicit.
 * - `rv_unpack_inc`: @ref l1_addr_16b is the L1 buffer base indexed by TDMA counters (@ref dst_row must be 0).
 *
 * @note `RV_UNPACR` cannot be recorded in `REPLAY` or `MOP` buffers.
 */
struct RvTile
{
    std::uint32_t l1_addr_16b     = 0u;                             ///< 16B L1 tile address (`rv_unpack`) or base (`rv_unpack_inc`).
    std::uint32_t dst_row         = 0u;                             ///< Destination start row in 16-datum units (`0..1023`; 0 for `_inc`).
    DataFormat src_format         = DataFormat::Float16_b;          ///< Legal Quasar L1 source format.
    DataFormat dst_format         = DataFormat::Float16_b;          ///< Legal Quasar unpacker output format (route- and pair-validated).
    hal::tdma::TileSize tile_size = hal::tdma::TileSize::Tile32x32; ///< Hardware tile dimensions.
    bool inc_src                  = false;                          ///< Post-increment source tile counter by 1.
    bool inc_dst                  = false;                          ///< Post-increment destination tile counter by 1.
};

/**
 * @brief Descriptor for a tilize `RV_UNPACR` transfer (`rv_tilize` / `rv_tilize_inc`, `Unpacker0`/`Unpacker1` only, `Tile32x32`).
 *
 * - `rv_tilize`: writes to explicit @ref dst_row.
 * - `rv_tilize_inc`: writes via the TDMA destination counter (@ref dst_row must be 0); @ref l1_row_offset remains active on top of @ref l1_base_addr_16b.
 *
 * @note @ref l1_row_offset and @ref tilize_stride are in 16-datum row units (not 16-byte L1 lines).
 * @note `RV_UNPACR` cannot be recorded in `REPLAY` or `MOP` buffers.
 */
struct RvTilize
{
    std::uint32_t l1_base_addr_16b = 0u;                    ///< 16B L1 buffer base address (`<= hal::tdma::RV_L1_ADDR_16B_MAX`).
    std::uint32_t l1_row_offset    = 0u;                    ///< Starting L1 row offset from base in 16-datum units (`<= hal::tdma::RV_L1_ROW_OFFSET_MAX`).
    std::uint32_t dst_row          = 0u;                    ///< Destination start row in 16-datum units (`0..1023`; 0 for `_inc`).
    DataFormat src_format          = DataFormat::Float16_b; ///< Legal Quasar L1 source format.
    DataFormat dst_format          = DataFormat::Float16_b; ///< Legal Quasar unpacker output format (route- and pair-validated).
    std::uint32_t tilize_stride    = 0u;                    ///< Tilize row stride in 16-datum units (`0..65535`).
    bool inc_src                   = false;                 ///< Post-increment source tile counter by 1.
    bool inc_dst                   = false;                 ///< Post-increment destination tile counter by 1.
};

namespace detail
{

using RvWords = hal::tdma::detail::RvWords;

enum class Route : std::uint32_t
{
    SrcA = 0u,
    SrcB = 1u,
    SrcS = 2u,
    Dest = 3u,
};

constexpr Route default_route(const Engine engine)
{
    switch (engine)
    {
        case Engine::Unpacker0:
            return Route::SrcA;
        case Engine::Unpacker1:
            return Route::SrcB;
        default:
            return Route::SrcS;
    }
}

constexpr hal::tdma::counters::Target counter_target(const Engine engine)
{
    switch (engine)
    {
        case Engine::Unpacker0:
            return hal::tdma::counters::Target::Unpacker0;
        case Engine::Unpacker1:
            return hal::tdma::counters::Target::Unpacker1;
        default:
            return hal::tdma::counters::Target::Unpacker2;
    }
}

inline constexpr std::uint32_t MISC_TYPE_METADATA   = 0u;
inline constexpr std::uint32_t MISC_TYPE_BCAST_BASE = 3u; // 3 = SrcA, 4 = SrcB, 5 = SrcS, 6 = Dest.

template <Route R, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_tile(const hal::tdma::BufferDescriptorId bd, const Tile params)
{
    static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
    hal::tdma::detail::validate_bd(bd);
    hal::detail::require(params.src_tile <= hal::tdma::L1_TILE_IDX_MAX, "UNPACR TILE src_tile must fit in 8 bits (<= 255)");
    hal::detail::require(params.dst_tile <= hal::tdma::REG_TILE_IDX_MAX, "UNPACR TILE dst_tile must fit in 9 bits (<= 511)");

    const std::uint32_t bd_bits     = hal::to_underlying(bd);
    constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

    if constexpr (Increment)
    {
        if constexpr (R == Route::SrcA)
        {
            return hal::detail::make_operation(TT_OP_UNPACR0_TILE_INC(params.dst_tile, params.src_tile, bd_bits, dv_bits));
        }
        else if constexpr (R == Route::SrcB)
        {
            return hal::detail::make_operation(TT_OP_UNPACR1_TILE_INC(params.dst_tile, params.src_tile, bd_bits, dv_bits));
        }
        else if constexpr (R == Route::SrcS)
        {
            return hal::detail::make_operation(TT_OP_UNPACR2_TILE_INC(params.dst_tile, params.src_tile, bd_bits, dv_bits));
        }
        else
        {
            return hal::detail::make_operation(TT_OP_UNPACR_DEST_TILE_INC(params.dst_tile, params.src_tile, bd_bits, dv_bits));
        }
    }
    else
    {
        if constexpr (R == Route::SrcA)
        {
            return hal::detail::make_operation(TT_OP_UNPACR0_TILE(params.dst_tile, params.src_tile, bd_bits, dv_bits));
        }
        else if constexpr (R == Route::SrcB)
        {
            return hal::detail::make_operation(TT_OP_UNPACR1_TILE(params.dst_tile, params.src_tile, bd_bits, dv_bits));
        }
        else if constexpr (R == Route::SrcS)
        {
            return hal::detail::make_operation(TT_OP_UNPACR2_TILE(params.dst_tile, params.src_tile, bd_bits, dv_bits));
        }
        else
        {
            return hal::detail::make_operation(TT_OP_UNPACR_DEST_TILE(params.dst_tile, params.src_tile, bd_bits, dv_bits));
        }
    }
}

template <Route R, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_face(const hal::tdma::BufferDescriptorId bd, const Face params)
{
    static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
    hal::tdma::detail::validate_bd(bd);
    hal::detail::require(params.src_face <= hal::tdma::FACE_IDX_MAX, "UNPACR FACE src_face must be in [0, 3]");
    hal::detail::require(params.dst_face <= hal::tdma::FACE_IDX_MAX, "UNPACR FACE dst_face must be in [0, 3]");
    hal::detail::require(hal::tdma::detail::is_valid(params.src_tile_inc), "UNPACR FACE src_tile_inc must be a valid hal::tdma::L1TileStep");
    hal::detail::require(hal::tdma::detail::is_valid(params.dst_tile_inc), "UNPACR FACE dst_tile_inc must be a valid hal::tdma::RegTileStep");

    const std::uint32_t bd_bits     = hal::to_underlying(bd);
    const std::uint32_t src_step    = hal::to_underlying(params.src_tile_inc);
    const std::uint32_t dst_step    = hal::to_underlying(params.dst_tile_inc);
    constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

    if constexpr (Increment)
    {
        if constexpr (R == Route::SrcA)
        {
            return hal::detail::make_operation(TT_OP_UNPACR0_FACE_INC(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else if constexpr (R == Route::SrcB)
        {
            return hal::detail::make_operation(TT_OP_UNPACR1_FACE_INC(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else if constexpr (R == Route::SrcS)
        {
            return hal::detail::make_operation(TT_OP_UNPACR2_FACE_INC(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else
        {
            return hal::detail::make_operation(TT_OP_UNPACR_DEST_FACE_INC(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
    }
    else
    {
        if constexpr (R == Route::SrcA)
        {
            return hal::detail::make_operation(TT_OP_UNPACR0_FACE(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else if constexpr (R == Route::SrcB)
        {
            return hal::detail::make_operation(TT_OP_UNPACR1_FACE(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else if constexpr (R == Route::SrcS)
        {
            return hal::detail::make_operation(TT_OP_UNPACR2_FACE(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else
        {
            return hal::detail::make_operation(TT_OP_UNPACR_DEST_FACE(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
    }
}

template <Route R, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_row(const hal::tdma::BufferDescriptorId bd, const Row params)
{
    static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
    hal::tdma::detail::validate_bd(bd);
    hal::detail::require(params.src_row <= hal::tdma::ROW_IDX_MAX, "UNPACR ROW src_row must be in [0, 15]");
    hal::detail::require(params.dst_row <= hal::tdma::ROW_IDX_MAX, "UNPACR ROW dst_row must be in [0, 15]");
    hal::detail::require(params.src_face <= hal::tdma::FACE_IDX_MAX, "UNPACR ROW src_face must be in [0, 3]");
    hal::detail::require(params.dst_face <= hal::tdma::FACE_IDX_MAX, "UNPACR ROW dst_face must be in [0, 3]");
    hal::detail::require(hal::tdma::detail::is_valid(params.src_tile_inc), "UNPACR ROW src_tile_inc must be a valid hal::tdma::L1TileStep");
    hal::detail::require(hal::tdma::detail::is_valid(params.dst_tile_inc), "UNPACR ROW dst_tile_inc must be a valid hal::tdma::RegTileStep");

    const std::uint32_t bd_bits     = hal::to_underlying(bd);
    const std::uint32_t src_step    = hal::to_underlying(params.src_tile_inc);
    const std::uint32_t dst_step    = hal::to_underlying(params.dst_tile_inc);
    constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

    if constexpr (Increment)
    {
        if constexpr (R == Route::SrcA)
        {
            return hal::detail::make_operation(
                TT_OP_UNPACR0_ROW_INC(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else if constexpr (R == Route::SrcB)
        {
            return hal::detail::make_operation(
                TT_OP_UNPACR1_ROW_INC(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else if constexpr (R == Route::SrcS)
        {
            return hal::detail::make_operation(
                TT_OP_UNPACR2_ROW_INC(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else
        {
            return hal::detail::make_operation(
                TT_OP_UNPACR_DEST_ROW_INC(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
    }
    else
    {
        if constexpr (R == Route::SrcA)
        {
            return hal::detail::make_operation(
                TT_OP_UNPACR0_ROW(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else if constexpr (R == Route::SrcB)
        {
            return hal::detail::make_operation(
                TT_OP_UNPACR1_ROW(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else if constexpr (R == Route::SrcS)
        {
            return hal::detail::make_operation(
                TT_OP_UNPACR2_ROW(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else
        {
            return hal::detail::make_operation(
                TT_OP_UNPACR_DEST_ROW(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
    }
}

template <Route R, DataValid DV, std::uint32_t RowMaskReg, std::uint32_t TileIdxInc>
inline constexpr __attribute__((always_inline)) hal::Operation encode_stride_raw(
    const hal::tdma::BufferDescriptorId bd, const std::uint32_t l1_row, const std::uint32_t l1_tile_field, const std::uint32_t dst_row_inc)
{
    static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
    static_assert(RowMaskReg <= STRIDE_ROW_MASK_REG_MAX, "UNPACR STRIDE RowMaskReg must be in [0, 7]");
    hal::tdma::detail::validate_bd(bd);
    hal::detail::require(l1_row <= hal::tdma::STRIDE_L1_ROW_MAX, "UNPACR STRIDE l1_row must be in [0, 63]");
    hal::detail::require(dst_row_inc <= STRIDE_DST_ROW_INC_MAX, "UNPACR STRIDE dst_row_inc must be in [0, 15]");

    const std::uint32_t bd_bits     = hal::to_underlying(bd);
    constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

    if constexpr (R == Route::SrcA)
    {
        return hal::detail::make_operation(TT_OP_UNPACR0_STRIDE(dst_row_inc, l1_tile_field, TileIdxInc, RowMaskReg, l1_row, bd_bits, dv_bits));
    }
    else if constexpr (R == Route::SrcB)
    {
        return hal::detail::make_operation(TT_OP_UNPACR1_STRIDE(dst_row_inc, l1_tile_field, TileIdxInc, RowMaskReg, l1_row, bd_bits, dv_bits));
    }
    else if constexpr (R == Route::SrcS)
    {
        return hal::detail::make_operation(TT_OP_UNPACR2_STRIDE(dst_row_inc, l1_tile_field, TileIdxInc, RowMaskReg, l1_row, bd_bits, dv_bits));
    }
    else
    {
        return hal::detail::make_operation(TT_OP_UNPACR_DEST_STRIDE(dst_row_inc, l1_tile_field, TileIdxInc, RowMaskReg, l1_row, bd_bits, dv_bits));
    }
}

template <DataValid DV, std::uint32_t UnpackType, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_tile_misc(
    const hal::tdma::BufferDescriptorId bd, const std::uint32_t src_tile, const std::uint32_t dst_tile, const std::uint32_t row_bcast_idx)
{
    static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
    hal::tdma::detail::validate_bd(bd);
    hal::detail::require(src_tile <= MISC_SRC_TILE_MAX, "UNPACR_TILE_MISC src_tile must fit in 5 bits (<= 31)");
    hal::detail::require(dst_tile <= MISC_DST_TILE_MAX, "UNPACR_TILE_MISC dst_tile must fit in 2 bits (<= 3)");

    return hal::detail::make_operation(
        TT_OP_UNPACR_TILE_MISC(UnpackType, row_bcast_idx, Increment ? 1u : 0u, dst_tile, src_tile, hal::to_underlying(bd), hal::to_underlying(DV)));
}

template <Route R, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_row_broadcast(const hal::tdma::BufferDescriptorId bd, const RowBroadcast params)
{
    hal::detail::require(params.src_face <= hal::tdma::FACE_IDX_MAX, "UNPACR_TILE_MISC src_face must be in [0, 3]");
    hal::detail::require(params.src_row <= hal::tdma::ROW_IDX_MAX, "UNPACR_TILE_MISC src_row must be in [0, 15]");

    constexpr std::uint32_t unpack_type = MISC_TYPE_BCAST_BASE + hal::to_underlying(R);
    const std::uint32_t row_bcast_idx   = (params.src_row << 2u) | params.src_face;
    return encode_tile_misc<DV, unpack_type, Increment>(bd, params.src_tile, params.dst_tile, row_bcast_idx);
}

template <DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_metadata(const hal::tdma::BufferDescriptorId bd, const Tile params)
{
    return encode_tile_misc<DV, MISC_TYPE_METADATA, Increment>(bd, params.src_tile, params.dst_tile, 0u /*Row_Bcast_Row_Idx*/);
}

/** @brief Return whether `(src, dst)` is a hardware-legal Quasar unpacker gasket format conversion for @p route. */
constexpr bool is_valid_unpack_conversion(const Route route, const DataFormat src, const DataFormat dst)
{
    const std::uint32_t src_bit = hal::tdma::detail::format_bit(src);
    const std::uint32_t dst_bit = hal::tdma::detail::format_bit(dst);
    if (src_bit == 0u || dst_bit == 0u)
    {
        return false;
    }

    const bool dest_or_srcs           = (route == Route::Dest || route == Route::SrcS);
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

template <Route R, DataValid DV, bool Tilize>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_common(
    const std::uint32_t l1_base_addr_16b,
    const std::uint32_t l1_addr_or_row_offset,
    const std::uint32_t dst_row,
    const DataFormat src_format,
    const DataFormat dst_format,
    const hal::tdma::TileSize tile_size,
    const std::uint32_t tilize_stride,
    const bool inc_mode,
    const bool inc_src,
    const bool inc_dst)
{
    static_assert(is_valid(DV), "RV_UNPACR DataValid must be Keep or Set");
    static_assert(!Tilize || R != Route::SrcS, "RV_UNPACR tilize does not support Unpacker2 (SrcS)");
    hal::detail::require(
        is_valid_unpack_conversion(R, src_format, dst_format),
        "RV_UNPACR (src_format, dst_format) pair is not a legal Quasar unpacker conversion for this route");
    hal::detail::require(tile_size != hal::tdma::TileSize::Face1x16 || !is_2x_format(dst_format), "RV_UNPACR 2x output formats cannot use TileSize::Face1x16");

    return hal::tdma::detail::encode_rv_words<Tilize>(
        l1_base_addr_16b,
        l1_addr_or_row_offset,
        dst_row,
        hal::to_underlying(DV),
        src_format /*l1_format*/,
        dst_format /*reg_format*/,
        tile_size,
        tilize_stride,
        inc_mode,
        inc_src /*inc_l1*/,
        inc_dst /*inc_reg*/,
        hal::to_underlying(R));
}

template <Route R, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_tile(const RvTile transfer)
{
    return encode_rv_common<R, DV, false>(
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

template <Route R, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_tilize(const RvTilize transfer)
{
    return encode_rv_common<R, DV, true>(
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

/** @brief Shared transfer surface for one Quasar unpack write route (SrcA, SrcB, SrcS, or Dest). */
template <Route R>
class RouteTransfer
{
public:
    /** @brief Encode unpack transfer instructions for this route without issuing them (for MOP or replay use). */
    class Operations
    {
    public:
        /** @brief Encode a non-incrementing tile transfer (`UNPACR{0,1,2,_DEST}_TILE`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation tile(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
        {
            return encode_tile<R, DV, false>(bd, params);
        }

        /** @brief Encode an incrementing-index tile transfer (`UNPACR{0,1,2,_DEST}_TILE_INC`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation tile_inc(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
        {
            return encode_tile<R, DV, true>(bd, params);
        }

        /** @brief Encode a non-incrementing face transfer (`UNPACR{0,1,2,_DEST}_FACE`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation face(const hal::tdma::BufferDescriptorId bd, const Face params = {}) const
        {
            return encode_face<R, DV, false>(bd, params);
        }

        /** @brief Encode an incrementing-index face transfer (`UNPACR{0,1,2,_DEST}_FACE_INC`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation face_inc(const hal::tdma::BufferDescriptorId bd, const Face params = {}) const
        {
            return encode_face<R, DV, true>(bd, params);
        }

        /** @brief Encode a non-incrementing 16-datum row transfer (`UNPACR{0,1,2,_DEST}_ROW`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation row(const hal::tdma::BufferDescriptorId bd, const Row params = {}) const
        {
            return encode_row<R, DV, false>(bd, params);
        }

        /** @brief Encode an incrementing-index 16-datum row transfer (`UNPACR{0,1,2,_DEST}_ROW_INC`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation row_inc(const hal::tdma::BufferDescriptorId bd, const Row params = {}) const
        {
            return encode_row<R, DV, true>(bd, params);
        }

        /**
         * @brief Encode a non-incrementing-tile strided transfer (`UNPACR{0,1,2,_DEST}_STRIDE`, `Tile_Idx_Inc = 0`).
         *
         * @tparam RowMaskReg: Index into `THCON_UNPACKER*_REG1.UnpackStrideRowMask` (`0..7`).
         * @note Does not consume `ArgFifo`; disables Y/Z wraparound (tile counters still wrap at `WrapTileDim` when non-zero).
         */
        template <DataValid DV, std::uint32_t RowMaskReg = 0u>
        constexpr __attribute__((always_inline)) hal::Operation stride(const hal::tdma::BufferDescriptorId bd, const Stride params = {}) const
        {
            hal::detail::require(params.l1_tile <= hal::tdma::STRIDE_L1_TILE_MAX, "UNPACR STRIDE l1_tile must be in [0, 7]");
            return encode_stride_raw<R, DV, RowMaskReg, 0u>(bd, params.l1_row, params.l1_tile, params.dst_row_inc);
        }

        /** @brief Encode an incrementing-tile strided transfer (`UNPACR{0,1,2,_DEST}_STRIDE`, `Tile_Idx_Inc = 1`; see @ref stride). */
        template <DataValid DV, std::uint32_t RowMaskReg = 0u>
        constexpr __attribute__((always_inline)) hal::Operation stride_inc(const hal::tdma::BufferDescriptorId bd, const StrideInc params = {}) const
        {
            hal::detail::require(hal::tdma::detail::is_valid(params.l1_tile_inc), "UNPACR STRIDE l1_tile_inc must be a valid hal::tdma::StrideTileStep");
            return encode_stride_raw<R, DV, RowMaskReg, 1u>(bd, params.l1_row, hal::to_underlying(params.l1_tile_inc), params.dst_row_inc);
        }

        /**
         * @brief Encode a multi-cycle hardware tilize transfer (`UNPACR_TILIZE`).
         *
         * Available on `Unpacker0` (`SrcA` / `.to_dest()`) and `Unpacker1` (`SrcB`) only (`Unpacker2` / `SrcS` is reserved).
         *
         * @tparam DV: Whether to set data-valid on completion.
         * @tparam Reset: Z-counter reset mask applied after the transfer.
         * @tparam SrcZInc: Source Z-counter post-increment (`0..3`).
         * @tparam DstZInc: Destination Z-counter post-increment (`0..3`).
         * @note Requires @p bd to be configured with `hal::tdma::TileSize::Tile32x32`; disables face/row (Y/Z) counter wraparound.
         */
        template <DataValid DV, hal::tdma::ZCounterReset Reset = hal::tdma::ZCounterReset::None, std::uint32_t SrcZInc = 0u, std::uint32_t DstZInc = 0u>
        constexpr __attribute__((always_inline)) hal::Operation tilize(const hal::tdma::BufferDescriptorId bd) const
        {
            static_assert(R != Route::SrcS, "UNPACR_TILIZE does not support Unpacker2 (SrcS)");
            static_assert(is_valid(DV), "UNPACR_TILIZE DataValid must be Keep or Set");
            static_assert(hal::tdma::detail::is_valid(Reset), "UNPACR_TILIZE ZCounterReset must be None, SrcZ, DstZ, or Both");
            static_assert(SrcZInc <= hal::tdma::Z_INC_MAX, "UNPACR_TILIZE SrcZInc must be in [0, 3]");
            static_assert(DstZInc <= hal::tdma::Z_INC_MAX, "UNPACR_TILIZE DstZInc must be in [0, 3]");
            hal::tdma::detail::validate_bd(bd);

            return hal::detail::make_operation(TT_OP_UNPACR_TILIZE(
                0u /*Reserved*/, hal::to_underlying(Reset), DstZInc, SrcZInc, hal::to_underlying(R), hal::to_underlying(bd), hal::to_underlying(DV)));
        }

        /** @brief Encode a non-incrementing row broadcast (`UNPACR_TILE_MISC`, modes 3..6). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation row_broadcast(const hal::tdma::BufferDescriptorId bd, const RowBroadcast params = {}) const
        {
            return encode_row_broadcast<R, DV, false>(bd, params);
        }

        /** @brief Encode an incrementing-index row broadcast (`UNPACR_TILE_MISC`, modes 3..6). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation row_broadcast_inc(const hal::tdma::BufferDescriptorId bd, const RowBroadcast params = {}) const
        {
            return encode_row_broadcast<R, DV, true>(bd, params);
        }
    };

    /** @brief Return an encoding view for this route. */
    constexpr Operations operation() const
    {
        return {};
    }

    /** @brief Issue a non-incrementing tile transfer (`UNPACR{0,1,2,_DEST}_TILE`). */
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

    /** @brief Issue a non-incrementing face transfer (`UNPACR{0,1,2,_DEST}_FACE`). */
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

    /** @brief Issue a non-incrementing 16-datum row transfer (`UNPACR{0,1,2,_DEST}_ROW`). */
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

    /** @brief Issue a non-incrementing-tile strided transfer (`UNPACR{0,1,2,_DEST}_STRIDE`, `Tile_Idx_Inc = 0`). */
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

    /** @brief Issue a multi-cycle hardware tilize transfer (`UNPACR_TILIZE`; `Unpacker0` / `.to_dest()` / `Unpacker1` only). */
    template <DataValid DV, hal::tdma::ZCounterReset Reset = hal::tdma::ZCounterReset::None, std::uint32_t SrcZInc = 0u, std::uint32_t DstZInc = 0u>
    inline __attribute__((always_inline)) void tilize(const hal::tdma::BufferDescriptorId bd) const
    {
        hal::run(Operations {}.template tilize<DV, Reset, SrcZInc, DstZInc>(bd));
    }

    /** @brief Issue a non-incrementing row broadcast (`UNPACR_TILE_MISC`, modes 3..6). */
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

    /** @brief Issue direct whole-tile `RV_UNPACR` (`ttrv_unpacr`; see @ref RvTile). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void rv_unpack(const RvTile transfer) const
    {
        const RvWords words = encode_rv_tile<R, DV, false>(transfer);
        asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /** @brief Issue counter-indexed whole-tile `RV_UNPACR` (`ttrv_unpacr`; see @ref RvTile). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void rv_unpack_inc(const RvTile transfer) const
    {
        const RvWords words = encode_rv_tile<R, DV, true>(transfer);
        asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /** @brief Issue direct-destination tilize `RV_UNPACR` (`ttrv_unpacr`, `Unpacker0`/`Unpacker1` only; see @ref RvTilize). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void rv_tilize(const RvTilize transfer) const
    {
        const RvWords words = encode_rv_tilize<R, DV, false>(transfer);
        asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /** @brief Issue counter-indexed tilize `RV_UNPACR` (`ttrv_unpacr`, `Unpacker0`/`Unpacker1` only; see @ref RvTilize). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void rv_tilize_inc(const RvTilize transfer) const
    {
        const RvWords words = encode_rv_tilize<R, DV, true>(transfer);
        asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }
};

} // namespace detail

/**
 * @brief Zero-size route view for unpacking L1 -> Dest through @ref Unpacker0 (`Unpacker0.to_dest()`).
 *
 * Shares `Unpacker0.counters()` and `Unpacker0.arg_fifo()` with `Unpacker0` (SrcA) and
 * `Unpacker0.to_metadata()`.
 *
 * @note Partial-column `UNPACR_DEST_STRIDE` writes to a `ZEROACC` zero-flagged Dest row produce
 *       undefined behavior, and any `UNPACR_DEST_*` write issued concurrently with `ZEROACC` drops
 *       the regular zero-flag clear (even on disjoint rows); drain `hal::tensix_registers::Dest`
 *       clears before unpacking to Dest.
 */
using DestRoute = detail::RouteTransfer<detail::Route::Dest>;

/**
 * @brief Zero-size route view for sparse-matmul metadata unpacking through @ref Unpacker0 (`Unpacker0.to_metadata()`).
 *
 * Executes on `Unpacker0` (`UNPACR_TILE_MISC`, mode 0), sharing `Unpacker0.counters()` and
 * `Unpacker0.arg_fifo()`. Both the buffer descriptor format and `THCON_UNPACKER0_REG0.OutDataFormat`
 * must be configured to `DataFormat::UInt8`. Pair with `hal::tensix_registers::(SrcB | SrcBMetadata)`
 * when setting data-valid from the sync unit so SrcB data and metadata bank pointers stay aligned.
 */
class MetadataRoute
{
public:
    /** @brief Encode metadata unpack instructions without issuing them (for MOP or replay use). */
    class Operations
    {
    public:
        /** @brief Encode a non-incrementing metadata tile unpack (`UNPACR_TILE_MISC`, mode 0). */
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

    /** @brief Return an encoding view for metadata unpack. */
    constexpr Operations operation() const
    {
        return {};
    }

    /** @brief Issue a non-incrementing metadata tile unpack (`UNPACR_TILE_MISC`, mode 0). */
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

/**
 * @brief Zero-size handle for one physical Quasar unpacker engine (`Unpacker0`, `Unpacker1`, or `Unpacker2`).
 *
 * `Unpacker0` defaults to `SrcA` and additionally exposes @ref to_dest and @ref to_metadata for its
 * alternate write routes; `Unpacker1` writes `SrcB`; `Unpacker2` writes `SrcS`. Engine-owned
 * resources (@ref counters, @ref arg_fifo, and `UNPACR_NOP` @ref clear / @ref set_dvalid) live
 * directly on the engine handle so shared hardware state across `Unpacker0`'s routes is explicit.
 *
 * @tparam Eng: Physical unpacker engine (@ref Engine::Unpacker0, Unpacker1, or Unpacker2).
 *
 * @note Addressing convention: non-`_inc` ops (`tile`, `face`, `row`, `stride`, `row_broadcast`)
 *       add their operand as a non-persistent offset onto the engine's current TDMA counter without
 *       modifying that counter. `*_inc` ops address at the current TDMA counter and apply their
 *       operand as a post-increment afterward (`0` holds the counter in place, except `stride_inc`
 *       whose minimum `StrideTileStep` is `Step1`). When `EnableArgFifo` is set in CFG, `ArgFifo`
 *       entries are consumed by non-incrementing `tile`, `face`, `row`, and `UNPACR_TILE_MISC`
 *       (`row_broadcast` / `to_metadata()`) — not by `stride` / `stride_inc`.
 * @note Output data formats, transpose, `WrapTileDim`, `Unpacker2` auto-loop, stride row masks /
 *       offsets / fill value, and `EnableArgFifo` / `ArgFifoMode` live in `hal::cfg::Unpacker0..2`
 *       so callers can coalesce sibling fields in the same 32-bit CFG word.
 * @note `UNPACR_TILE_MISC` set-stride modes (SrcA/SrcB strided register writes) are intentionally
 *       omitted because strided Src register state can scatter subsequent Dest-to-Src register moves;
 *       plain `stride` / `stride_inc` (strided L1 reads) remain supported.
 */
template <Engine Eng>
class UnpackerHandle : public detail::RouteTransfer<detail::default_route(Eng)>
{
    static_assert(detail::is_valid(Eng), "Unpack Engine must be Unpacker0, Unpacker1, or Unpacker2");

    using Base = detail::RouteTransfer<detail::default_route(Eng)>;

public:
    /** @brief Return the physical @ref Engine represented by this handle. */
    static constexpr Engine engine()
    {
        return Eng;
    }

    /** @brief Return the TDMA index-counter handle owned by @p Eng. */
    static constexpr hal::tdma::counters::Handle<detail::counter_target(Eng)> counters()
    {
        return {};
    }

    /** @brief Return the TRISC MMIO @ref ArgFifo handle owned by @p Eng. */
    static constexpr ArgFifo<Eng> arg_fifo()
    {
        return {};
    }

    /** @brief Return the `Dest` unpack route view executing on @ref Unpacker0. */
    static constexpr DestRoute to_dest()
    {
        static_assert(Eng == Engine::Unpacker0, "Unpack to_dest() is only supported on Unpacker0");
        return {};
    }

    /** @brief Return the sparse-matmul `SrcB` metadata route view executing on @ref Unpacker0. */
    static constexpr MetadataRoute to_metadata()
    {
        static_assert(Eng == Engine::Unpacker0, "Unpack to_metadata() is only supported on Unpacker0");
        return {};
    }

    /** @brief Encode unpack instructions for @p Eng without issuing them (for MOP or replay use). */
    class Operations : public Base::Operations
    {
    public:
        /**
         * @brief Encode an unpack-pipeline source bank clear (`UNPACR_NOP`, `ClearSrc` mode).
         *
         * Available on `Unpacker0` (`SrcA`) and `Unpacker1` (`SrcB`) only. Queues in unpacker order
         * behind earlier transfers on the same engine, updates implied format from `OutDataFormat`,
         * and optionally sets data-valid and flips bank on completion.
         */
        template <DataValid DV, ClearValue Val = ClearValue::Zero, BankScope Banks = BankScope::Current, BankWait Wait = BankWait::FpuBank>
        constexpr hal::Operation clear() const
        {
            static_assert(Eng == Engine::Unpacker0 || Eng == Engine::Unpacker1, "UNPACR_NOP only supports Unpacker0 and Unpacker1");
            static_assert(detail::is_valid(DV), "UNPACR_NOP DataValid must be Keep or Set");
            static_assert(detail::is_valid(Val), "UNPACR_NOP ClearValue must be Zero or NegativeInfinity");
            static_assert(detail::is_valid(Banks), "UNPACR_NOP BankScope must be Current or All");
            static_assert(detail::is_valid(Wait), "UNPACR_NOP BankWait must be FpuBank or UnpackerBank");

            return hal::detail::make_operation(TT_OP_UNPACR_NOP(
                hal::to_underlying(Eng),
                hal::to_underlying(DV),
                hal::to_underlying(Wait),
                hal::to_underlying(Banks),
                hal::to_underlying(Val),
                hal::to_underlying(detail::NopMode::ClearSrc)));
        }

        /**
         * @brief Encode an unpack-pipeline data-valid handoff (`UNPACR_NOP`, `SetDataValid` mode).
         *
         * Available on `Unpacker0` (`SrcA`) and `Unpacker1` (`SrcB`) only. Waits on @p Wait, sets
         * data-valid, and latches the configured `OutDataFormat` without writing source register datums.
         */
        template <BankWait Wait = BankWait::FpuBank>
        constexpr hal::Operation set_dvalid() const
        {
            static_assert(Eng == Engine::Unpacker0 || Eng == Engine::Unpacker1, "UNPACR_NOP only supports Unpacker0 and Unpacker1");
            static_assert(detail::is_valid(Wait), "UNPACR_NOP BankWait must be FpuBank or UnpackerBank");
            return hal::detail::make_operation(TT_OP_UNPACR_NOP(
                hal::to_underlying(Eng),
                0u /*Set_Dvalid: implicitly asserted by SetDataValid mode*/,
                hal::to_underlying(Wait),
                0u /*Bank_Clr_Ctrl*/,
                0u /*Src_ClrVal_Ctrl*/,
                hal::to_underlying(detail::NopMode::SetDataValid)));
        }
    };

    /** @brief Return an encoding view for @p Eng. */
    constexpr Operations operation() const
    {
        return {};
    }

    /** @brief Issue an immediate unpack-pipeline source clear (`UNPACR_NOP`, `Unpacker0` and `Unpacker1` only). */
    template <DataValid DV, ClearValue Val = ClearValue::Zero, BankScope Banks = BankScope::Current, BankWait Wait = BankWait::FpuBank>
    inline __attribute__((always_inline)) void clear() const
    {
        hal::detail::run_immediate<Operations {}.template clear<DV, Val, Banks, Wait>()>();
    }

    /** @brief Issue an immediate unpack-pipeline data-valid handoff (`UNPACR_NOP`, `Unpacker0` and `Unpacker1` only). */
    template <BankWait Wait = BankWait::FpuBank>
    inline __attribute__((always_inline)) void set_dvalid() const
    {
        hal::detail::run_immediate<Operations {}.template set_dvalid<Wait>()>();
    }
};

/** @brief Generic accessor for unpacker handle @p Eng (for templated callers). */
template <Engine Eng>
inline constexpr UnpackerHandle<Eng> unpacker {};

/** @brief Unpacker 0 handle (defaults to SrcA; also exposes `.to_dest()` and `.to_metadata()`). */
inline constexpr UnpackerHandle<Engine::Unpacker0> Unpacker0 {};

/** @brief Unpacker 1 handle (SrcB). */
inline constexpr UnpackerHandle<Engine::Unpacker1> Unpacker1 {};

/** @brief Unpacker 2 handle (SrcS). */
inline constexpr UnpackerHandle<Engine::Unpacker2> Unpacker2 {};

} // namespace hal::unpack
