// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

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
    std::uint32_t src_tile = 0u; ///< Source L1 tile offset / post-increment (`0..255`; `0..31` on metadata and row broadcasts).
    std::uint32_t dst_tile = 0u; ///< Destination register tile offset / post-increment (`0..511`; `0..3` on metadata and row broadcasts).
};

/** @brief Compile-time face offsets / post-increments for `face` / `face_inc`. */
struct FaceConfig
{
    DataValid dvalid                = DataValid::Keep;
    std::uint32_t src_face          = 0u; ///< Source face offset / post-increment (`0..3`).
    std::uint32_t dst_face          = 0u; ///< Destination face offset / post-increment (`0..3`).
    hal::tdma::L1TileStep src_step  = hal::tdma::L1TileStep::Step0;
    hal::tdma::RegTileStep dst_step = hal::tdma::RegTileStep::Step0;
};

/** @brief Compile-time row and face offsets / post-increments for `row` / `row_inc`. */
struct RowConfig
{
    DataValid dvalid                = DataValid::Keep;
    std::uint32_t src_row           = 0u; ///< Source row offset / post-increment (`0..15`).
    std::uint32_t dst_row           = 0u; ///< Destination row offset / post-increment (`0..15`).
    std::uint32_t src_face          = 0u; ///< Source face offset / post-increment (`0..3`).
    std::uint32_t dst_face          = 0u; ///< Destination face offset / post-increment (`0..3`).
    hal::tdma::L1TileStep src_step  = hal::tdma::L1TileStep::Step0;
    hal::tdma::RegTileStep dst_step = hal::tdma::RegTileStep::Step0;
};

/** @brief Programmed fields for `stride`; see @ref Stride for live offsets. */
struct StrideConfig
{
    DataValid dvalid          = DataValid::Keep;
    std::uint32_t row_mask    = 0u; ///< Index into `UnpackStrideRowMask` (`0..7`).
    std::uint32_t dst_row_inc = 0u; ///< Advance by `1..15` rows, or reset with `0`.
};

/** @brief Programmed fields for `stride_inc`; see @ref StrideInc for live offsets. */
struct StrideIncConfig
{
    DataValid dvalid                    = DataValid::Keep;
    std::uint32_t row_mask              = 0u; ///< Index into `UnpackStrideRowMask` (`0..7`).
    hal::tdma::StrideTileStep tile_step = hal::tdma::StrideTileStep::Step1;
    std::uint32_t dst_row_inc           = 0u; ///< Advance by `1..15` rows, or reset with `0`.
};

/** @brief Programmed fields for `tilize`. */
struct TilizeConfig
{
    DataValid dvalid               = DataValid::Keep;
    hal::tdma::ZCounterReset reset = hal::tdma::ZCounterReset::None; ///< Z-counter reset mask applied after the transfer.
    std::uint32_t src_z_inc        = 0u;                             ///< Source Z-counter post-increment (`0..3`).
    std::uint32_t dst_z_inc        = 0u;                             ///< Destination Z-counter post-increment (`0..3`).
};

/** @brief Live L1 offsets for `stride`. */
struct Stride
{
    std::uint32_t l1_row  = 0u; ///< Starting 16-datum L1 row (`0..63`).
    std::uint32_t l1_tile = 0u; ///< Source tile offset (`0..7`).
};

/** @brief Live L1 row for `stride_inc`. */
struct StrideInc
{
    std::uint32_t l1_row = 0u; ///< Starting 16-datum L1 row (`0..63`).
};

/** @brief Programmed source row for `row_broadcast` and `row_broadcast_inc`. */
struct BroadcastRow
{
    std::uint32_t src_face = 0u; ///< Source face containing the broadcast row (`0..3`).
    std::uint32_t src_row  = 0u; ///< Source row within @ref src_face (`0..15`).
};

/** @brief Broadcast a programmed source row with live tile offsets. */
struct RowBroadcastConfig
{
    DataValid dvalid = DataValid::Keep;
    BroadcastRow source {};
};

/** @brief Broadcast a programmed source row and post-increment the tile counters. */
struct RowBroadcastIncConfig
{
    DataValid dvalid = DataValid::Keep;
    BroadcastRow source {};
    Tile inc {};
};

/** @brief Programmed fields for a source-bank `clear`. */
struct ClearConfig
{
    DataValid dvalid = DataValid::Keep;
    ClearValue value = ClearValue::Zero;
    BankScope banks  = BankScope::Current;
    BankWait wait    = BankWait::FpuBank;
};

/**
 * @brief Direct operands for `rv_unpack<DV, Config>` (see @ref hal::tdma::RvConfig).
 *
 * @note `RV_UNPACR` cannot be recorded in `REPLAY` or `MOP` buffers.
 */
struct RvTile
{
    std::uint32_t l1_addr_16b = 0u; ///< 16B L1 tile address.
    std::uint32_t dst_row     = 0u; ///< Destination start row in 16-datum units (`0..1023`).
};

/** @brief `rv_unpack_inc` indexes the L1 base and destination via TDMA counters. */
struct RvTileInc
{
    std::uint32_t l1_addr_16b              = 0u;
    static constexpr std::uint32_t dst_row = 0u;
};

/**
 * @brief Direct operands for `rv_tilize<DV, Config>` (`Unpacker0`/`Unpacker1` only, `Tile32x32`).
 *
 * @note @ref l1_row_offset and @ref tilize_stride are in 16-datum row units (not 16-byte L1 lines).
 * @note `RV_UNPACR` cannot be recorded in `REPLAY` or `MOP` buffers.
 */
struct RvTilize
{
    std::uint32_t l1_base_addr_16b = 0u; ///< 16B L1 buffer base address (`<= hal::tdma::RV_L1_ADDR_16B_MAX`).
    std::uint32_t l1_row_offset    = 0u; ///< Starting L1 row offset from base in 16-datum units (`<= hal::tdma::RV_L1_ROW_OFFSET_MAX`).
    std::uint32_t dst_row          = 0u; ///< Destination start row in 16-datum units (`0..1023`).
    std::uint32_t tilize_stride    = 0u; ///< Physical row stride of the bound L1 buffer in 16-datum units (`0..65535`).
};

/** @brief `rv_tilize_inc` takes its destination from the counter; the L1 row offset and physical stride remain live. */
struct RvTilizeInc
{
    std::uint32_t l1_base_addr_16b         = 0u;
    std::uint32_t l1_row_offset            = 0u;
    std::uint32_t tilize_stride            = 0u;
    static constexpr std::uint32_t dst_row = 0u;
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

template <Route R, auto Config, std::uint32_t Id, typename Params>
inline constexpr __attribute__((always_inline)) hal::Operation encode_stride(hal::tdma::BufferDescriptorSlot<Id>, const Params params)
{
    constexpr bool increment = std::is_same_v<Params, StrideInc>;
    static_assert(is_valid(Config.dvalid), "Unpack DataValid must be Keep or Set");
    static_assert(Config.row_mask <= STRIDE_ROW_MASK_REG_MAX, "UNPACR STRIDE row_mask must be in [0, 7]");
    static_assert(Config.dst_row_inc <= STRIDE_DST_ROW_INC_MAX, "UNPACR STRIDE dst_row_inc must be in [0, 15]");
    hal::detail::require(params.l1_row <= hal::tdma::STRIDE_L1_ROW_MAX, "UNPACR STRIDE l1_row must be in [0, 63]");

    std::uint32_t tile = 0u;
    if constexpr (increment)
    {
        static_assert(hal::tdma::detail::is_valid(Config.tile_step), "UNPACR STRIDE tile_step must be a valid hal::tdma::StrideTileStep");
        tile = hal::to_underlying(Config.tile_step);
    }
    else
    {
        hal::detail::require(params.l1_tile <= hal::tdma::STRIDE_L1_TILE_MAX, "UNPACR STRIDE l1_tile must be in [0, 7]");
        tile = params.l1_tile;
    }
    constexpr std::uint32_t dv_bits  = hal::to_underlying(Config.dvalid);
    constexpr std::uint32_t tile_inc = increment ? 1u : 0u;

    if constexpr (R == Route::SrcA)
    {
        return hal::detail::make_operation(TT_OP_UNPACR0_STRIDE(Config.dst_row_inc, tile, tile_inc, Config.row_mask, params.l1_row, Id, dv_bits));
    }
    else if constexpr (R == Route::SrcB)
    {
        return hal::detail::make_operation(TT_OP_UNPACR1_STRIDE(Config.dst_row_inc, tile, tile_inc, Config.row_mask, params.l1_row, Id, dv_bits));
    }
    else if constexpr (R == Route::SrcS)
    {
        return hal::detail::make_operation(TT_OP_UNPACR2_STRIDE(Config.dst_row_inc, tile, tile_inc, Config.row_mask, params.l1_row, Id, dv_bits));
    }
    else
    {
        return hal::detail::make_operation(TT_OP_UNPACR_DEST_STRIDE(Config.dst_row_inc, tile, tile_inc, Config.row_mask, params.l1_row, Id, dv_bits));
    }
}

template <BroadcastRow Source>
constexpr std::uint32_t broadcast_index()
{
    static_assert(Source.src_face <= hal::tdma::FACE_IDX_MAX, "UNPACR_TILE_MISC src_face must be in [0, 3]");
    static_assert(Source.src_row <= hal::tdma::ROW_IDX_MAX, "UNPACR_TILE_MISC src_row must be in [0, 15]");
    return (Source.src_row << 2u) | Source.src_face;
}

template <DataValid DV, std::uint32_t UnpackType, std::uint32_t RowIndex, std::uint32_t Id>
inline constexpr __attribute__((always_inline)) hal::Operation encode_tile_misc(hal::tdma::BufferDescriptorSlot<Id>, const Tile params)
{
    static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
    hal::detail::require(params.src_tile <= MISC_SRC_TILE_MAX, "UNPACR_TILE_MISC src_tile must fit in 5 bits (<= 31)");
    hal::detail::require(params.dst_tile <= MISC_DST_TILE_MAX, "UNPACR_TILE_MISC dst_tile must fit in 2 bits (<= 3)");
    return hal::detail::make_operation(TT_OP_UNPACR_TILE_MISC(UnpackType, RowIndex, 0u, params.dst_tile, params.src_tile, Id, hal::to_underlying(DV)));
}

template <DataValid DV, std::uint32_t UnpackType, std::uint32_t RowIndex, Tile Inc, std::uint32_t Id>
constexpr hal::Operation encode_tile_misc_inc(hal::tdma::BufferDescriptorSlot<Id>)
{
    static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
    static_assert(Inc.src_tile <= MISC_SRC_TILE_MAX, "UNPACR_TILE_MISC src_tile increment must fit in 5 bits (<= 31)");
    static_assert(Inc.dst_tile <= MISC_DST_TILE_MAX, "UNPACR_TILE_MISC dst_tile increment must fit in 2 bits (<= 3)");
    return hal::detail::make_operation(TT_OP_UNPACR_TILE_MISC(UnpackType, RowIndex, 1u, Inc.dst_tile, Inc.src_tile, Id, hal::to_underlying(DV)));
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

template <Route R, DataValid DV, hal::tdma::RvConfig Config, bool Tilize, bool Increment>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_common(
    const std::uint32_t l1_base_addr_16b, const std::uint32_t l1_addr_or_row_offset, const std::uint32_t dst_row, const std::uint32_t tilize_stride)
{
    static_assert(R <= Route::Dest, "RV_UNPACR route must be SrcA, SrcB, SrcS, or Dest");
    static_assert(is_valid(DV), "RV_UNPACR DataValid must be Keep or Set");
    static_assert(!Tilize || R != Route::SrcS, "RV_UNPACR tilize does not support Unpacker2 (SrcS)");
    static_assert(
        is_valid_unpack_conversion(R, Config.src_format, Config.dst_format),
        "RV_UNPACR (src_format, dst_format) pair is not a legal Quasar unpacker conversion for this route");
    static_assert(
        Config.tile_size != hal::tdma::TileSize::Face1x16 || !is_2x_format(Config.dst_format), "RV_UNPACR 2x output formats cannot use TileSize::Face1x16");

    return hal::tdma::detail::encode_rv_words<hal::tdma::detail::RvDirection::Unpack, Config, Tilize, Increment, hal::to_underlying(DV), hal::to_underlying(R)>(
        l1_base_addr_16b, l1_addr_or_row_offset, dst_row, tilize_stride);
}

template <Route R, DataValid DV, hal::tdma::RvConfig Config, bool Increment>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_tile(const std::conditional_t<Increment, RvTileInc, RvTile> transfer)
{
    return encode_rv_common<R, DV, Config, false, Increment>(
        Increment ? transfer.l1_addr_16b : 0u, Increment ? 0u : transfer.l1_addr_16b, transfer.dst_row, 0u);
}

template <Route R, DataValid DV, hal::tdma::RvConfig Config, bool Increment>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_tilize(const std::conditional_t<Increment, RvTilizeInc, RvTilize> transfer)
{
    return encode_rv_common<R, DV, Config, true, Increment>(transfer.l1_base_addr_16b, transfer.l1_row_offset, transfer.dst_row, transfer.tilize_stride);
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
        template <DataValid DV, std::uint32_t Id>
        constexpr __attribute__((always_inline)) hal::Operation tile(hal::tdma::BufferDescriptorSlot<Id>, const Tile params = {}) const
        {
            static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
            hal::detail::require(params.src_tile <= hal::tdma::L1_TILE_IDX_MAX, "UNPACR TILE src_tile must fit in 8 bits (<= 255)");
            hal::detail::require(params.dst_tile <= hal::tdma::REG_TILE_IDX_MAX, "UNPACR TILE dst_tile must fit in 9 bits (<= 511)");

            constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

            if constexpr (R == Route::SrcA)
            {
                return hal::detail::make_operation(TT_OP_UNPACR0_TILE(params.dst_tile, params.src_tile, Id, dv_bits));
            }
            else if constexpr (R == Route::SrcB)
            {
                return hal::detail::make_operation(TT_OP_UNPACR1_TILE(params.dst_tile, params.src_tile, Id, dv_bits));
            }
            else if constexpr (R == Route::SrcS)
            {
                return hal::detail::make_operation(TT_OP_UNPACR2_TILE(params.dst_tile, params.src_tile, Id, dv_bits));
            }
            else
            {
                return hal::detail::make_operation(TT_OP_UNPACR_DEST_TILE(params.dst_tile, params.src_tile, Id, dv_bits));
            }
        }

        /** @brief Encode an incrementing-index tile transfer (`UNPACR{0,1,2,_DEST}_TILE_INC`). */
        template <DataValid DV, Tile Inc = Tile {}, std::uint32_t Id>
        constexpr hal::Operation tile_inc(hal::tdma::BufferDescriptorSlot<Id>) const
        {
            static_assert(is_valid(DV), "Unpack DataValid must be Keep or Set");
            static_assert(Inc.src_tile <= hal::tdma::L1_TILE_IDX_MAX, "UNPACR TILE src_tile increment must fit in 8 bits (<= 255)");
            static_assert(Inc.dst_tile <= hal::tdma::REG_TILE_IDX_MAX, "UNPACR TILE dst_tile increment must fit in 9 bits (<= 511)");

            constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

            if constexpr (R == Route::SrcA)
            {
                return hal::detail::make_operation(TT_OP_UNPACR0_TILE_INC(Inc.dst_tile, Inc.src_tile, Id, dv_bits));
            }
            else if constexpr (R == Route::SrcB)
            {
                return hal::detail::make_operation(TT_OP_UNPACR1_TILE_INC(Inc.dst_tile, Inc.src_tile, Id, dv_bits));
            }
            else if constexpr (R == Route::SrcS)
            {
                return hal::detail::make_operation(TT_OP_UNPACR2_TILE_INC(Inc.dst_tile, Inc.src_tile, Id, dv_bits));
            }
            else
            {
                return hal::detail::make_operation(TT_OP_UNPACR_DEST_TILE_INC(Inc.dst_tile, Inc.src_tile, Id, dv_bits));
            }
        }

        /** @brief Encode a non-incrementing face transfer (`UNPACR{0,1,2,_DEST}_FACE`). */
        template <FaceConfig Config, std::uint32_t Id>
        constexpr hal::Operation face(hal::tdma::BufferDescriptorSlot<Id>) const
        {
            static_assert(is_valid(Config.dvalid), "Unpack DataValid must be Keep or Set");
            static_assert(Config.src_face <= hal::tdma::FACE_IDX_MAX, "UNPACR FACE src_face must be in [0, 3]");
            static_assert(Config.dst_face <= hal::tdma::FACE_IDX_MAX, "UNPACR FACE dst_face must be in [0, 3]");
            static_assert(hal::tdma::detail::is_valid(Config.src_step), "UNPACR FACE src_step must be a valid hal::tdma::L1TileStep");
            static_assert(hal::tdma::detail::is_valid(Config.dst_step), "UNPACR FACE dst_step must be a valid hal::tdma::RegTileStep");

            constexpr std::uint32_t src_step = hal::to_underlying(Config.src_step);
            constexpr std::uint32_t dst_step = hal::to_underlying(Config.dst_step);
            constexpr std::uint32_t dv_bits  = hal::to_underlying(Config.dvalid);

            if constexpr (R == Route::SrcA)
            {
                return hal::detail::make_operation(TT_OP_UNPACR0_FACE(Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else if constexpr (R == Route::SrcB)
            {
                return hal::detail::make_operation(TT_OP_UNPACR1_FACE(Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else if constexpr (R == Route::SrcS)
            {
                return hal::detail::make_operation(TT_OP_UNPACR2_FACE(Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else
            {
                return hal::detail::make_operation(TT_OP_UNPACR_DEST_FACE(Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
        }

        /** @brief Encode an incrementing-index face transfer (`UNPACR{0,1,2,_DEST}_FACE_INC`). */
        template <FaceConfig Config, std::uint32_t Id>
        constexpr hal::Operation face_inc(hal::tdma::BufferDescriptorSlot<Id>) const
        {
            static_assert(is_valid(Config.dvalid), "Unpack DataValid must be Keep or Set");
            static_assert(Config.src_face <= hal::tdma::FACE_IDX_MAX, "UNPACR FACE src_face increment must be in [0, 3]");
            static_assert(Config.dst_face <= hal::tdma::FACE_IDX_MAX, "UNPACR FACE dst_face increment must be in [0, 3]");
            static_assert(hal::tdma::detail::is_valid(Config.src_step), "UNPACR FACE src_step must be a valid hal::tdma::L1TileStep");
            static_assert(hal::tdma::detail::is_valid(Config.dst_step), "UNPACR FACE dst_step must be a valid hal::tdma::RegTileStep");

            constexpr std::uint32_t src_step = hal::to_underlying(Config.src_step);
            constexpr std::uint32_t dst_step = hal::to_underlying(Config.dst_step);
            constexpr std::uint32_t dv_bits  = hal::to_underlying(Config.dvalid);

            if constexpr (R == Route::SrcA)
            {
                return hal::detail::make_operation(TT_OP_UNPACR0_FACE_INC(Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else if constexpr (R == Route::SrcB)
            {
                return hal::detail::make_operation(TT_OP_UNPACR1_FACE_INC(Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else if constexpr (R == Route::SrcS)
            {
                return hal::detail::make_operation(TT_OP_UNPACR2_FACE_INC(Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else
            {
                return hal::detail::make_operation(TT_OP_UNPACR_DEST_FACE_INC(Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
        }

        /** @brief Encode a non-incrementing 16-datum row transfer (`UNPACR{0,1,2,_DEST}_ROW`). */
        template <RowConfig Config, std::uint32_t Id>
        constexpr hal::Operation row(hal::tdma::BufferDescriptorSlot<Id>) const
        {
            static_assert(is_valid(Config.dvalid), "Unpack DataValid must be Keep or Set");
            static_assert(Config.src_row <= hal::tdma::ROW_IDX_MAX, "UNPACR ROW src_row must be in [0, 15]");
            static_assert(Config.dst_row <= hal::tdma::ROW_IDX_MAX, "UNPACR ROW dst_row must be in [0, 15]");
            static_assert(Config.src_face <= hal::tdma::FACE_IDX_MAX, "UNPACR ROW src_face must be in [0, 3]");
            static_assert(Config.dst_face <= hal::tdma::FACE_IDX_MAX, "UNPACR ROW dst_face must be in [0, 3]");
            static_assert(hal::tdma::detail::is_valid(Config.src_step), "UNPACR ROW src_step must be a valid hal::tdma::L1TileStep");
            static_assert(hal::tdma::detail::is_valid(Config.dst_step), "UNPACR ROW dst_step must be a valid hal::tdma::RegTileStep");

            constexpr std::uint32_t src_step = hal::to_underlying(Config.src_step);
            constexpr std::uint32_t dst_step = hal::to_underlying(Config.dst_step);
            constexpr std::uint32_t dv_bits  = hal::to_underlying(Config.dvalid);

            if constexpr (R == Route::SrcA)
            {
                return hal::detail::make_operation(
                    TT_OP_UNPACR0_ROW(Config.dst_row, Config.src_row, Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else if constexpr (R == Route::SrcB)
            {
                return hal::detail::make_operation(
                    TT_OP_UNPACR1_ROW(Config.dst_row, Config.src_row, Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else if constexpr (R == Route::SrcS)
            {
                return hal::detail::make_operation(
                    TT_OP_UNPACR2_ROW(Config.dst_row, Config.src_row, Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else
            {
                return hal::detail::make_operation(
                    TT_OP_UNPACR_DEST_ROW(Config.dst_row, Config.src_row, Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
        }

        /** @brief Encode an incrementing-index 16-datum row transfer (`UNPACR{0,1,2,_DEST}_ROW_INC`). */
        template <RowConfig Config, std::uint32_t Id>
        constexpr hal::Operation row_inc(hal::tdma::BufferDescriptorSlot<Id>) const
        {
            static_assert(is_valid(Config.dvalid), "Unpack DataValid must be Keep or Set");
            static_assert(Config.src_row <= hal::tdma::ROW_IDX_MAX, "UNPACR ROW src_row increment must be in [0, 15]");
            static_assert(Config.dst_row <= hal::tdma::ROW_IDX_MAX, "UNPACR ROW dst_row increment must be in [0, 15]");
            static_assert(Config.src_face <= hal::tdma::FACE_IDX_MAX, "UNPACR ROW src_face increment must be in [0, 3]");
            static_assert(Config.dst_face <= hal::tdma::FACE_IDX_MAX, "UNPACR ROW dst_face increment must be in [0, 3]");
            static_assert(hal::tdma::detail::is_valid(Config.src_step), "UNPACR ROW src_step must be a valid hal::tdma::L1TileStep");
            static_assert(hal::tdma::detail::is_valid(Config.dst_step), "UNPACR ROW dst_step must be a valid hal::tdma::RegTileStep");

            constexpr std::uint32_t src_step = hal::to_underlying(Config.src_step);
            constexpr std::uint32_t dst_step = hal::to_underlying(Config.dst_step);
            constexpr std::uint32_t dv_bits  = hal::to_underlying(Config.dvalid);

            if constexpr (R == Route::SrcA)
            {
                return hal::detail::make_operation(
                    TT_OP_UNPACR0_ROW_INC(Config.dst_row, Config.src_row, Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else if constexpr (R == Route::SrcB)
            {
                return hal::detail::make_operation(
                    TT_OP_UNPACR1_ROW_INC(Config.dst_row, Config.src_row, Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else if constexpr (R == Route::SrcS)
            {
                return hal::detail::make_operation(
                    TT_OP_UNPACR2_ROW_INC(Config.dst_row, Config.src_row, Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else
            {
                return hal::detail::make_operation(
                    TT_OP_UNPACR_DEST_ROW_INC(Config.dst_row, Config.src_row, Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
        }

        /**
         * @brief Encode a non-incrementing-tile strided transfer (`UNPACR{0,1,2,_DEST}_STRIDE`, `Tile_Idx_Inc = 0`).
         * @note Does not consume `ArgFifo`; disables Y/Z wraparound (tile counters still wrap at `WrapTileDim` when non-zero).
         */
        template <StrideConfig Config, std::uint32_t Id>
        constexpr __attribute__((always_inline)) hal::Operation stride(hal::tdma::BufferDescriptorSlot<Id> bd, const Stride params = {}) const
        {
            return encode_stride<R, Config>(bd, params);
        }

        /** @brief Encode an incrementing-tile strided transfer (`UNPACR{0,1,2,_DEST}_STRIDE`, `Tile_Idx_Inc = 1`; see @ref stride). */
        template <StrideIncConfig Config, std::uint32_t Id>
        constexpr __attribute__((always_inline)) hal::Operation stride_inc(hal::tdma::BufferDescriptorSlot<Id> bd, const StrideInc params = {}) const
        {
            return encode_stride<R, Config>(bd, params);
        }

        /**
         * @brief Encode a multi-cycle hardware tilize transfer (`UNPACR_TILIZE`).
         *
         * Available on `Unpacker0` (`SrcA` / `.to_dest()`) and `Unpacker1` (`SrcB`) only (`Unpacker2` / `SrcS` is reserved).
         * @note Requires slot @p Id to be configured with `hal::tdma::TileSize::Tile32x32`; disables face/row (Y/Z) counter wraparound.
         */
        template <TilizeConfig Config, std::uint32_t Id>
        constexpr hal::Operation tilize(hal::tdma::BufferDescriptorSlot<Id>) const
        {
            static_assert(R != Route::SrcS, "UNPACR_TILIZE does not support Unpacker2 (SrcS)");
            static_assert(is_valid(Config.dvalid), "UNPACR_TILIZE DataValid must be Keep or Set");
            static_assert(hal::tdma::detail::is_valid(Config.reset), "UNPACR_TILIZE ZCounterReset must be None, SrcZ, DstZ, or Both");
            static_assert(Config.src_z_inc <= hal::tdma::Z_INC_MAX, "UNPACR_TILIZE src_z_inc must be in [0, 3]");
            static_assert(Config.dst_z_inc <= hal::tdma::Z_INC_MAX, "UNPACR_TILIZE dst_z_inc must be in [0, 3]");

            return hal::detail::make_operation(TT_OP_UNPACR_TILIZE(
                0u /*Reserved*/,
                hal::to_underlying(Config.reset),
                Config.dst_z_inc,
                Config.src_z_inc,
                hal::to_underlying(R),
                Id,
                hal::to_underlying(Config.dvalid)));
        }

        /** @brief Encode a non-incrementing row broadcast (`UNPACR_TILE_MISC`, modes 3..6). */
        template <RowBroadcastConfig Config, std::uint32_t Id>
        constexpr __attribute__((always_inline)) hal::Operation row_broadcast(hal::tdma::BufferDescriptorSlot<Id> bd, const Tile params = {}) const
        {
            return encode_tile_misc<Config.dvalid, MISC_TYPE_BCAST_BASE + hal::to_underlying(R), broadcast_index<Config.source>()>(bd, params);
        }

        /** @brief Encode an incrementing-index row broadcast (`UNPACR_TILE_MISC`, modes 3..6). */
        template <RowBroadcastIncConfig Config, std::uint32_t Id>
        constexpr hal::Operation row_broadcast_inc(hal::tdma::BufferDescriptorSlot<Id> bd) const
        {
            return encode_tile_misc_inc<Config.dvalid, MISC_TYPE_BCAST_BASE + hal::to_underlying(R), broadcast_index<Config.source>(), Config.inc>(bd);
        }
    };

    /** @brief Return an encoding view for this route. */
    constexpr Operations operation() const
    {
        return {};
    }

    /** @brief Issue a non-incrementing tile transfer (`UNPACR{0,1,2,_DEST}_TILE`). */
    template <DataValid DV, std::uint32_t Id>
    inline __attribute__((always_inline)) void tile(hal::tdma::BufferDescriptorSlot<Id> bd, const Tile params = {}) const
    {
        hal::run(Operations {}.template tile<DV>(bd, params));
    }

    /** @brief Issue an incrementing-index tile transfer (`UNPACR{0,1,2,_DEST}_TILE_INC`). */
    template <DataValid DV, Tile Inc = Tile {}, std::uint32_t Id>
    inline __attribute__((always_inline)) void tile_inc(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template tile_inc<DV, Inc>(bd)>();
    }

    /** @brief Issue a non-incrementing face transfer (`UNPACR{0,1,2,_DEST}_FACE`). */
    template <FaceConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void face(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template face<Config>(bd)>();
    }

    /** @brief Issue an incrementing-index face transfer (`UNPACR{0,1,2,_DEST}_FACE_INC`). */
    template <FaceConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void face_inc(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template face_inc<Config>(bd)>();
    }

    /** @brief Issue a non-incrementing 16-datum row transfer (`UNPACR{0,1,2,_DEST}_ROW`). */
    template <RowConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void row(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template row<Config>(bd)>();
    }

    /** @brief Issue an incrementing-index 16-datum row transfer (`UNPACR{0,1,2,_DEST}_ROW_INC`). */
    template <RowConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void row_inc(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template row_inc<Config>(bd)>();
    }

    /** @brief Issue a non-incrementing-tile strided transfer (`UNPACR{0,1,2,_DEST}_STRIDE`, `Tile_Idx_Inc = 0`). */
    template <StrideConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void stride(hal::tdma::BufferDescriptorSlot<Id> bd, const Stride params = {}) const
    {
        hal::run(Operations {}.template stride<Config>(bd, params));
    }

    /** @brief Issue an incrementing-tile strided transfer (`UNPACR{0,1,2,_DEST}_STRIDE`, `Tile_Idx_Inc = 1`). */
    template <StrideIncConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void stride_inc(hal::tdma::BufferDescriptorSlot<Id> bd, const StrideInc params = {}) const
    {
        hal::run(Operations {}.template stride_inc<Config>(bd, params));
    }

    /** @brief Issue a multi-cycle hardware tilize transfer (`UNPACR_TILIZE`; `Unpacker0` / `.to_dest()` / `Unpacker1` only). */
    template <TilizeConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void tilize(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template tilize<Config>(bd)>();
    }

    /** @brief Issue a non-incrementing row broadcast (`UNPACR_TILE_MISC`, modes 3..6). */
    template <RowBroadcastConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void row_broadcast(hal::tdma::BufferDescriptorSlot<Id> bd, const Tile params = {}) const
    {
        hal::run(Operations {}.template row_broadcast<Config>(bd, params));
    }

    /** @brief Issue an incrementing-index row broadcast (`UNPACR_TILE_MISC`, modes 3..6). */
    template <RowBroadcastIncConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void row_broadcast_inc(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template row_broadcast_inc<Config>(bd)>();
    }

    /** @brief Issue direct whole-tile `RV_UNPACR` (`ttrv_unpacr`; see @ref RvTile). */
    template <DataValid DV, hal::tdma::RvConfig Config>
    inline __attribute__((always_inline)) void rv_unpack(const RvTile transfer) const
    {
        const RvWords words = encode_rv_tile<R, DV, Config, false>(transfer);
        asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /** @brief Issue counter-indexed whole-tile `RV_UNPACR` (`ttrv_unpacr`; see @ref RvTileInc). */
    template <DataValid DV, hal::tdma::RvConfig Config>
    inline __attribute__((always_inline)) void rv_unpack_inc(const RvTileInc transfer) const
    {
        const RvWords words = encode_rv_tile<R, DV, Config, true>(transfer);
        asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /** @brief Issue direct-destination tilize `RV_UNPACR` (`ttrv_unpacr`, `Unpacker0`/`Unpacker1` only; see @ref RvTilize). */
    template <DataValid DV, hal::tdma::RvConfig Config>
    inline __attribute__((always_inline)) void rv_tilize(const RvTilize transfer) const
    {
        const RvWords words = encode_rv_tilize<R, DV, Config, false>(transfer);
        asm volatile("ttrv_unpacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /** @brief Issue counter-indexed tilize `RV_UNPACR` (`ttrv_unpacr`, `Unpacker0`/`Unpacker1` only; see @ref RvTilizeInc). */
    template <DataValid DV, hal::tdma::RvConfig Config>
    inline __attribute__((always_inline)) void rv_tilize_inc(const RvTilizeInc transfer) const
    {
        const RvWords words = encode_rv_tilize<R, DV, Config, true>(transfer);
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
        template <DataValid DV, std::uint32_t Id>
        constexpr __attribute__((always_inline)) hal::Operation tile(hal::tdma::BufferDescriptorSlot<Id> bd, const Tile params = {}) const
        {
            return detail::encode_tile_misc<DV, detail::MISC_TYPE_METADATA, 0u>(bd, params);
        }

        /** @brief Encode an incrementing-index metadata tile unpack (`UNPACR_TILE_MISC`, mode 0). */
        template <DataValid DV, Tile Inc = Tile {}, std::uint32_t Id>
        constexpr hal::Operation tile_inc(hal::tdma::BufferDescriptorSlot<Id> bd) const
        {
            return detail::encode_tile_misc_inc<DV, detail::MISC_TYPE_METADATA, 0u, Inc>(bd);
        }
    };

    /** @brief Return an encoding view for metadata unpack. */
    constexpr Operations operation() const
    {
        return {};
    }

    /** @brief Issue a non-incrementing metadata tile unpack (`UNPACR_TILE_MISC`, mode 0). */
    template <DataValid DV, std::uint32_t Id>
    inline __attribute__((always_inline)) void tile(hal::tdma::BufferDescriptorSlot<Id> bd, const Tile params = {}) const
    {
        hal::run(Operations {}.template tile<DV>(bd, params));
    }

    /** @brief Issue an incrementing-index metadata tile unpack (`UNPACR_TILE_MISC`, mode 0). */
    template <DataValid DV, Tile Inc = Tile {}, std::uint32_t Id>
    inline __attribute__((always_inline)) void tile_inc(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template tile_inc<DV, Inc>(bd)>();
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
 * @note Pass `hal::tdma::buffer_descriptor<Id>` to select the hardware slot. Offsets are
 *       relative to the current counters. `tile` takes live offsets; `face` and `row` take
 *       template offsets (default zero), e.g. `face<FaceConfig {.dvalid = DataValid::Keep, .src_face = 1u}>(bd)`.
 *       The `_inc` forms take post-increments as template arguments. Face and row transfers
 *       also program independent source and destination tile steps in either mode.
 *       `stride_inc` always advances the L1 tile by at least `StrideTileStep::Step1`.
 * @note When `EnableArgFifo` is set in CFG, `ArgFifo`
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
        template <ClearConfig Config>
        constexpr hal::Operation clear() const
        {
            static_assert(Eng == Engine::Unpacker0 || Eng == Engine::Unpacker1, "UNPACR_NOP only supports Unpacker0 and Unpacker1");
            static_assert(detail::is_valid(Config.dvalid), "UNPACR_NOP DataValid must be Keep or Set");
            static_assert(detail::is_valid(Config.value), "UNPACR_NOP ClearValue must be Zero or NegativeInfinity");
            static_assert(detail::is_valid(Config.banks), "UNPACR_NOP BankScope must be Current or All");
            static_assert(detail::is_valid(Config.wait), "UNPACR_NOP BankWait must be FpuBank or UnpackerBank");

            return hal::detail::make_operation(TT_OP_UNPACR_NOP(
                hal::to_underlying(Eng),
                hal::to_underlying(Config.dvalid),
                hal::to_underlying(Config.wait),
                hal::to_underlying(Config.banks),
                hal::to_underlying(Config.value),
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
    template <ClearConfig Config>
    inline __attribute__((always_inline)) void clear() const
    {
        hal::detail::run_immediate<Operations {}.template clear<Config>()>();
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
