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
#include "ckernel_ops.h"
#include "tensix_types.h"
#include "types.h"

namespace hal::pack
{

/** @brief Maximum 6-bit source row field in 4-row units for `PACR_STRIDE` (`0..63`, representing `0..252` rows). */
inline constexpr std::uint32_t STRIDE_SRC_ROW_MUL4_MAX = 0x3fu;

/** @brief Tile offsets (non-incrementing mode) or post-increments (increment mode) for `tile` / `tile_inc`. */
struct Tile
{
    std::uint32_t src_tile = 0u; ///< Source register tile offset / post-increment (`0..511`, 9-bit field).
    std::uint32_t dst_tile = 0u; ///< Destination L1 tile offset / post-increment (`0..255`, 8-bit field).
};

/** @brief Face offsets / post-increments and power-of-2 tile-offset steps for `face` / `face_inc`. */
struct Face
{
    std::uint32_t src_face              = 0u;                            ///< Source face offset / post-increment (`0..3`).
    std::uint32_t dst_face              = 0u;                            ///< Destination face offset / post-increment (`0..3`).
    hal::tdma::RegTileStep src_tile_inc = hal::tdma::RegTileStep::Step0; ///< Post-transfer register source tile-offset step (`{0, 1, 2, 4}`).
    hal::tdma::L1TileStep dst_tile_inc  = hal::tdma::L1TileStep::Step0;  ///< Post-transfer L1 destination tile-offset step (`{0, 1, 2, 4, 8, 16, 32, 64}`).
};

/** @brief Row and face offsets / post-increments and power-of-2 tile-offset steps for `row` / `row_inc`. */
struct Row
{
    std::uint32_t src_row               = 0u;                            ///< Source row offset / post-increment (`0..15`).
    std::uint32_t dst_row               = 0u;                            ///< Destination row offset / post-increment (`0..15`).
    std::uint32_t src_face              = 0u;                            ///< Source face offset / post-increment (`0..3`).
    std::uint32_t dst_face              = 0u;                            ///< Destination face offset / post-increment (`0..3`).
    hal::tdma::RegTileStep src_tile_inc = hal::tdma::RegTileStep::Step0; ///< Post-transfer register source tile-offset step (`{0, 1, 2, 4}`).
    hal::tdma::L1TileStep dst_tile_inc  = hal::tdma::L1TileStep::Step0;  ///< Post-transfer L1 destination tile-offset step (`{0, 1, 2, 4, 8, 16, 32, 64}`).
};

/** @brief Runtime arguments for non-incrementing-tile `stride` (`PACR_STRIDE`, `Tile_Idx_Inc = 0`). */
struct Stride
{
    std::uint32_t l1_row       = 0u; ///< Starting 16-datum L1 row index (`0..63`).
    std::uint32_t l1_tile      = 0u; ///< Non-incrementing L1 tile offset added onto the destination tile counter (`0..7`).
    std::uint32_t src_row_mul4 = 0u; ///< Source row offset or post-increment / reset in 4-row units (`0..63`; see @ref StrideSrcRowMode).
};

/** @brief Runtime arguments for incrementing-tile `stride_inc` (`PACR_STRIDE`, `Tile_Idx_Inc = 1`). */
struct StrideInc
{
    std::uint32_t l1_row                  = 0u;                               ///< Starting 16-datum L1 row index (`0..63`).
    hal::tdma::StrideTileStep l1_tile_inc = hal::tdma::StrideTileStep::Step1; ///< Post-transfer L1 tile increment (`Step1..Step128`).
    std::uint32_t src_row_mul4            = 0u; ///< Source row offset or post-increment / reset in 4-row units (`0..63`; see @ref StrideSrcRowMode).
};

/**
 * @brief Descriptor for a whole-tile `RV_PACR` transfer (`rv_pack` / `rv_pack_inc`).
 *
 * - `rv_pack`: @ref l1_addr_16b is the direct L1 tile address; @ref src_row is explicit.
 * - `rv_pack_inc`: @ref l1_addr_16b is the L1 buffer base indexed by TDMA counters (@ref src_row must be 0).
 *
 * @note `RV_PACR` cannot be recorded in `REPLAY` or `MOP` buffers.
 */
struct RvTile
{
    std::uint32_t l1_addr_16b     = 0u;                             ///< 16B L1 tile address (`rv_pack`) or base (`rv_pack_inc`).
    std::uint32_t src_row         = 0u;                             ///< Source start row in 16-datum units (`0..1023`; 0 for `_inc`).
    DataFormat src_format         = DataFormat::Float16_b;          ///< Legal Quasar packer input format.
    DataFormat dst_format         = DataFormat::Float16_b;          ///< Legal Quasar L1 output format (pair-validated).
    hal::tdma::TileSize tile_size = hal::tdma::TileSize::Tile32x32; ///< Hardware tile dimensions.
    bool inc_src                  = false;                          ///< Post-increment source tile counter by 1.
    bool inc_dst                  = false;                          ///< Post-increment destination tile counter by 1.
};

/**
 * @brief Descriptor for an untilize `RV_PACR` transfer (`rv_untilize` / `rv_untilize_inc`, `Packer0` only, `Tile32x32`).
 *
 * - `rv_untilize`: reads from explicit @ref src_row.
 * - `rv_untilize_inc`: reads via the TDMA source counter (@ref src_row must be 0); @ref l1_row_offset remains active on top of @ref l1_base_addr_16b.
 *
 * @note @ref l1_row_offset and @ref untilize_stride are in 16-datum row units (not 16-byte L1 lines).
 * @note `RV_PACR` cannot be recorded in `REPLAY` or `MOP` buffers.
 */
struct RvUntilize
{
    std::uint32_t l1_base_addr_16b = 0u;                    ///< 16B L1 buffer base address (`<= hal::tdma::RV_L1_ADDR_16B_MAX`).
    std::uint32_t l1_row_offset    = 0u;                    ///< Starting L1 row offset from base in 16-datum units (`<= hal::tdma::RV_L1_ROW_OFFSET_MAX`).
    std::uint32_t src_row          = 0u;                    ///< Source start row in 16-datum units (`0..1023`; 0 for `_inc`).
    DataFormat src_format          = DataFormat::Float16_b; ///< Legal Quasar packer input format.
    DataFormat dst_format          = DataFormat::Float16_b; ///< Legal Quasar L1 output format (pair-validated).
    std::uint32_t untilize_stride  = 0u;                    ///< Untilize row stride in 16-datum units (`0..65535`).
    bool inc_src                   = false;                 ///< Post-increment source tile counter by 1.
    bool inc_dst                   = false;                 ///< Post-increment destination tile counter by 1.
};

namespace detail
{

using RvWords = hal::tdma::detail::RvWords;

constexpr hal::tdma::counters::Target counter_target(const Engine engine)
{
    return engine == Engine::Packer0 ? hal::tdma::counters::Target::Packer0 : hal::tdma::counters::Target::Packer1;
}

template <Engine Eng, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_tile(const hal::tdma::BufferDescriptorId bd, const Tile params)
{
    static_assert(is_valid(DV), "Pack DataValid must be Keep or Clear");
    hal::tdma::detail::validate_bd(bd);
    hal::detail::require(params.src_tile <= hal::tdma::REG_TILE_IDX_MAX, "PACR TILE src_tile must fit in 9 bits (<= 511)");
    hal::detail::require(params.dst_tile <= hal::tdma::L1_TILE_IDX_MAX, "PACR TILE dst_tile must fit in 8 bits (<= 255)");

    const std::uint32_t bd_bits     = hal::to_underlying(bd);
    constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

    if constexpr (Increment)
    {
        if constexpr (Eng == Engine::Packer0)
        {
            return hal::detail::make_operation(TT_OP_PACR0_TILE_INC(params.dst_tile, params.src_tile, bd_bits, dv_bits));
        }
        else
        {
            return hal::detail::make_operation(TT_OP_PACR1_TILE_INC(params.dst_tile, params.src_tile, bd_bits, dv_bits));
        }
    }
    else
    {
        if constexpr (Eng == Engine::Packer0)
        {
            return hal::detail::make_operation(TT_OP_PACR0_TILE(params.dst_tile, params.src_tile, bd_bits, dv_bits));
        }
        else
        {
            return hal::detail::make_operation(TT_OP_PACR1_TILE(params.dst_tile, params.src_tile, bd_bits, dv_bits));
        }
    }
}

template <Engine Eng, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_face(const hal::tdma::BufferDescriptorId bd, const Face params)
{
    static_assert(is_valid(DV), "Pack DataValid must be Keep or Clear");
    hal::tdma::detail::validate_bd(bd);
    hal::detail::require(params.src_face <= hal::tdma::FACE_IDX_MAX, "PACR FACE src_face must be in [0, 3]");
    hal::detail::require(params.dst_face <= hal::tdma::FACE_IDX_MAX, "PACR FACE dst_face must be in [0, 3]");
    hal::detail::require(hal::tdma::detail::is_valid(params.src_tile_inc), "PACR FACE src_tile_inc must be a valid hal::tdma::RegTileStep");
    hal::detail::require(hal::tdma::detail::is_valid(params.dst_tile_inc), "PACR FACE dst_tile_inc must be a valid hal::tdma::L1TileStep");

    const std::uint32_t bd_bits     = hal::to_underlying(bd);
    const std::uint32_t src_step    = hal::to_underlying(params.src_tile_inc);
    const std::uint32_t dst_step    = hal::to_underlying(params.dst_tile_inc);
    constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

    if constexpr (Increment)
    {
        if constexpr (Eng == Engine::Packer0)
        {
            return hal::detail::make_operation(TT_OP_PACR0_FACE_INC(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else
        {
            return hal::detail::make_operation(TT_OP_PACR1_FACE_INC(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
    }
    else
    {
        if constexpr (Eng == Engine::Packer0)
        {
            return hal::detail::make_operation(TT_OP_PACR0_FACE(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else
        {
            return hal::detail::make_operation(TT_OP_PACR1_FACE(params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
    }
}

template <Engine Eng, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) hal::Operation encode_row(const hal::tdma::BufferDescriptorId bd, const Row params)
{
    static_assert(is_valid(DV), "Pack DataValid must be Keep or Clear");
    hal::tdma::detail::validate_bd(bd);
    hal::detail::require(params.src_row <= hal::tdma::ROW_IDX_MAX, "PACR ROW src_row must be in [0, 15]");
    hal::detail::require(params.dst_row <= hal::tdma::ROW_IDX_MAX, "PACR ROW dst_row must be in [0, 15]");
    hal::detail::require(params.src_face <= hal::tdma::FACE_IDX_MAX, "PACR ROW src_face must be in [0, 3]");
    hal::detail::require(params.dst_face <= hal::tdma::FACE_IDX_MAX, "PACR ROW dst_face must be in [0, 3]");
    hal::detail::require(hal::tdma::detail::is_valid(params.src_tile_inc), "PACR ROW src_tile_inc must be a valid hal::tdma::RegTileStep");
    hal::detail::require(hal::tdma::detail::is_valid(params.dst_tile_inc), "PACR ROW dst_tile_inc must be a valid hal::tdma::L1TileStep");

    const std::uint32_t bd_bits     = hal::to_underlying(bd);
    const std::uint32_t src_step    = hal::to_underlying(params.src_tile_inc);
    const std::uint32_t dst_step    = hal::to_underlying(params.dst_tile_inc);
    constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

    if constexpr (Increment)
    {
        if constexpr (Eng == Engine::Packer0)
        {
            return hal::detail::make_operation(
                TT_OP_PACR0_ROW_INC(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else
        {
            return hal::detail::make_operation(
                TT_OP_PACR1_ROW_INC(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
    }
    else
    {
        if constexpr (Eng == Engine::Packer0)
        {
            return hal::detail::make_operation(
                TT_OP_PACR0_ROW(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
        else
        {
            return hal::detail::make_operation(
                TT_OP_PACR1_ROW(params.dst_row, params.src_row, params.dst_face, params.src_face, dst_step, src_step, bd_bits, dv_bits));
        }
    }
}

template <Engine Eng, DataValid DV, StrideSrcRowMode SrcRowMode, std::uint32_t TileIdxInc>
inline constexpr __attribute__((always_inline)) hal::Operation encode_stride_raw(
    const hal::tdma::BufferDescriptorId bd, const std::uint32_t l1_row, const std::uint32_t l1_tile_field, const std::uint32_t src_row_mul4)
{
    static_assert(is_valid(DV), "Pack DataValid must be Keep or Clear");
    static_assert(is_valid(SrcRowMode), "PACR_STRIDE StrideSrcRowMode must be Offset or Increment");
    hal::tdma::detail::validate_bd(bd);
    hal::detail::require(l1_row <= hal::tdma::STRIDE_L1_ROW_MAX, "PACR_STRIDE l1_row must be in [0, 63]");
    hal::detail::require(src_row_mul4 <= STRIDE_SRC_ROW_MUL4_MAX, "PACR_STRIDE src_row_mul4 must be in [0, 63]");

    return hal::detail::make_operation(TT_OP_PACR_STRIDE(
        src_row_mul4,
        hal::to_underlying(SrcRowMode),
        l1_tile_field,
        TileIdxInc,
        l1_row,
        hal::to_underlying(bd),
        static_cast<std::uint32_t>(hal::to_underlying(Eng)),
        hal::to_underlying(DV)));
}

/** @brief Return whether `(src, dst)` is one of the 44 hardware-legal Quasar packer gasket format conversions. */
constexpr bool is_valid_pack_conversion(const DataFormat src, const DataFormat dst)
{
    const std::uint32_t src_bit = hal::tdma::detail::format_bit(src);
    const std::uint32_t dst_bit = hal::tdma::detail::format_bit(dst);
    if (src_bit == 0u || dst_bit == 0u)
    {
        return false;
    }

    constexpr std::uint32_t fp16_dst_mask =
        (1u << hal::to_underlying(DataFormat::Float16)) | (1u << hal::to_underlying(DataFormat::Float16_b)) | (1u << hal::to_underlying(DataFormat::Fp8R)) |
        (1u << hal::to_underlying(DataFormat::Fp8P)) | (1u << hal::to_underlying(DataFormat::MxFp8R)) | (1u << hal::to_underlying(DataFormat::MxFp8P)) |
        (1u << hal::to_underlying(DataFormat::MxFp6R)) | (1u << hal::to_underlying(DataFormat::MxFp6P)) | (1u << hal::to_underlying(DataFormat::MxFp4)) |
        (1u << hal::to_underlying(DataFormat::MxInt8)) | (1u << hal::to_underlying(DataFormat::MxInt4)) | (1u << hal::to_underlying(DataFormat::MxInt2));
    constexpr std::uint32_t fp32_extra = (1u << hal::to_underlying(DataFormat::Float32)) | (1u << hal::to_underlying(DataFormat::Tf32));
    constexpr std::uint32_t int32_dst_mask =
        (1u << hal::to_underlying(DataFormat::Int32)) | (1u << hal::to_underlying(DataFormat::Int8)) | (1u << hal::to_underlying(DataFormat::UInt8));

    std::uint32_t allowed = 0u;
    if (src == DataFormat::Float32)
    {
        allowed = fp16_dst_mask | fp32_extra;
    }
    else if (src == DataFormat::Float16 || src == DataFormat::Float16_b)
    {
        allowed = fp16_dst_mask;
    }
    else if (src == DataFormat::Int32)
    {
        allowed = int32_dst_mask;
    }
    else if (src == DataFormat::Int16 || src == DataFormat::Int8 || src == DataFormat::UInt8)
    {
        allowed = src_bit;
    }
    return (dst_bit & allowed) != 0u;
}

template <Engine Eng, DataValid DV, bool Untilize>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_common(
    const std::uint32_t l1_base_addr_16b,
    const std::uint32_t l1_addr_or_row_offset,
    const std::uint32_t src_row,
    const DataFormat src_format,
    const DataFormat dst_format,
    const hal::tdma::TileSize tile_size,
    const std::uint32_t untilize_stride,
    const bool inc_mode,
    const bool inc_src,
    const bool inc_dst)
{
    static_assert(is_valid(DV), "RV_PACR DataValid must be Keep or Clear");
    static_assert(!Untilize || Eng == Engine::Packer0, "RV_PACR untilize only supports Packer0 (Dest -> L1)");
    hal::detail::require(is_valid_pack_conversion(src_format, dst_format), "RV_PACR (src_format, dst_format) pair is not a legal Quasar packer conversion");

    return hal::tdma::detail::encode_rv_words<Untilize>(
        l1_base_addr_16b,
        l1_addr_or_row_offset,
        src_row,
        hal::to_underlying(DV),
        dst_format /*l1_format*/,
        src_format /*reg_format*/,
        tile_size,
        untilize_stride,
        inc_mode,
        inc_dst /*inc_l1*/,
        inc_src /*inc_reg*/,
        static_cast<std::uint32_t>(hal::to_underlying(Eng)));
}

template <Engine Eng, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_tile(const RvTile transfer)
{
    return encode_rv_common<Eng, DV, false>(
        Increment ? transfer.l1_addr_16b : 0u,
        Increment ? 0u : transfer.l1_addr_16b,
        transfer.src_row,
        transfer.src_format,
        transfer.dst_format,
        transfer.tile_size,
        0u /*untilize_stride*/,
        Increment,
        transfer.inc_src,
        transfer.inc_dst);
}

template <Engine Eng, DataValid DV, bool Increment>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_untilize(const RvUntilize transfer)
{
    return encode_rv_common<Eng, DV, true>(
        transfer.l1_base_addr_16b,
        transfer.l1_row_offset,
        transfer.src_row,
        transfer.src_format,
        transfer.dst_format,
        hal::tdma::TileSize::Tile32x32,
        transfer.untilize_stride,
        Increment,
        transfer.inc_src,
        transfer.inc_dst);
}

} // namespace detail

/**
 * @brief Zero-size handle for one physical Quasar packer engine (`Packer0` or `Packer1`).
 *
 * `Packer0` packs `Dest -> L1` (all transfer modes including `untilize` and `rv_untilize`);
 * `Packer1` packs `SrcS -> L1` (`tile`, `face`, `row`, `stride`, and whole-tile `rv_pack`).
 *
 * @tparam Eng: Physical packer engine (@ref Engine::Packer0 or @ref Engine::Packer1).
 *
 * @note Addressing convention: non-`_inc` ops (`tile`, `face`, `row`, `stride`) add their operand
 *       as a non-persistent offset onto the engine's current TDMA counter without modifying that
 *       counter. `*_inc` ops address at the current TDMA counter and apply their operand as a
 *       post-increment afterward (`0` holds the counter in place, except `stride_inc` whose
 *       minimum `StrideTileStep` is `Step1`).
 * @note Input data format, ReLU, accumulation, `WrapTileDim`, `Packer1` auto-loop, and stride row
 *       mask / offset CFG fields live in `hal::cfg::Packer0` / `hal::cfg::Packer1` so callers can
 *       coalesce sibling fields in the same 32-bit CFG word.
 */
template <Engine Eng>
class PackerHandle
{
    static_assert(detail::is_valid(Eng), "Pack Engine must be Packer0 or Packer1");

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

    /** @brief Encode pack instructions for @p Eng without issuing them (for MOP or replay use). */
    class Operations
    {
    public:
        /** @brief Encode a non-incrementing tile transfer (`PACR{0,1}_TILE`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation tile(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
        {
            return detail::encode_tile<Eng, DV, false>(bd, params);
        }

        /** @brief Encode an incrementing-index tile transfer (`PACR{0,1}_TILE_INC`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation tile_inc(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
        {
            return detail::encode_tile<Eng, DV, true>(bd, params);
        }

        /** @brief Encode a non-incrementing face transfer (`PACR{0,1}_FACE`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation face(const hal::tdma::BufferDescriptorId bd, const Face params = {}) const
        {
            return detail::encode_face<Eng, DV, false>(bd, params);
        }

        /** @brief Encode an incrementing-index face transfer (`PACR{0,1}_FACE_INC`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation face_inc(const hal::tdma::BufferDescriptorId bd, const Face params = {}) const
        {
            return detail::encode_face<Eng, DV, true>(bd, params);
        }

        /** @brief Encode a non-incrementing 16-datum row transfer (`PACR{0,1}_ROW`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation row(const hal::tdma::BufferDescriptorId bd, const Row params = {}) const
        {
            return detail::encode_row<Eng, DV, false>(bd, params);
        }

        /** @brief Encode an incrementing-index 16-datum row transfer (`PACR{0,1}_ROW_INC`). */
        template <DataValid DV>
        constexpr __attribute__((always_inline)) hal::Operation row_inc(const hal::tdma::BufferDescriptorId bd, const Row params = {}) const
        {
            return detail::encode_row<Eng, DV, true>(bd, params);
        }

        /**
         * @brief Encode a non-incrementing-tile strided transfer (`PACR_STRIDE`, `Tile_Idx_Inc = 0`).
         *
         * @note Packs up to 4 × 16-datum rows aligned to 4-row boundaries. MX output formats are unsupported,
         *       and Y/Z wraparound is disabled (tile counters still wrap at `WrapTileDim` when non-zero).
         */
        template <DataValid DV, StrideSrcRowMode SrcRowMode = StrideSrcRowMode::Offset>
        constexpr __attribute__((always_inline)) hal::Operation stride(const hal::tdma::BufferDescriptorId bd, const Stride params = {}) const
        {
            hal::detail::require(params.l1_tile <= hal::tdma::STRIDE_L1_TILE_MAX, "PACR_STRIDE l1_tile must be in [0, 7]");
            return detail::encode_stride_raw<Eng, DV, SrcRowMode, 0u>(bd, params.l1_row, params.l1_tile, params.src_row_mul4);
        }

        /** @brief Encode an incrementing-tile strided transfer (`PACR_STRIDE`, `Tile_Idx_Inc = 1`; see @ref stride). */
        template <DataValid DV, StrideSrcRowMode SrcRowMode = StrideSrcRowMode::Offset>
        constexpr __attribute__((always_inline)) hal::Operation stride_inc(const hal::tdma::BufferDescriptorId bd, const StrideInc params = {}) const
        {
            hal::detail::require(hal::tdma::detail::is_valid(params.l1_tile_inc), "PACR_STRIDE l1_tile_inc must be a valid hal::tdma::StrideTileStep");
            return detail::encode_stride_raw<Eng, DV, SrcRowMode, 1u>(bd, params.l1_row, hal::to_underlying(params.l1_tile_inc), params.src_row_mul4);
        }

        /**
         * @brief Encode a multi-cycle hardware untilize transfer (`PACR_UNTILIZE`).
         *
         * Available on `Packer0` (`Dest -> L1`) only (`Packer1` is reserved).
         *
         * @tparam DV: Whether to clear source data-valid on completion.
         * @tparam Reset: Z-counter reset mask applied after the transfer.
         * @tparam SrcZInc: Source Z-counter post-increment (`0..3`).
         * @tparam DstZInc: Destination Z-counter post-increment (`0..3`).
         * @note Requires @p bd to be configured with `hal::tdma::TileSize::Tile32x32` and non-strided
         *       Dest read mode; disables face/row (Y/Z) counter wraparound.
         */
        template <DataValid DV, hal::tdma::ZCounterReset Reset = hal::tdma::ZCounterReset::None, std::uint32_t SrcZInc = 0u, std::uint32_t DstZInc = 0u>
        constexpr __attribute__((always_inline)) hal::Operation untilize(const hal::tdma::BufferDescriptorId bd) const
        {
            static_assert(Eng == Engine::Packer0, "PACR_UNTILIZE only supports Packer0 (Dest -> L1)");
            static_assert(detail::is_valid(DV), "PACR_UNTILIZE DataValid must be Keep or Clear");
            static_assert(hal::tdma::detail::is_valid(Reset), "PACR_UNTILIZE ZCounterReset must be None, SrcZ, DstZ, or Both");
            static_assert(SrcZInc <= hal::tdma::Z_INC_MAX, "PACR_UNTILIZE SrcZInc must be in [0, 3]");
            static_assert(DstZInc <= hal::tdma::Z_INC_MAX, "PACR_UNTILIZE DstZInc must be in [0, 3]");
            hal::tdma::detail::validate_bd(bd);

            return hal::detail::make_operation(TT_OP_PACR_UNTILIZE(
                0u /*Reserved*/, hal::to_underlying(Reset), DstZInc, SrcZInc, 0u /*Packer0*/, hal::to_underlying(bd), hal::to_underlying(DV)));
        }
    };

    /** @brief Return an encoding view for @p Eng. */
    constexpr Operations operation() const
    {
        return {};
    }

    /** @brief Issue a non-incrementing tile transfer (`PACR{0,1}_TILE`). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void tile(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
    {
        hal::run(Operations {}.template tile<DV>(bd, params));
    }

    /** @brief Issue an incrementing-index tile transfer (`PACR{0,1}_TILE_INC`). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void tile_inc(const hal::tdma::BufferDescriptorId bd, const Tile params = {}) const
    {
        hal::run(Operations {}.template tile_inc<DV>(bd, params));
    }

    /** @brief Issue a non-incrementing face transfer (`PACR{0,1}_FACE`). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void face(const hal::tdma::BufferDescriptorId bd, const Face params = {}) const
    {
        hal::run(Operations {}.template face<DV>(bd, params));
    }

    /** @brief Issue an incrementing-index face transfer (`PACR{0,1}_FACE_INC`). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void face_inc(const hal::tdma::BufferDescriptorId bd, const Face params = {}) const
    {
        hal::run(Operations {}.template face_inc<DV>(bd, params));
    }

    /** @brief Issue a non-incrementing 16-datum row transfer (`PACR{0,1}_ROW`). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void row(const hal::tdma::BufferDescriptorId bd, const Row params = {}) const
    {
        hal::run(Operations {}.template row<DV>(bd, params));
    }

    /** @brief Issue an incrementing-index 16-datum row transfer (`PACR{0,1}_ROW_INC`). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void row_inc(const hal::tdma::BufferDescriptorId bd, const Row params = {}) const
    {
        hal::run(Operations {}.template row_inc<DV>(bd, params));
    }

    /** @brief Issue a non-incrementing-tile strided transfer (`PACR_STRIDE`, `Tile_Idx_Inc = 0`). */
    template <DataValid DV, StrideSrcRowMode SrcRowMode = StrideSrcRowMode::Offset>
    inline __attribute__((always_inline)) void stride(const hal::tdma::BufferDescriptorId bd, const Stride params = {}) const
    {
        hal::run(Operations {}.template stride<DV, SrcRowMode>(bd, params));
    }

    /** @brief Issue an incrementing-tile strided transfer (`PACR_STRIDE`, `Tile_Idx_Inc = 1`). */
    template <DataValid DV, StrideSrcRowMode SrcRowMode = StrideSrcRowMode::Offset>
    inline __attribute__((always_inline)) void stride_inc(const hal::tdma::BufferDescriptorId bd, const StrideInc params = {}) const
    {
        hal::run(Operations {}.template stride_inc<DV, SrcRowMode>(bd, params));
    }

    /** @brief Issue a multi-cycle hardware untilize transfer (`PACR_UNTILIZE`, `Packer0` only). */
    template <DataValid DV, hal::tdma::ZCounterReset Reset = hal::tdma::ZCounterReset::None, std::uint32_t SrcZInc = 0u, std::uint32_t DstZInc = 0u>
    inline __attribute__((always_inline)) void untilize(const hal::tdma::BufferDescriptorId bd) const
    {
        hal::run(Operations {}.template untilize<DV, Reset, SrcZInc, DstZInc>(bd));
    }

    /** @brief Issue direct whole-tile `RV_PACR` (`ttrv_pacr`; see @ref RvTile). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void rv_pack(const RvTile transfer) const
    {
        const detail::RvWords words = detail::encode_rv_tile<Eng, DV, false>(transfer);
        asm volatile("ttrv_pacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /** @brief Issue counter-indexed whole-tile `RV_PACR` (`ttrv_pacr`; see @ref RvTile). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void rv_pack_inc(const RvTile transfer) const
    {
        const detail::RvWords words = detail::encode_rv_tile<Eng, DV, true>(transfer);
        asm volatile("ttrv_pacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /** @brief Issue direct-source untilize `RV_PACR` (`ttrv_pacr`, `Packer0` only; see @ref RvUntilize). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void rv_untilize(const RvUntilize transfer) const
    {
        const detail::RvWords words = detail::encode_rv_untilize<Eng, DV, false>(transfer);
        asm volatile("ttrv_pacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /** @brief Issue counter-indexed untilize `RV_PACR` (`ttrv_pacr`, `Packer0` only; see @ref RvUntilize). */
    template <DataValid DV>
    inline __attribute__((always_inline)) void rv_untilize_inc(const RvUntilize transfer) const
    {
        const detail::RvWords words = detail::encode_rv_untilize<Eng, DV, true>(transfer);
        asm volatile("ttrv_pacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }
};

/** @brief Generic accessor for packer handle @p Eng (for templated callers). */
template <Engine Eng>
inline constexpr PackerHandle<Eng> packer {};

/** @brief Packer 0 handle (`Dest -> L1`). */
inline constexpr PackerHandle<Engine::Packer0> Packer0 {};

/** @brief Packer 1 handle (`SrcS -> L1`). */
inline constexpr PackerHandle<Engine::Packer1> Packer1 {};

} // namespace hal::pack
