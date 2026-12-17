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

/** @brief Compile-time face offsets / post-increments for `face` / `face_inc`. */
struct FaceConfig
{
    DataValid dvalid                = DataValid::Keep;
    std::uint32_t src_face          = 0u; ///< Source face offset / post-increment (`0..3`).
    std::uint32_t dst_face          = 0u; ///< Destination face offset / post-increment (`0..3`).
    hal::tdma::RegTileStep src_step = hal::tdma::RegTileStep::Step0;
    hal::tdma::L1TileStep dst_step  = hal::tdma::L1TileStep::Step0;
};

/** @brief Compile-time row and face offsets / post-increments for `row` / `row_inc`. */
struct RowConfig
{
    DataValid dvalid                = DataValid::Keep;
    std::uint32_t src_row           = 0u; ///< Source row offset / post-increment (`0..15`).
    std::uint32_t dst_row           = 0u; ///< Destination row offset / post-increment (`0..15`).
    std::uint32_t src_face          = 0u; ///< Source face offset / post-increment (`0..3`).
    std::uint32_t dst_face          = 0u; ///< Destination face offset / post-increment (`0..3`).
    hal::tdma::RegTileStep src_step = hal::tdma::RegTileStep::Step0;
    hal::tdma::L1TileStep dst_step  = hal::tdma::L1TileStep::Step0;
};

/** @brief Programmed fields for `stride`; see @ref Stride for live offsets. */
struct StrideConfig
{
    DataValid dvalid              = DataValid::Keep;
    StrideSrcRowMode src_row_mode = StrideSrcRowMode::Offset;
    std::uint32_t src_row_inc     = 0u; ///< Increment mode only: advance by `4 * src_row_inc` rows (`0` resets).
};

/** @brief Programmed fields for `stride_inc`; see @ref StrideInc for live offsets. */
struct StrideIncConfig
{
    DataValid dvalid                    = DataValid::Keep;
    StrideSrcRowMode src_row_mode       = StrideSrcRowMode::Offset;
    hal::tdma::StrideTileStep tile_step = hal::tdma::StrideTileStep::Step1;
    std::uint32_t src_row_inc           = 0u; ///< Increment mode only: advance by `4 * src_row_inc` rows (`0` resets).
};

/** @brief Programmed fields for `untilize`. */
struct UntilizeConfig
{
    DataValid dvalid               = DataValid::Keep;
    hal::tdma::ZCounterReset reset = hal::tdma::ZCounterReset::None; ///< Z-counter reset mask applied after the transfer.
    std::uint32_t src_z_inc        = 0u;                             ///< Source Z-counter post-increment (`0..3`).
    std::uint32_t dst_z_inc        = 0u;                             ///< Destination Z-counter post-increment (`0..3`).
};

/** @brief Live offsets for `stride` with an explicit source row. */
template <StrideSrcRowMode Mode = StrideSrcRowMode::Offset>
struct Stride
{
    std::uint32_t l1_row       = 0u; ///< Starting 16-datum L1 row (`0..63`).
    std::uint32_t l1_tile      = 0u; ///< Destination tile offset (`0..7`).
    std::uint32_t src_row_mul4 = 0u; ///< Source offset in 4-row units (`0..63`).
};

/** @brief In source increment mode the row step is programmed, not an offset. */
template <>
struct Stride<StrideSrcRowMode::Increment>
{
    std::uint32_t l1_row  = 0u;
    std::uint32_t l1_tile = 0u;
};

/** @brief Live offsets for `stride_inc` with an explicit source row. */
template <StrideSrcRowMode Mode = StrideSrcRowMode::Offset>
struct StrideInc
{
    std::uint32_t l1_row       = 0u;
    std::uint32_t src_row_mul4 = 0u;
};

/** @brief Only the L1 row remains live when both counters advance. */
template <>
struct StrideInc<StrideSrcRowMode::Increment>
{
    std::uint32_t l1_row = 0u;
};

/**
 * @brief Direct operands for `rv_pack<DV, Config>` (see @ref hal::tdma::RvConfig).
 *
 * @note `RV_PACR` cannot be recorded in `REPLAY` or `MOP` buffers.
 */
struct RvTile
{
    std::uint32_t l1_addr_16b = 0u; ///< 16B L1 tile address.
    std::uint32_t src_row     = 0u; ///< Source start row in 16-datum units (`0..1023`).
};

/** @brief `rv_pack_inc` indexes the L1 base and source via TDMA counters. */
struct RvTileInc
{
    std::uint32_t l1_addr_16b              = 0u;
    static constexpr std::uint32_t src_row = 0u;
};

/**
 * @brief Direct operands for `rv_untilize<DV, Config>` (`Packer0` only, `Tile32x32`).
 *
 * @note @ref l1_row_offset and @ref untilize_stride are in 16-datum row units (not 16-byte L1 lines).
 * @note `RV_PACR` cannot be recorded in `REPLAY` or `MOP` buffers.
 */
struct RvUntilize
{
    std::uint32_t l1_base_addr_16b = 0u; ///< 16B L1 buffer base address (`<= hal::tdma::RV_L1_ADDR_16B_MAX`).
    std::uint32_t l1_row_offset    = 0u; ///< Starting L1 row offset from base in 16-datum units (`<= hal::tdma::RV_L1_ROW_OFFSET_MAX`).
    std::uint32_t src_row          = 0u; ///< Source start row in 16-datum units (`0..1023`).
    std::uint32_t untilize_stride  = 0u; ///< Physical row stride of the bound L1 buffer in 16-datum units (`0..65535`).
};

/** @brief `rv_untilize_inc` takes its source from the counter; the L1 row offset and physical stride remain live. */
struct RvUntilizeInc
{
    std::uint32_t l1_base_addr_16b         = 0u;
    std::uint32_t l1_row_offset            = 0u;
    std::uint32_t untilize_stride          = 0u;
    static constexpr std::uint32_t src_row = 0u;
};

namespace detail
{

using RvWords = hal::tdma::detail::RvWords;

constexpr hal::tdma::counters::Target counter_target(const Engine engine)
{
    return engine == Engine::Packer0 ? hal::tdma::counters::Target::Packer0 : hal::tdma::counters::Target::Packer1;
}

template <auto Config, typename Params>
constexpr std::uint32_t stride_src_row(const Params params)
{
    static_assert(is_valid(Config.src_row_mode), "PACR_STRIDE StrideSrcRowMode must be Offset or Increment");
    if constexpr (Config.src_row_mode == StrideSrcRowMode::Increment)
    {
        static_assert(Config.src_row_inc <= STRIDE_SRC_ROW_MUL4_MAX, "PACR_STRIDE src_row_inc must be in [0, 63]");
        return Config.src_row_inc;
    }
    else
    {
        static_assert(Config.src_row_inc == 0u, "PACR_STRIDE src_row_inc requires Increment mode");
        hal::detail::require(params.src_row_mul4 <= STRIDE_SRC_ROW_MUL4_MAX, "PACR_STRIDE src_row_mul4 must be in [0, 63]");
        return params.src_row_mul4;
    }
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

template <Engine Eng, DataValid DV, hal::tdma::RvConfig Config, bool Untilize, bool Increment>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_common(
    const std::uint32_t l1_base_addr_16b, const std::uint32_t l1_addr_or_row_offset, const std::uint32_t src_row, const std::uint32_t untilize_stride)
{
    static_assert(is_valid(Eng), "RV_PACR Engine must be Packer0 or Packer1");
    static_assert(is_valid(DV), "RV_PACR DataValid must be Keep or Clear");
    static_assert(!Untilize || Eng == Engine::Packer0, "RV_PACR untilize only supports Packer0 (Dest -> L1)");
    static_assert(
        is_valid_pack_conversion(Config.src_format, Config.dst_format), "RV_PACR (src_format, dst_format) pair is not a legal Quasar packer conversion");

    return hal::tdma::detail::
        encode_rv_words<hal::tdma::detail::RvDirection::Pack, Config, Untilize, Increment, hal::to_underlying(DV), hal::to_underlying(Eng)>(
            l1_base_addr_16b, l1_addr_or_row_offset, src_row, untilize_stride);
}

template <Engine Eng, DataValid DV, hal::tdma::RvConfig Config, bool Increment>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_tile(const std::conditional_t<Increment, RvTileInc, RvTile> transfer)
{
    return encode_rv_common<Eng, DV, Config, false, Increment>(
        Increment ? transfer.l1_addr_16b : 0u, Increment ? 0u : transfer.l1_addr_16b, transfer.src_row, 0u);
}

template <Engine Eng, DataValid DV, hal::tdma::RvConfig Config, bool Increment>
inline constexpr __attribute__((always_inline)) RvWords encode_rv_untilize(const std::conditional_t<Increment, RvUntilizeInc, RvUntilize> transfer)
{
    return encode_rv_common<Eng, DV, Config, true, Increment>(transfer.l1_base_addr_16b, transfer.l1_row_offset, transfer.src_row, transfer.untilize_stride);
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
 * @note Pass `hal::tdma::buffer_descriptor<Id>` to select the hardware slot. Offsets are
 *       relative to the current counters. `tile` takes live offsets; `face` and `row` take
 *       template offsets (default zero), e.g. `face<FaceConfig {.dvalid = DataValid::Keep, .src_face = 1u}>(bd)`.
 *       The `_inc` forms take post-increments as template arguments. Face and row transfers
 *       also program independent source and destination tile steps in either mode.
 *       `stride_inc` always advances the L1 tile by at least `StrideTileStep::Step1`.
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
        template <DataValid DV, std::uint32_t Id>
        constexpr __attribute__((always_inline)) hal::Operation tile(hal::tdma::BufferDescriptorSlot<Id>, const Tile params = {}) const
        {
            static_assert(detail::is_valid(DV), "Pack DataValid must be Keep or Clear");
            hal::detail::require(params.src_tile <= hal::tdma::REG_TILE_IDX_MAX, "PACR TILE src_tile must fit in 9 bits (<= 511)");
            hal::detail::require(params.dst_tile <= hal::tdma::L1_TILE_IDX_MAX, "PACR TILE dst_tile must fit in 8 bits (<= 255)");

            constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

            if constexpr (Eng == Engine::Packer0)
            {
                return hal::detail::make_operation(TT_OP_PACR0_TILE(params.dst_tile, params.src_tile, Id, dv_bits));
            }
            else
            {
                return hal::detail::make_operation(TT_OP_PACR1_TILE(params.dst_tile, params.src_tile, Id, dv_bits));
            }
        }

        /** @brief Encode an incrementing-index tile transfer (`PACR{0,1}_TILE_INC`). */
        template <DataValid DV, Tile Inc = Tile {}, std::uint32_t Id>
        constexpr hal::Operation tile_inc(hal::tdma::BufferDescriptorSlot<Id>) const
        {
            static_assert(detail::is_valid(DV), "Pack DataValid must be Keep or Clear");
            static_assert(Inc.src_tile <= hal::tdma::REG_TILE_IDX_MAX, "PACR TILE src_tile increment must fit in 9 bits (<= 511)");
            static_assert(Inc.dst_tile <= hal::tdma::L1_TILE_IDX_MAX, "PACR TILE dst_tile increment must fit in 8 bits (<= 255)");

            constexpr std::uint32_t dv_bits = hal::to_underlying(DV);

            if constexpr (Eng == Engine::Packer0)
            {
                return hal::detail::make_operation(TT_OP_PACR0_TILE_INC(Inc.dst_tile, Inc.src_tile, Id, dv_bits));
            }
            else
            {
                return hal::detail::make_operation(TT_OP_PACR1_TILE_INC(Inc.dst_tile, Inc.src_tile, Id, dv_bits));
            }
        }

        /** @brief Encode a non-incrementing face transfer (`PACR{0,1}_FACE`). */
        template <FaceConfig Config, std::uint32_t Id>
        constexpr hal::Operation face(hal::tdma::BufferDescriptorSlot<Id>) const
        {
            static_assert(detail::is_valid(Config.dvalid), "Pack DataValid must be Keep or Clear");
            static_assert(Config.src_face <= hal::tdma::FACE_IDX_MAX, "PACR FACE src_face must be in [0, 3]");
            static_assert(Config.dst_face <= hal::tdma::FACE_IDX_MAX, "PACR FACE dst_face must be in [0, 3]");
            static_assert(hal::tdma::detail::is_valid(Config.src_step), "PACR FACE src_step must be a valid hal::tdma::RegTileStep");
            static_assert(hal::tdma::detail::is_valid(Config.dst_step), "PACR FACE dst_step must be a valid hal::tdma::L1TileStep");

            constexpr std::uint32_t src_step = hal::to_underlying(Config.src_step);
            constexpr std::uint32_t dst_step = hal::to_underlying(Config.dst_step);
            constexpr std::uint32_t dv_bits  = hal::to_underlying(Config.dvalid);

            if constexpr (Eng == Engine::Packer0)
            {
                return hal::detail::make_operation(TT_OP_PACR0_FACE(Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else
            {
                return hal::detail::make_operation(TT_OP_PACR1_FACE(Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
        }

        /** @brief Encode an incrementing-index face transfer (`PACR{0,1}_FACE_INC`). */
        template <FaceConfig Config, std::uint32_t Id>
        constexpr hal::Operation face_inc(hal::tdma::BufferDescriptorSlot<Id>) const
        {
            static_assert(detail::is_valid(Config.dvalid), "Pack DataValid must be Keep or Clear");
            static_assert(Config.src_face <= hal::tdma::FACE_IDX_MAX, "PACR FACE src_face increment must be in [0, 3]");
            static_assert(Config.dst_face <= hal::tdma::FACE_IDX_MAX, "PACR FACE dst_face increment must be in [0, 3]");
            static_assert(hal::tdma::detail::is_valid(Config.src_step), "PACR FACE src_step must be a valid hal::tdma::RegTileStep");
            static_assert(hal::tdma::detail::is_valid(Config.dst_step), "PACR FACE dst_step must be a valid hal::tdma::L1TileStep");

            constexpr std::uint32_t src_step = hal::to_underlying(Config.src_step);
            constexpr std::uint32_t dst_step = hal::to_underlying(Config.dst_step);
            constexpr std::uint32_t dv_bits  = hal::to_underlying(Config.dvalid);

            if constexpr (Eng == Engine::Packer0)
            {
                return hal::detail::make_operation(TT_OP_PACR0_FACE_INC(Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else
            {
                return hal::detail::make_operation(TT_OP_PACR1_FACE_INC(Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
        }

        /** @brief Encode a non-incrementing 16-datum row transfer (`PACR{0,1}_ROW`). */
        template <RowConfig Config, std::uint32_t Id>
        constexpr hal::Operation row(hal::tdma::BufferDescriptorSlot<Id>) const
        {
            static_assert(detail::is_valid(Config.dvalid), "Pack DataValid must be Keep or Clear");
            static_assert(Config.src_row <= hal::tdma::ROW_IDX_MAX, "PACR ROW src_row must be in [0, 15]");
            static_assert(Config.dst_row <= hal::tdma::ROW_IDX_MAX, "PACR ROW dst_row must be in [0, 15]");
            static_assert(Config.src_face <= hal::tdma::FACE_IDX_MAX, "PACR ROW src_face must be in [0, 3]");
            static_assert(Config.dst_face <= hal::tdma::FACE_IDX_MAX, "PACR ROW dst_face must be in [0, 3]");
            static_assert(hal::tdma::detail::is_valid(Config.src_step), "PACR ROW src_step must be a valid hal::tdma::RegTileStep");
            static_assert(hal::tdma::detail::is_valid(Config.dst_step), "PACR ROW dst_step must be a valid hal::tdma::L1TileStep");

            constexpr std::uint32_t src_step = hal::to_underlying(Config.src_step);
            constexpr std::uint32_t dst_step = hal::to_underlying(Config.dst_step);
            constexpr std::uint32_t dv_bits  = hal::to_underlying(Config.dvalid);

            if constexpr (Eng == Engine::Packer0)
            {
                return hal::detail::make_operation(
                    TT_OP_PACR0_ROW(Config.dst_row, Config.src_row, Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else
            {
                return hal::detail::make_operation(
                    TT_OP_PACR1_ROW(Config.dst_row, Config.src_row, Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
        }

        /** @brief Encode an incrementing-index 16-datum row transfer (`PACR{0,1}_ROW_INC`). */
        template <RowConfig Config, std::uint32_t Id>
        constexpr hal::Operation row_inc(hal::tdma::BufferDescriptorSlot<Id>) const
        {
            static_assert(detail::is_valid(Config.dvalid), "Pack DataValid must be Keep or Clear");
            static_assert(Config.src_row <= hal::tdma::ROW_IDX_MAX, "PACR ROW src_row increment must be in [0, 15]");
            static_assert(Config.dst_row <= hal::tdma::ROW_IDX_MAX, "PACR ROW dst_row increment must be in [0, 15]");
            static_assert(Config.src_face <= hal::tdma::FACE_IDX_MAX, "PACR ROW src_face increment must be in [0, 3]");
            static_assert(Config.dst_face <= hal::tdma::FACE_IDX_MAX, "PACR ROW dst_face increment must be in [0, 3]");
            static_assert(hal::tdma::detail::is_valid(Config.src_step), "PACR ROW src_step must be a valid hal::tdma::RegTileStep");
            static_assert(hal::tdma::detail::is_valid(Config.dst_step), "PACR ROW dst_step must be a valid hal::tdma::L1TileStep");

            constexpr std::uint32_t src_step = hal::to_underlying(Config.src_step);
            constexpr std::uint32_t dst_step = hal::to_underlying(Config.dst_step);
            constexpr std::uint32_t dv_bits  = hal::to_underlying(Config.dvalid);

            if constexpr (Eng == Engine::Packer0)
            {
                return hal::detail::make_operation(
                    TT_OP_PACR0_ROW_INC(Config.dst_row, Config.src_row, Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
            else
            {
                return hal::detail::make_operation(
                    TT_OP_PACR1_ROW_INC(Config.dst_row, Config.src_row, Config.dst_face, Config.src_face, dst_step, src_step, Id, dv_bits));
            }
        }

        /**
         * @brief Encode a non-incrementing-tile strided transfer (`PACR_STRIDE`, `Tile_Idx_Inc = 0`).
         * @note Packs up to 4 × 16-datum rows aligned to 4-row boundaries. MX output formats are unsupported,
         *       and Y/Z wraparound is disabled (tile counters still wrap at `WrapTileDim` when non-zero).
         */
        template <StrideConfig Config, std::uint32_t Id>
        constexpr __attribute__((always_inline)) hal::Operation stride(hal::tdma::BufferDescriptorSlot<Id>, const Stride<Config.src_row_mode> params = {}) const
        {
            static_assert(detail::is_valid(Config.dvalid), "Pack DataValid must be Keep or Clear");
            hal::detail::require(params.l1_row <= hal::tdma::STRIDE_L1_ROW_MAX, "PACR_STRIDE l1_row must be in [0, 63]");
            hal::detail::require(params.l1_tile <= hal::tdma::STRIDE_L1_TILE_MAX, "PACR_STRIDE l1_tile must be in [0, 7]");
            const auto src_row = detail::stride_src_row<Config>(params);
            return hal::detail::make_operation(TT_OP_PACR_STRIDE(
                src_row,
                hal::to_underlying(Config.src_row_mode),
                params.l1_tile,
                0u,
                params.l1_row,
                Id,
                static_cast<std::uint32_t>(hal::to_underlying(Eng)),
                hal::to_underlying(Config.dvalid)));
        }

        /** @brief Encode an incrementing-tile strided transfer (`PACR_STRIDE`, `Tile_Idx_Inc = 1`; see @ref stride). */
        template <StrideIncConfig Config, std::uint32_t Id>
        constexpr __attribute__((always_inline)) hal::Operation stride_inc(
            hal::tdma::BufferDescriptorSlot<Id>, const StrideInc<Config.src_row_mode> params = {}) const
        {
            static_assert(detail::is_valid(Config.dvalid), "Pack DataValid must be Keep or Clear");
            hal::detail::require(params.l1_row <= hal::tdma::STRIDE_L1_ROW_MAX, "PACR_STRIDE l1_row must be in [0, 63]");
            static_assert(hal::tdma::detail::is_valid(Config.tile_step), "PACR_STRIDE tile_step must be a valid hal::tdma::StrideTileStep");
            const auto src_row = detail::stride_src_row<Config>(params);
            return hal::detail::make_operation(TT_OP_PACR_STRIDE(
                src_row,
                hal::to_underlying(Config.src_row_mode),
                hal::to_underlying(Config.tile_step),
                1u,
                params.l1_row,
                Id,
                static_cast<std::uint32_t>(hal::to_underlying(Eng)),
                hal::to_underlying(Config.dvalid)));
        }

        /**
         * @brief Encode a multi-cycle hardware untilize transfer (`PACR_UNTILIZE`).
         *
         * Available on `Packer0` (`Dest -> L1`) only (`Packer1` is reserved).
         * @note Requires slot @p Id to be configured with `hal::tdma::TileSize::Tile32x32` and non-strided
         *       Dest read mode; disables face/row (Y/Z) counter wraparound.
         */
        template <UntilizeConfig Config, std::uint32_t Id>
        constexpr hal::Operation untilize(hal::tdma::BufferDescriptorSlot<Id>) const
        {
            static_assert(Eng == Engine::Packer0, "PACR_UNTILIZE only supports Packer0 (Dest -> L1)");
            static_assert(detail::is_valid(Config.dvalid), "PACR_UNTILIZE DataValid must be Keep or Clear");
            static_assert(hal::tdma::detail::is_valid(Config.reset), "PACR_UNTILIZE ZCounterReset must be None, SrcZ, DstZ, or Both");
            static_assert(Config.src_z_inc <= hal::tdma::Z_INC_MAX, "PACR_UNTILIZE src_z_inc must be in [0, 3]");
            static_assert(Config.dst_z_inc <= hal::tdma::Z_INC_MAX, "PACR_UNTILIZE dst_z_inc must be in [0, 3]");

            return hal::detail::make_operation(TT_OP_PACR_UNTILIZE(
                0u /*Reserved*/, hal::to_underlying(Config.reset), Config.dst_z_inc, Config.src_z_inc, 0u /*Packer0*/, Id, hal::to_underlying(Config.dvalid)));
        }
    };

    /** @brief Return an encoding view for @p Eng. */
    constexpr Operations operation() const
    {
        return {};
    }

    /** @brief Issue a non-incrementing tile transfer (`PACR{0,1}_TILE`). */
    template <DataValid DV, std::uint32_t Id>
    inline __attribute__((always_inline)) void tile(hal::tdma::BufferDescriptorSlot<Id> bd, const Tile params = {}) const
    {
        hal::run(Operations {}.template tile<DV>(bd, params));
    }

    /** @brief Issue an incrementing-index tile transfer (`PACR{0,1}_TILE_INC`). */
    template <DataValid DV, Tile Inc = Tile {}, std::uint32_t Id>
    inline __attribute__((always_inline)) void tile_inc(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template tile_inc<DV, Inc>(bd)>();
    }

    /** @brief Issue a non-incrementing face transfer (`PACR{0,1}_FACE`). */
    template <FaceConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void face(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template face<Config>(bd)>();
    }

    /** @brief Issue an incrementing-index face transfer (`PACR{0,1}_FACE_INC`). */
    template <FaceConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void face_inc(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template face_inc<Config>(bd)>();
    }

    /** @brief Issue a non-incrementing 16-datum row transfer (`PACR{0,1}_ROW`). */
    template <RowConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void row(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template row<Config>(bd)>();
    }

    /** @brief Issue an incrementing-index 16-datum row transfer (`PACR{0,1}_ROW_INC`). */
    template <RowConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void row_inc(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template row_inc<Config>(bd)>();
    }

    /** @brief Issue a non-incrementing-tile strided transfer (`PACR_STRIDE`, `Tile_Idx_Inc = 0`). */
    template <StrideConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void stride(hal::tdma::BufferDescriptorSlot<Id> bd, const Stride<Config.src_row_mode> params = {}) const
    {
        hal::run(Operations {}.template stride<Config>(bd, params));
    }

    /** @brief Issue an incrementing-tile strided transfer (`PACR_STRIDE`, `Tile_Idx_Inc = 1`). */
    template <StrideIncConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void stride_inc(hal::tdma::BufferDescriptorSlot<Id> bd, const StrideInc<Config.src_row_mode> params = {}) const
    {
        hal::run(Operations {}.template stride_inc<Config>(bd, params));
    }

    /** @brief Issue a multi-cycle hardware untilize transfer (`PACR_UNTILIZE`, `Packer0` only). */
    template <UntilizeConfig Config, std::uint32_t Id>
    inline __attribute__((always_inline)) void untilize(hal::tdma::BufferDescriptorSlot<Id> bd) const
    {
        hal::detail::run_immediate<Operations {}.template untilize<Config>(bd)>();
    }

    /** @brief Issue direct whole-tile `RV_PACR` (`ttrv_pacr`; see @ref RvTile). */
    template <DataValid DV, hal::tdma::RvConfig Config>
    inline __attribute__((always_inline)) void rv_pack(const RvTile transfer) const
    {
        const detail::RvWords words = detail::encode_rv_tile<Eng, DV, Config, false>(transfer);
        asm volatile("ttrv_pacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /** @brief Issue counter-indexed whole-tile `RV_PACR` (`ttrv_pacr`; see @ref RvTileInc). */
    template <DataValid DV, hal::tdma::RvConfig Config>
    inline __attribute__((always_inline)) void rv_pack_inc(const RvTileInc transfer) const
    {
        const detail::RvWords words = detail::encode_rv_tile<Eng, DV, Config, true>(transfer);
        asm volatile("ttrv_pacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /** @brief Issue direct-source untilize `RV_PACR` (`ttrv_pacr`, `Packer0` only; see @ref RvUntilize). */
    template <DataValid DV, hal::tdma::RvConfig Config>
    inline __attribute__((always_inline)) void rv_untilize(const RvUntilize transfer) const
    {
        const detail::RvWords words = detail::encode_rv_untilize<Eng, DV, Config, false>(transfer);
        asm volatile("ttrv_pacr %0, %1, %2" : : "r"(words.word0), "r"(words.word1), "r"(words.word2));
    }

    /** @brief Issue counter-indexed untilize `RV_PACR` (`ttrv_pacr`, `Packer0` only; see @ref RvUntilizeInc). */
    template <DataValid DV, hal::tdma::RvConfig Config>
    inline __attribute__((always_inline)) void rv_untilize_inc(const RvUntilizeInc transfer) const
    {
        const detail::RvWords words = detail::encode_rv_untilize<Eng, DV, Config, true>(transfer);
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
