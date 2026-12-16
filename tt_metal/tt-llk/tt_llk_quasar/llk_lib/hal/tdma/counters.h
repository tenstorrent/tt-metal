// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "../utils/validate.h"
#include "ckernel_ops.h"

/**
 * @brief Quasar TDMA Src/Dst Tile, Face (Z), and Row (Y) index counter handles.
 *
 * Encodes and issues SET_{SRC,DST}_TILE_FACE_ROW_IDX and INC_{SRC,DST}_TILE_FACE_ROW_IDX.
 *
 * Hardware provides five independent engine counter sets (`Unpacker0..2`, `Packer0..1`) plus three
 * broadcast targets (`AllUnpackers`, `AllPackers`, `All`). Access per-engine counters via
 * `hal::unpack::Unpacker{0,1,2}.counters()` / `hal::pack::Packer{0,1}.counters()`, broadcast groups
 * via @ref AllUnpackers / @ref AllPackers / @ref All, or any @ref Target via @ref handle<Target>.
 *
 * Hardware counter widths and encoding constraints:
 * - @ref Field::Tile: 18-bit unsigned wrapping counter (`0..TILE_IDX_MAX`).
 * - @ref Field::Face (also Z-counter for Tilize/Untilize), @ref Field::Row (Y-counter), and
 *   @ref Field::All: 11-bit effective SET width (`0..FACE_ROW_IDX_MAX`); although internal
 *   Z-counter storage is wider, `SET_*_TILE_FACE_ROW_IDX` under `Field::Face` loads only the low
 *   11 bits.
 * - `increment_src` / `increment_dst` / `decrement_src` / `decrement_dst` target @ref Field::Tile
 *   only: INC on Face/Row/All uses power-of-2 exponent encoding and ignores engine selection
 *   (incrementing all 5 TDMA engines regardless of @ref Target).
 *
 * @note Pipeline ordering (no ADDRMOD -> UNPACR/PACR interlock): unlike Blackhole's SETADC/INCADC
 *       which commit at issue, Quasar SET/INC_*_TILE_FACE_ROW_IDX execute on the ADDRMOD path
 *       behind a round-robin thread arbiter, while UNPACR and PACR take separate per-engine
 *       instruction pipelines. Hardware stalls an ADDRMOD op behind an older in-flight
 *       UNPACR/PACR targeting the same engine from the same thread, but does not interlock a
 *       subsequent UNPACR/PACR behind an in-flight ADDRMOD counter update. Direct `set_*` /
 *       `reset*` / `increment_*` / `decrement_*` issued immediately before a raw UNPACR/PACR
 *       without intervening cycles (e.g. MOP expansion or synchronization) is unguarded.
 * @note `WRAP_TILE_DIM` interaction: `THCON_{UNPACKER,PACKER}*_REG0.WRAP_TILE_DIM` wrap detection
 *       is gated on an active UNPACR/PACR address update (unpacker Src / packer Dst tile counters
 *       only). Standalone `SET_*` / `INC_*` instructions do not wrap against `WRAP_TILE_DIM`;
 *       wrapping occurs on the subsequent UNPACR/PACR update.
 */
namespace hal::tdma::counters
{

/** @brief Maximum 18-bit Tile counter value or modular increment/decrement (`0x3ffff`). */
inline constexpr std::uint32_t TILE_IDX_MAX = (1u << 18u) - 1u;

/** @brief Maximum 11-bit Face/Row counter SET value (`0x7ff`). */
inline constexpr std::uint32_t FACE_ROW_IDX_MAX = (1u << 11u) - 1u;

/** @brief Select which TDMA unpacker/packer engine(s) receive a counter update (3-bit EngineSel). */
enum class Target : std::uint8_t
{
    Unpacker0    = 0b000u,
    Unpacker1    = 0b001u,
    Unpacker2    = 0b010u,
    Packer0      = 0b011u,
    Packer1      = 0b100u,
    AllUnpackers = 0b101u,
    AllPackers   = 0b110u,
    All          = 0b111u,
};

/** @brief Select which index counter(s) SET modifies (2-bit Tile_Face_Row_Sel). */
enum class Field : std::uint8_t
{
    Tile = 0b00u, ///< 18-bit tile offset counter.
    Face = 0b01u, ///< 11-bit face counter (Z-counter for Tilize/Untilize).
    Row  = 0b10u, ///< 11-bit row counter (Y-counter).
    All  = 0b11u, ///< All three of Tile, Face, and Row simultaneously.
};

namespace detail
{

enum class Channel : std::uint8_t
{
    Src = 0u,
    Dst = 1u,
};

constexpr bool is_valid(const Target target)
{
    return hal::to_underlying(target) <= hal::to_underlying(Target::All);
}

constexpr bool is_valid(const Field field)
{
    return hal::to_underlying(field) <= hal::to_underlying(Field::All);
}

} // namespace detail

/** @brief Maximum value accepted by SET for @p field (`0x3ffff` for Tile, `0x7ff` otherwise). */
constexpr std::uint32_t max_set_value(const Field field)
{
    hal::detail::require(detail::is_valid(field), "TDMA counter Field must be Tile, Face, Row, or All");
    return field == Field::Tile ? TILE_IDX_MAX : FACE_ROW_IDX_MAX;
}

namespace detail
{

template <Channel Ch, Target Tgt, Field F>
inline constexpr __attribute__((always_inline)) hal::Operation encode_set(const std::uint32_t value)
{
    static_assert(is_valid(Tgt), "TDMA counter Target must be in [Unpacker0, All]");
    static_assert(is_valid(F), "TDMA counter Field must be Tile, Face, Row, or All");
    constexpr std::uint32_t limit = max_set_value(F);
    hal::detail::require(value <= limit, "TDMA counter SET value exceeds hardware counter width (18b for Tile, 11b for Face/Row/All)");

    constexpr std::uint32_t field_bits  = hal::to_underlying(F);
    constexpr std::uint32_t engine_bits = hal::to_underlying(Tgt);
    if constexpr (Ch == Channel::Src)
    {
        return hal::detail::make_operation(TT_OP_SET_SRC_TILE_FACE_ROW_IDX(field_bits, engine_bits, value));
    }
    else
    {
        return hal::detail::make_operation(TT_OP_SET_DST_TILE_FACE_ROW_IDX(field_bits, engine_bits, value));
    }
}

template <Channel Ch, Target Tgt>
inline constexpr __attribute__((always_inline)) hal::Operation encode_increment(const std::uint32_t delta)
{
    static_assert(is_valid(Tgt), "TDMA counter Target must be in [Unpacker0, All]");
    constexpr std::uint32_t field_bits  = hal::to_underlying(Field::Tile);
    constexpr std::uint32_t engine_bits = hal::to_underlying(Tgt);
    if constexpr (Ch == Channel::Src)
    {
        return hal::detail::make_operation(TT_OP_INC_SRC_TILE_FACE_ROW_IDX(field_bits, engine_bits, delta));
    }
    else
    {
        return hal::detail::make_operation(TT_OP_INC_DST_TILE_FACE_ROW_IDX(field_bits, engine_bits, delta));
    }
}

template <Channel Ch, Target Tgt>
inline constexpr __attribute__((always_inline)) hal::Operation encode_checked_increment(const std::uint32_t delta)
{
    hal::detail::require(delta <= TILE_IDX_MAX, "TDMA tile counter increment must fit in 18 bits (<= TILE_IDX_MAX)");
    return encode_increment<Ch, Tgt>(delta);
}

template <Channel Ch, Target Tgt>
inline constexpr __attribute__((always_inline)) hal::Operation encode_checked_decrement(const std::uint32_t amount)
{
    hal::detail::require(amount <= TILE_IDX_MAX, "TDMA tile counter decrement must fit in 18 bits (<= TILE_IDX_MAX)");
    return encode_increment<Ch, Tgt>((0u - amount) & TILE_IDX_MAX);
}

} // namespace detail

/**
 * @brief Zero-size handle to one TDMA engine's (or broadcast group's) Src/Dst index counters.
 *
 * Returned by `hal::unpack::Unpacker{0,1,2}.counters()` and `hal::pack::Packer{0,1}.counters()`,
 * exposed for broadcast groups as @ref AllUnpackers / @ref AllPackers / @ref All, or instantiated
 * generically via @ref handle<Tgt>.
 */
template <Target Tgt>
class Handle
{
    static_assert(detail::is_valid(Tgt), "TDMA counter Target must be in [Unpacker0, All]");

public:
    /** @brief Return the underlying @ref Target selector for this counter handle. */
    static constexpr Target target()
    {
        return Tgt;
    }

    /** @brief Encode single TDMA counter instructions for @p Tgt without issuing them (for MOP or replay use). */
    class Operations
    {
    public:
        /** @brief Encode SET_SRC_TILE_FACE_ROW_IDX (defaults to @ref Field::Tile). */
        template <Field F = Field::Tile>
        constexpr __attribute__((always_inline)) hal::Operation set_src(const std::uint32_t value) const
        {
            return detail::encode_set<detail::Channel::Src, Tgt, F>(value);
        }

        /** @brief Encode a zero-reset of Src Tile, Face, and Row counters simultaneously (`Field::All`, `0`). */
        constexpr __attribute__((always_inline)) hal::Operation reset_src() const
        {
            return detail::encode_set<detail::Channel::Src, Tgt, Field::All>(0u);
        }

        /** @brief Encode an 18-bit linear Src Tile counter increment (`INC_SRC_TILE_FACE_ROW_IDX`, Tile only). */
        constexpr __attribute__((always_inline)) hal::Operation increment_src(const std::uint32_t delta) const
        {
            return detail::encode_checked_increment<detail::Channel::Src, Tgt>(delta);
        }

        /** @brief Encode a modular 18-bit backward Src Tile counter step (`(0 - amount) & TILE_IDX_MAX`). */
        constexpr __attribute__((always_inline)) hal::Operation decrement_src(const std::uint32_t amount) const
        {
            return detail::encode_checked_decrement<detail::Channel::Src, Tgt>(amount);
        }

        /** @brief Encode SET_DST_TILE_FACE_ROW_IDX (defaults to @ref Field::Tile). */
        template <Field F = Field::Tile>
        constexpr __attribute__((always_inline)) hal::Operation set_dst(const std::uint32_t value) const
        {
            return detail::encode_set<detail::Channel::Dst, Tgt, F>(value);
        }

        /** @brief Encode a zero-reset of Dst Tile, Face, and Row counters simultaneously (`Field::All`, `0`). */
        constexpr __attribute__((always_inline)) hal::Operation reset_dst() const
        {
            return detail::encode_set<detail::Channel::Dst, Tgt, Field::All>(0u);
        }

        /** @brief Encode an 18-bit linear Dst Tile counter increment (`INC_DST_TILE_FACE_ROW_IDX`, Tile only). */
        constexpr __attribute__((always_inline)) hal::Operation increment_dst(const std::uint32_t delta) const
        {
            return detail::encode_checked_increment<detail::Channel::Dst, Tgt>(delta);
        }

        /** @brief Encode a modular 18-bit backward Dst Tile counter step (`(0 - amount) & TILE_IDX_MAX`). */
        constexpr __attribute__((always_inline)) hal::Operation decrement_dst(const std::uint32_t amount) const
        {
            return detail::encode_checked_decrement<detail::Channel::Dst, Tgt>(amount);
        }
    };

    /** @brief Return an encoding view for @p Tgt. */
    constexpr Operations operation() const
    {
        return {};
    }

    /** @brief Issue SET_SRC_TILE_FACE_ROW_IDX (defaults to @ref Field::Tile). */
    template <Field F = Field::Tile>
    inline __attribute__((always_inline)) void set_src(const std::uint32_t value) const
    {
        hal::run(Operations {}.template set_src<F>(value));
    }

    /** @brief Reset Src Tile, Face, and Row counters to 0 for @p Tgt. */
    inline __attribute__((always_inline)) void reset_src() const
    {
        hal::detail::run_immediate<Operations {}.reset_src()>();
    }

    /** @brief Increment the 18-bit Src Tile counter for @p Tgt by @p delta. */
    inline __attribute__((always_inline)) void increment_src(const std::uint32_t delta) const
    {
        hal::run(Operations {}.increment_src(delta));
    }

    /** @brief Step the 18-bit Src Tile counter backward by @p amount (modulo `2^18`). */
    inline __attribute__((always_inline)) void decrement_src(const std::uint32_t amount) const
    {
        hal::run(Operations {}.decrement_src(amount));
    }

    /** @brief Issue SET_DST_TILE_FACE_ROW_IDX (defaults to @ref Field::Tile). */
    template <Field F = Field::Tile>
    inline __attribute__((always_inline)) void set_dst(const std::uint32_t value) const
    {
        hal::run(Operations {}.template set_dst<F>(value));
    }

    /** @brief Reset Dst Tile, Face, and Row counters to 0 for @p Tgt. */
    inline __attribute__((always_inline)) void reset_dst() const
    {
        hal::detail::run_immediate<Operations {}.reset_dst()>();
    }

    /** @brief Increment the 18-bit Dst Tile counter for @p Tgt by @p delta. */
    inline __attribute__((always_inline)) void increment_dst(const std::uint32_t delta) const
    {
        hal::run(Operations {}.increment_dst(delta));
    }

    /** @brief Step the 18-bit Dst Tile counter backward by @p amount (modulo `2^18`). */
    inline __attribute__((always_inline)) void decrement_dst(const std::uint32_t amount) const
    {
        hal::run(Operations {}.decrement_dst(amount));
    }

    /**
     * @brief Reset both Src and Dst Tile, Face, and Row counters to 0 for @p Tgt.
     *
     * Issues `reset_src()` followed by `reset_dst()` (two instructions; not exposed on
     * @ref Operations since a `hal::Operation` encodes a single instruction).
     */
    inline __attribute__((always_inline)) void reset() const
    {
        reset_src();
        reset_dst();
    }
};

/** @brief Generic accessor for counter handle @p Tgt. */
template <Target Tgt>
inline constexpr Handle<Tgt> handle {};

/** @brief Broadcast counter handle targeting all three unpackers (`Unpacker0..2`). */
inline constexpr Handle<Target::AllUnpackers> AllUnpackers {};

/** @brief Broadcast counter handle targeting both packers (`Packer0..1`). */
inline constexpr Handle<Target::AllPackers> AllPackers {};

/** @brief Broadcast counter handle targeting all five TDMA engines (`Unpacker0..2` and `Packer0..1`). */
inline constexpr Handle<Target::All> All {};

} // namespace hal::tdma::counters
