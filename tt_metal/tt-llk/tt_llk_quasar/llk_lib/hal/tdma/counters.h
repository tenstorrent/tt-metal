// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "../unpack/types.h"
#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "../utils/validate.h"
#include "ckernel_ops.h"

/**
 * @brief Quasar TDMA Src/Dst Tile, Face (Z), and Row (Y) index counter operations.
 *
 * Encodes and issues SET_{SRC,DST}_TILE_FACE_ROW_IDX and INC_{SRC,DST}_TILE_FACE_ROW_IDX.
 *
 * All operations accept @ref Target, @ref hal::unpack::Engine, or @ref hal::unpack::Destination
 * directly as the `TargetEng` template parameter so templated unpacker code needs no explicit
 * conversion (`hal::unpack::Destination::Dest` routes to `Target::Unpacker0`, never `Packer0`).
 *
 * Hardware counter widths and encoding constraints:
 * - @ref Field::Tile: 18-bit unsigned wrapping counter (`0..TILE_IDX_MAX`).
 * - @ref Field::Face (also Z-counter for Tilize/Untilize), @ref Field::Row (Y-counter), and
 *   @ref Field::All: 11-bit on SET (`0..FACE_ROW_IDX_MAX`).
 * - @ref increment_src / @ref increment_dst / @ref decrement_src / @ref decrement_dst target
 *   @ref Field::Tile only: INC on Face/Row/All uses power-of-2 exponent encoding and ignores
 *   engine selection (incrementing all 5 TDMA engines regardless of @ref Target).
 *
 * @note Pipeline ordering (no ADDRMOD -> UNPACR/PACR interlock): unlike Blackhole's SETADC/INCADC
 *       which commit at issue, Quasar SET/INC_*_TILE_FACE_ROW_IDX execute on the ADDRMOD path
 *       behind a round-robin thread arbiter, while UNPACR and PACR take separate per-engine
 *       instruction pipelines. Hardware stalls an ADDRMOD op behind an older in-flight
 *       UNPACR/PACR targeting the same engine from the same thread, but does not interlock a
 *       subsequent UNPACR/PACR behind an in-flight ADDRMOD counter update. Direct `set_*` /
 *       `reset_*` / `increment_*` / `decrement_*` issued immediately before a raw UNPACR/PACR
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

/** @brief Return whether @p target is a valid 3-bit TDMA counter target selection. */
constexpr bool is_valid(const Target target)
{
    return hal::to_underlying(target) <= hal::to_underlying(Target::All);
}

/** @brief Return whether @p field is Tile, Face, Row, or All. */
constexpr bool is_valid(const Field field)
{
    return hal::to_underlying(field) <= hal::to_underlying(Field::All);
}

/** @brief Maximum value accepted by SET for @p field (`0x3ffff` for Tile, `0x7ff` otherwise). */
constexpr std::uint32_t max_set_value(const Field field)
{
    hal::detail::require(is_valid(field), "TDMA counter Field must be Tile, Face, Row, or All");
    return field == Field::Tile ? TILE_IDX_MAX : FACE_ROW_IDX_MAX;
}

namespace detail
{

enum class Channel : std::uint8_t
{
    Src = 0u,
    Dst = 1u,
};

template <auto TargetEng>
constexpr std::uint32_t target_bits()
{
    using T = std::remove_cv_t<decltype(TargetEng)>;
    if constexpr (std::is_same_v<T, Target>)
    {
        static_assert(is_valid(TargetEng), "TDMA counter Target must be in [Unpacker0, All]");
        return hal::to_underlying(TargetEng);
    }
    else if constexpr (std::is_same_v<T, hal::unpack::Engine>)
    {
        static_assert(hal::unpack::detail::is_valid(TargetEng), "Unpack Engine must be Unpacker0, Unpacker1, or Unpacker2");
        return hal::to_underlying(TargetEng);
    }
    else if constexpr (std::is_same_v<T, hal::unpack::Destination>)
    {
        static_assert(hal::unpack::detail::is_valid(TargetEng), "Unpack Destination must be SrcA, SrcB, SrcS, or Dest");
        return hal::to_underlying(hal::unpack::engine_of(TargetEng));
    }
    else
    {
        static_assert(
            std::is_same_v<T, Target> || std::is_same_v<T, hal::unpack::Engine> || std::is_same_v<T, hal::unpack::Destination>,
            "TDMA counter target must be hal::tdma::counters::Target, hal::unpack::Engine, or hal::unpack::Destination");
        return 0u;
    }
}

template <Channel Ch, auto TargetEng, Field F>
constexpr hal::Operation encode_set(const std::uint32_t value)
{
    static_assert(is_valid(F), "TDMA counter Field must be Tile, Face, Row, or All");
    constexpr std::uint32_t limit = max_set_value(F);
    hal::detail::require(value <= limit, "TDMA counter SET value exceeds hardware counter width (18b for Tile, 11b for Face/Row/All)");

    constexpr std::uint32_t field_bits  = hal::to_underlying(F);
    constexpr std::uint32_t engine_bits = target_bits<TargetEng>();
    if constexpr (Ch == Channel::Src)
    {
        return hal::detail::make_operation(TT_OP_SET_SRC_TILE_FACE_ROW_IDX(field_bits, engine_bits, value));
    }
    else
    {
        return hal::detail::make_operation(TT_OP_SET_DST_TILE_FACE_ROW_IDX(field_bits, engine_bits, value));
    }
}

template <Channel Ch, auto TargetEng>
constexpr hal::Operation encode_increment(const std::uint32_t delta)
{
    constexpr std::uint32_t field_bits  = hal::to_underlying(Field::Tile);
    constexpr std::uint32_t engine_bits = target_bits<TargetEng>();
    if constexpr (Ch == Channel::Src)
    {
        return hal::detail::make_operation(TT_OP_INC_SRC_TILE_FACE_ROW_IDX(field_bits, engine_bits, delta));
    }
    else
    {
        return hal::detail::make_operation(TT_OP_INC_DST_TILE_FACE_ROW_IDX(field_bits, engine_bits, delta));
    }
}

template <Channel Ch, auto TargetEng>
constexpr hal::Operation encode_checked_increment(const std::uint32_t delta)
{
    hal::detail::require(delta <= TILE_IDX_MAX, "TDMA tile counter increment must fit in 18 bits (<= TILE_IDX_MAX)");
    return encode_increment<Ch, TargetEng>(delta);
}

template <Channel Ch, auto TargetEng>
constexpr hal::Operation encode_checked_decrement(const std::uint32_t amount)
{
    hal::detail::require(amount <= TILE_IDX_MAX, "TDMA tile counter decrement must fit in 18 bits (<= TILE_IDX_MAX)");
    return encode_increment<Ch, TargetEng>((0u - amount) & TILE_IDX_MAX);
}

} // namespace detail

// ---------------- Src counters ----------------

/** @brief Encode SET_SRC_TILE_FACE_ROW_IDX (defaults to @ref Field::Tile). */
template <auto TargetEng, Field F = Field::Tile>
constexpr __attribute__((always_inline)) hal::Operation set_src_operation(const std::uint32_t value)
{
    return detail::encode_set<detail::Channel::Src, TargetEng, F>(value);
}

/** @brief Issue SET_SRC_TILE_FACE_ROW_IDX (defaults to @ref Field::Tile). */
template <auto TargetEng, Field F = Field::Tile>
inline __attribute__((always_inline)) void set_src(const std::uint32_t value)
{
    hal::run(set_src_operation<TargetEng, F>(value));
}

/** @brief Encode a zero-reset of Src Tile, Face, and Row counters simultaneously (`Field::All`, `0`). */
template <auto TargetEng>
constexpr __attribute__((always_inline)) hal::Operation reset_src_operation()
{
    return set_src_operation<TargetEng, Field::All>(0u);
}

/** @brief Reset Src Tile, Face, and Row counters to 0 for @p TargetEng. */
template <auto TargetEng>
inline __attribute__((always_inline)) void reset_src()
{
    hal::detail::run_immediate<reset_src_operation<TargetEng>()>();
}

/** @brief Encode an 18-bit linear Src Tile counter increment (INC_SRC_TILE_FACE_ROW_IDX, Tile only). */
template <auto TargetEng>
constexpr __attribute__((always_inline)) hal::Operation increment_src_operation(const std::uint32_t delta)
{
    return detail::encode_checked_increment<detail::Channel::Src, TargetEng>(delta);
}

/** @brief Increment the 18-bit Src Tile counter for @p TargetEng by @p delta. */
template <auto TargetEng>
inline __attribute__((always_inline)) void increment_src(const std::uint32_t delta)
{
    hal::run(increment_src_operation<TargetEng>(delta));
}

/** @brief Encode a modular 18-bit backward Src Tile counter step (`(0 - amount) & TILE_IDX_MAX`). */
template <auto TargetEng>
constexpr __attribute__((always_inline)) hal::Operation decrement_src_operation(const std::uint32_t amount)
{
    return detail::encode_checked_decrement<detail::Channel::Src, TargetEng>(amount);
}

/** @brief Step the 18-bit Src Tile counter backward by @p amount (modulo `2^18`). */
template <auto TargetEng>
inline __attribute__((always_inline)) void decrement_src(const std::uint32_t amount)
{
    hal::run(decrement_src_operation<TargetEng>(amount));
}

// ---------------- Dst counters ----------------

/** @brief Encode SET_DST_TILE_FACE_ROW_IDX (defaults to @ref Field::Tile). */
template <auto TargetEng, Field F = Field::Tile>
constexpr __attribute__((always_inline)) hal::Operation set_dst_operation(const std::uint32_t value)
{
    return detail::encode_set<detail::Channel::Dst, TargetEng, F>(value);
}

/** @brief Issue SET_DST_TILE_FACE_ROW_IDX (defaults to @ref Field::Tile). */
template <auto TargetEng, Field F = Field::Tile>
inline __attribute__((always_inline)) void set_dst(const std::uint32_t value)
{
    hal::run(set_dst_operation<TargetEng, F>(value));
}

/** @brief Encode a zero-reset of Dst Tile, Face, and Row counters simultaneously (`Field::All`, `0`). */
template <auto TargetEng>
constexpr __attribute__((always_inline)) hal::Operation reset_dst_operation()
{
    return set_dst_operation<TargetEng, Field::All>(0u);
}

/** @brief Reset Dst Tile, Face, and Row counters to 0 for @p TargetEng. */
template <auto TargetEng>
inline __attribute__((always_inline)) void reset_dst()
{
    hal::detail::run_immediate<reset_dst_operation<TargetEng>()>();
}

/** @brief Encode an 18-bit linear Dst Tile counter increment (INC_DST_TILE_FACE_ROW_IDX, Tile only). */
template <auto TargetEng>
constexpr __attribute__((always_inline)) hal::Operation increment_dst_operation(const std::uint32_t delta)
{
    return detail::encode_checked_increment<detail::Channel::Dst, TargetEng>(delta);
}

/** @brief Increment the 18-bit Dst Tile counter for @p TargetEng by @p delta. */
template <auto TargetEng>
inline __attribute__((always_inline)) void increment_dst(const std::uint32_t delta)
{
    hal::run(increment_dst_operation<TargetEng>(delta));
}

/** @brief Encode a modular 18-bit backward Dst Tile counter step (`(0 - amount) & TILE_IDX_MAX`). */
template <auto TargetEng>
constexpr __attribute__((always_inline)) hal::Operation decrement_dst_operation(const std::uint32_t amount)
{
    return detail::encode_checked_decrement<detail::Channel::Dst, TargetEng>(amount);
}

/** @brief Step the 18-bit Dst Tile counter backward by @p amount (modulo `2^18`). */
template <auto TargetEng>
inline __attribute__((always_inline)) void decrement_dst(const std::uint32_t amount)
{
    hal::run(decrement_dst_operation<TargetEng>(amount));
}

} // namespace hal::tdma::counters
