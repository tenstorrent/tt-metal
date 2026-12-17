// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "../rwc/types.h"
#include "../utils/helpers.h"
#include "../utils/register_geometry.h"
#include "../utils/validate.h"

namespace hal::move
{

/** @brief Maximum rows moved by one FPU `MOV*` instruction (`8` on base Quasar, `4` on 4-row variants). */
inline constexpr std::uint32_t MAX_TRANSFER_ROWS = hal::register_geometry::FPU_MATH_ROWS;
static_assert(MAX_TRANSFER_ROWS == 4u || MAX_TRANSFER_ROWS == 8u, "hal::move supports MATH_ROWS of 4 or 8");

/** @brief Rows per 16x16 register face. */
inline constexpr std::uint32_t ROWS_PER_FACE = hal::register_geometry::ROWS_PER_FACE;

/** @brief Total 16-row faces in 16-bit Dest (`0..63`). */
inline constexpr std::uint32_t DEST_FACES = hal::register_geometry::DEST_FACES_16B;

/** @brief Maximum standard source-bank row index (`0..63`; excludes extended 128-row addressing). */
inline constexpr std::uint32_t SRC_ROW_MAX = hal::register_geometry::SRC_BANK_ROWS - 1u;

/** @brief Maximum 16-bit Dest row index (`0..1023`). */
inline constexpr std::uint32_t DEST_ROW_MAX_16B = hal::register_geometry::DEST_ROWS_16B - 1u;

/** @brief Maximum 32-bit Dest row index (`0..511`). */
inline constexpr std::uint32_t DEST_ROW_MAX_32B = hal::register_geometry::DEST_ROWS_32B - 1u;

/** @brief 10-bit wrap mask for signed counter-relative Dest offsets (`0x3ff`). */
inline constexpr std::uint32_t DEST_RELATIVE_ROW_MASK = hal::register_geometry::DEST_COUNTER_MASK;

/** @brief Signed magnitude limit for 10-bit counter-relative Dest offsets (`<-512..511>`). */
inline constexpr std::int32_t DEST_ROW_OFFSET_LIMIT = static_cast<std::int32_t>((DEST_RELATIVE_ROW_MASK + 1u) / 2u);

/**
 * @brief Select Dest row bounds and the 32-bit low-half bit (`dest_32b_lo`).
 *
 * - `Normal16`: 16-bit Dest (`0..1023`, `dest_32b_lo = 0`).
 * - `Normal32`: 32-bit Dest (`0..511`, `dest_32b_lo = 0`; normal format path, not a raw hi16 transfer).
 * - `Low32`: 32-bit Dest low 16-bit extension half (`0..511`, `dest_32b_lo = 1`).
 */
enum class DestAccess : std::uint8_t
{
    Normal16 = 0u,
    Normal32 = 1u,
    Low32    = 2u,
};

/** @brief Number of rows moved by a @ref Transfer or covered by a @ref Span. */
struct RowCount
{
    std::uint16_t value;
};

namespace rows
{

inline constexpr RowCount One {1u};
inline constexpr RowCount Four {4u};
inline constexpr RowCount Eight {8u};
inline constexpr RowCount Face {16u};

/** @brief Return the row count of @p count whole 16-row faces (`1..64`). */
[[nodiscard]] inline constexpr __attribute__((always_inline)) RowCount faces(const std::uint32_t count)
{
    hal::detail::require(count >= 1u && count <= DEST_FACES, "face count must be in [1, 64]");
    return RowCount {static_cast<std::uint16_t>(count * ROWS_PER_FACE)};
}

} // namespace rows

class FaceIndex;

/** @brief Select a register face (`0..63`); e.g. `face(2)` or `face(2).row(4)`. */
[[nodiscard]] inline constexpr __attribute__((always_inline)) FaceIndex face(std::uint32_t index);

/** @brief Validated 16-row face handle constructed via @ref face; converts to @ref SrcRow / @ref DestRow. */
class FaceIndex
{
public:
    /** @brief Return the first row index of this face (`face * 16`). */
    [[nodiscard]] constexpr std::uint32_t first_row() const
    {
        return face_ * ROWS_PER_FACE;
    }

    /** @brief Return one row within this face (`face * 16 + row`, `row` in `[0, 15]`). */
    [[nodiscard]] inline constexpr __attribute__((always_inline)) std::uint32_t row(const std::uint32_t row) const
    {
        hal::detail::require(row < ROWS_PER_FACE, "row within a face must be in [0, 15]");
        return face_ * ROWS_PER_FACE + row;
    }

private:
    explicit constexpr FaceIndex(const std::uint32_t face) : face_(face)
    {
    }

    std::uint32_t face_;

    friend constexpr FaceIndex face(std::uint32_t index);
};

[[nodiscard]] inline constexpr __attribute__((always_inline)) FaceIndex face(const std::uint32_t index)
{
    hal::detail::require(index < DEST_FACES, "face index must be in [0, 63]");
    return FaceIndex {index};
}

/** @brief Source-bank (`SrcA` / `SrcB`) immediate row offset (`0..63`). */
struct SrcRow
{
    std::uint32_t value = 0u;

    constexpr SrcRow() = default;

    constexpr __attribute__((always_inline)) SrcRow(const std::uint32_t row) : value(row)
    {
    }

    constexpr __attribute__((always_inline)) SrcRow(const FaceIndex f) : value(f.first_row())
    {
    }
};

struct DestRow;

namespace detail
{
constexpr DestRow make_relative_dest_row(std::uint32_t masked_row);
} // namespace detail

/**
 * @brief Dest immediate row offset (`0..1023` in 16-bit mode, `0..511` in 32-bit mode).
 *
 * Construct counter-relative offsets via @ref relative_row (fields remain public for `-ftt-nttp`).
 */
struct DestRow
{
    std::uint32_t value = 0u;
    bool is_relative    = false;

    constexpr DestRow() = default;

    constexpr __attribute__((always_inline)) DestRow(const std::uint32_t row) : value(row), is_relative(false)
    {
    }

    constexpr __attribute__((always_inline)) DestRow(const FaceIndex f) : value(f.first_row()), is_relative(false)
    {
    }

private:
    constexpr __attribute__((always_inline)) DestRow(const std::uint32_t row, const bool relative) : value(row), is_relative(relative)
    {
    }

    friend constexpr DestRow detail::make_relative_dest_row(std::uint32_t masked_row);
};

namespace detail
{

constexpr DestRow make_relative_dest_row(const std::uint32_t masked_row)
{
    return DestRow {masked_row, true};
}

} // namespace detail

/** @brief Encode a compile-time signed 10-bit counter-relative Dest row offset (`<-512..511>`). */
template <std::int32_t Offset>
[[nodiscard]] constexpr DestRow relative_row()
{
    static_assert(Offset >= -DEST_ROW_OFFSET_LIMIT && Offset < DEST_ROW_OFFSET_LIMIT, "counter-relative Dest row offset must fit 10 signed bits (-512..511)");
    return detail::make_relative_dest_row(static_cast<std::uint32_t>(Offset) & DEST_RELATIVE_ROW_MASK);
}

/** @brief Encode a runtime signed 10-bit counter-relative Dest row offset (`<-512..511>`). */
[[nodiscard]] inline constexpr __attribute__((always_inline)) DestRow relative_row(const std::int32_t offset)
{
    hal::detail::require(
        offset >= -DEST_ROW_OFFSET_LIMIT && offset < DEST_ROW_OFFSET_LIMIT, "counter-relative Dest row offset must fit 10 signed bits (-512..511)");
    return detail::make_relative_dest_row(static_cast<std::uint32_t>(offset) & DEST_RELATIVE_ROW_MASK);
}

/** @brief SrcA register-file endpoint and immediate row location (`0..63`). */
struct SrcA
{
    SrcRow row {};
};

/** @brief SrcB register-file endpoint and immediate row location (`0..63`). */
struct SrcB
{
    SrcRow row {};
};

/** @brief Dest register-file endpoint, immediate row location, and addressing mode. */
struct Dest
{
    DestRow row {};
    DestAccess access = DestAccess::Normal16;
};

/**
 * @brief Select `MOVB2D` / `MOVDBGB2D` SrcB replication.
 *
 * - `None`: direct row copy.
 * - `Column0`: replicate column 0 of each moved row across all 16 columns.
 * - `Row`: replicate one SrcB row across Dest rows (4/8 rows per @ref Transfer; @ref Span lowers 1-row edges to `None`).
 * - `Scalar`: replicate column 0 of one SrcB row across Dest rows (4/8 rows per @ref Transfer; @ref Span lowers 1-row edges to `Column0`).
 */
enum class Broadcast : std::uint8_t
{
    None    = 0u,
    Column0 = 1u,
    Row     = 2u,
    Scalar  = 3u,
};

namespace detail
{

inline constexpr hal::rwc::AddrModId UNSET_ADDR_MOD = static_cast<hal::rwc::AddrModId>(0xffu);

} // namespace detail

/** @brief Structural optional @ref hal::rwc::AddrModId for `-ftt-nttp` descriptors (`std::optional` is non-structural in libstdc++). */
struct OptionalAddrMod
{
    hal::rwc::AddrModId value {};
    bool is_set = false;

    constexpr OptionalAddrMod() = default;

    template <typename T, std::enable_if_t<std::is_convertible_v<T, hal::rwc::AddrModId>, int> = 0>
    constexpr __attribute__((always_inline)) OptionalAddrMod(const T mod) : value(static_cast<hal::rwc::AddrModId>(mod)), is_set(true)
    {
    }

    constexpr bool operator==(const OptionalAddrMod& other) const
    {
        return is_set == other.is_set && (!is_set || value == other.value);
    }

    constexpr bool operator!=(const OptionalAddrMod& other) const
    {
        return !(*this == other);
    }
};

/** @brief Intermediate and optional final address modifiers for @ref Span (unset `final` reuses `intermediate`). */
struct Modifiers
{
    hal::rwc::AddrModId intermediate = detail::UNSET_ADDR_MOD;
    OptionalAddrMod final {};
};

namespace detail
{

template <typename T>
inline constexpr bool is_modifier_arg_v = std::is_same_v<std::decay_t<T>, Modifiers> || std::is_convertible_v<T, hal::rwc::AddrModId>;

constexpr Modifiers normalize(const Modifiers mods)
{
    return mods;
}

constexpr Modifiers normalize(const hal::rwc::AddrModId mod)
{
    return Modifiers {mod};
}

constexpr bool is_valid(const DestAccess access)
{
    return hal::to_underlying(access) <= hal::to_underlying(DestAccess::Low32);
}

constexpr bool is_32b_low(const DestAccess access)
{
    return access == DestAccess::Low32;
}

constexpr std::uint32_t dest_row_max(const DestAccess access)
{
    return (access == DestAccess::Normal16) ? DEST_ROW_MAX_16B : DEST_ROW_MAX_32B;
}

constexpr bool is_valid(const Broadcast broadcast)
{
    return hal::to_underlying(broadcast) <= hal::to_underlying(Broadcast::Scalar);
}

constexpr bool broadcasts_rows(const Broadcast broadcast)
{
    return broadcast == Broadcast::Row || broadcast == Broadcast::Scalar;
}

constexpr bool broadcasts_columns(const Broadcast broadcast)
{
    return broadcast == Broadcast::Column0 || broadcast == Broadcast::Scalar;
}

} // namespace detail

} // namespace hal::move
