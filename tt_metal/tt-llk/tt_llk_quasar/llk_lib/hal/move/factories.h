// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "span.h"

/**
 * @brief Planned multi-row moves: each factory exists as an issuer and as an `operation::` encoder.
 *
 * `hal::move::copy_rows<From, To, Rows, Mods>()` issues the planned `MOV*` instructions;
 * `hal::move::operation::copy_rows<From, To, Rows, Mods>()` returns them as a `hal::Sequence`
 * (its `count` is the instruction count) for `hal::sequence`, `hal::replay::record` or `hal::mop`.
 *
 * @tparam Mods is one `hal::rwc::AddrModId` or a @ref Modifiers intermediate/final pair. See `span.h`
 *         for the address-modifier contract.
 *
 * @code
 * namespace mv = hal::move; // `mod` is a bound `hal::rwc::AddrModId`
 * mv::copy_face<mv::SrcA {}, mv::Dest {}, mod>();
 * constexpr auto body = hal::sequence<mv::operation::transpose_face<mv::Dest {}, mv::SrcB {}, mod>()>;
 * @endcode
 */
namespace hal::move
{

namespace detail
{

template <typename From, typename To, typename M = Modifiers, std::enable_if_t<is_valid_route_v<From, To> && is_modifier_arg_v<M>, int> = 0>
constexpr Span<From, To> copy_span(const From from, const To to, const RowCount rows, const M mods)
{
    const Modifiers normalized = normalize(mods);
    return Span<From, To> {
        .from                   = from,
        .to                     = to,
        .rows                   = rows,
        .address_modifier       = normalized.intermediate,
        .final_address_modifier = normalized.final,
    };
}

template <typename M = Modifiers, std::enable_if_t<is_modifier_arg_v<M>, int> = 0>
constexpr Span<SrcB, Dest> broadcast_span(const SrcB from, const Dest to, const RowCount rows, const Broadcast broadcast, const M mods)
{
    const Modifiers normalized = normalize(mods);
    return Span<SrcB, Dest> {
        .from                   = from,
        .to                     = to,
        .rows                   = rows,
        .address_modifier       = normalized.intermediate,
        .final_address_modifier = normalized.final,
        .options                = {.broadcast = broadcast},
    };
}

template <typename M = Modifiers, std::enable_if_t<is_modifier_arg_v<M>, int> = 0>
constexpr Span<Dest, SrcB> transpose_span(const Dest from, const SrcB to, const RowCount rows, const M mods)
{
    const Modifiers normalized = normalize(mods);
    return Span<Dest, SrcB> {
        .from                   = from,
        .to                     = to,
        .rows                   = rows,
        .address_modifier       = normalized.intermediate,
        .final_address_modifier = normalized.final,
        .options                = {.transpose = true},
    };
}

} // namespace detail

/** @brief Encoders that return the planned `MOV*` instructions as a `hal::Sequence` without issuing them. */
namespace operation
{

/** @brief Encode a direct row copy between any supported register pair (`MOVA2D`, `MOVB2D`, `MOVD2A`, `MOVD2B`, `MOVB2A`). */
template <auto From, auto To, RowCount Rows, auto Mods>
[[nodiscard]] constexpr auto copy_rows()
{
    return detail::plan<detail::copy_span(From, To, Rows, Mods)>();
}

/** @brief Encode a 16-row face copy between any supported register pair. */
template <auto From, auto To, auto Mods>
[[nodiscard]] constexpr auto copy_face()
{
    return detail::plan<detail::copy_span(From, To, rows::Face, Mods)>();
}

/** @brief Encode a `MOVB2D` row broadcast replicating one `SrcB` row onto `Rows` `Dest` rows. */
template <SrcB From, Dest To, RowCount Rows, auto Mods>
[[nodiscard]] constexpr auto broadcast_row()
{
    return detail::plan<detail::broadcast_span(From, To, Rows, Broadcast::Row, Mods)>();
}

/** @brief Encode a `MOVB2D` column-0 broadcast replicating column 0 of each advancing `SrcB` row across 16 `Dest` columns. */
template <SrcB From, Dest To, RowCount Rows, auto Mods>
[[nodiscard]] constexpr auto broadcast_column0()
{
    return detail::plan<detail::broadcast_span(From, To, Rows, Broadcast::Column0, Mods)>();
}

/** @brief Encode a `MOVB2D` scalar broadcast replicating column 0 of one `SrcB` row across all 16 columns of `Rows` `Dest` rows. */
template <SrcB From, Dest To, RowCount Rows, auto Mods>
[[nodiscard]] constexpr auto broadcast_scalar()
{
    return detail::plan<detail::broadcast_span(From, To, Rows, Broadcast::Scalar, Mods)>();
}

/** @brief Encode a `MOVD2B` transpose from `Dest` into `SrcB` across `Rows` (partial face or whole faces). */
template <Dest From, SrcB To, RowCount Rows, auto Mods>
[[nodiscard]] constexpr auto transpose_rows()
{
    return detail::plan<detail::transpose_span(From, To, Rows, Mods)>();
}

/** @brief Encode a `MOVD2B` single-face (16x16) transpose from `Dest` into `SrcB`. */
template <Dest From, SrcB To, auto Mods>
[[nodiscard]] constexpr auto transpose_face()
{
    return detail::plan<detail::transpose_span(From, To, rows::Face, Mods)>();
}

} // namespace operation

/** @brief Issue a direct row copy between any supported register pair (`MOVA2D`, `MOVB2D`, `MOVD2A`, `MOVD2B`, `MOVB2A`). */
template <auto From, auto To, RowCount Rows, auto Mods>
inline __attribute__((always_inline)) void copy_rows()
{
    hal::run(operation::copy_rows<From, To, Rows, Mods>());
}

/** @brief Issue a 16-row face copy between any supported register pair. */
template <auto From, auto To, auto Mods>
inline __attribute__((always_inline)) void copy_face()
{
    hal::run(operation::copy_face<From, To, Mods>());
}

/** @brief Issue a `MOVB2D` row broadcast replicating one `SrcB` row onto `Rows` `Dest` rows. */
template <SrcB From, Dest To, RowCount Rows, auto Mods>
inline __attribute__((always_inline)) void broadcast_row()
{
    hal::run(operation::broadcast_row<From, To, Rows, Mods>());
}

/** @brief Issue a `MOVB2D` column-0 broadcast replicating column 0 of each advancing `SrcB` row across 16 `Dest` columns. */
template <SrcB From, Dest To, RowCount Rows, auto Mods>
inline __attribute__((always_inline)) void broadcast_column0()
{
    hal::run(operation::broadcast_column0<From, To, Rows, Mods>());
}

/** @brief Issue a `MOVB2D` scalar broadcast replicating column 0 of one `SrcB` row across all 16 columns of `Rows` `Dest` rows. */
template <SrcB From, Dest To, RowCount Rows, auto Mods>
inline __attribute__((always_inline)) void broadcast_scalar()
{
    hal::run(operation::broadcast_scalar<From, To, Rows, Mods>());
}

/** @brief Issue a `MOVD2B` transpose from `Dest` into `SrcB` across `Rows` (partial face or whole faces). */
template <Dest From, SrcB To, RowCount Rows, auto Mods>
inline __attribute__((always_inline)) void transpose_rows()
{
    hal::run(operation::transpose_rows<From, To, Rows, Mods>());
}

/** @brief Issue a `MOVD2B` single-face (16x16) transpose from `Dest` into `SrcB`. */
template <Dest From, SrcB To, auto Mods>
inline __attribute__((always_inline)) void transpose_face()
{
    hal::run(operation::transpose_face<From, To, Mods>());
}

} // namespace hal::move
