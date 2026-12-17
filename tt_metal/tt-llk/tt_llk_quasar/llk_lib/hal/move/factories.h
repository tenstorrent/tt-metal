// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "span.h"

/** @brief Semantic `constexpr` factories returning standard @ref hal::move::Span descriptors. */
namespace hal::move
{

namespace detail
{

constexpr Span<SrcB, Dest> make_broadcast(const SrcB from, const Dest to, const RowCount rows, const Broadcast broadcast, const Modifiers mods)
{
    return Span<SrcB, Dest> {
        .from                   = from,
        .to                     = to,
        .rows                   = rows,
        .address_modifier       = mods.intermediate,
        .final_address_modifier = mods.final,
        .options                = {.broadcast = broadcast},
    };
}

} // namespace detail

/** @brief Build a direct row-copy @ref Span between any supported register pair (`MOVA2D`, `MOVB2D`, `MOVD2A`, `MOVD2B`, `MOVB2A`). */
template <typename From, typename To, typename M = Modifiers, std::enable_if_t<detail::is_valid_route_v<From, To> && detail::is_modifier_arg_v<M>, int> = 0>
[[nodiscard]] constexpr Span<From, To> copy_rows(const From from, const To to, const RowCount rows, const M mods)
{
    const Modifiers normalized = detail::normalize(mods);
    return Span<From, To> {
        .from                   = from,
        .to                     = to,
        .rows                   = rows,
        .address_modifier       = normalized.intermediate,
        .final_address_modifier = normalized.final,
    };
}

/** @brief Build a 16-row face-copy @ref Span between any supported register pair. */
template <typename From, typename To, typename M = Modifiers, std::enable_if_t<detail::is_valid_route_v<From, To> && detail::is_modifier_arg_v<M>, int> = 0>
[[nodiscard]] constexpr Span<From, To> copy_face(const From from, const To to, const M mods)
{
    return copy_rows(from, to, rows::Face, mods);
}

/** @brief Build a `MOVB2D` row-broadcast @ref Span replicating one `SrcB` row onto @p rows `Dest` rows. */
template <typename M = Modifiers, std::enable_if_t<detail::is_modifier_arg_v<M>, int> = 0>
[[nodiscard]] constexpr Span<SrcB, Dest> broadcast_row(const SrcB from, const Dest to, const RowCount rows, const M mods)
{
    return detail::make_broadcast(from, to, rows, Broadcast::Row, detail::normalize(mods));
}

/** @brief Build a `MOVB2D` column-0 broadcast @ref Span replicating column 0 of each advancing `SrcB` row across 16 `Dest` columns. */
template <typename M = Modifiers, std::enable_if_t<detail::is_modifier_arg_v<M>, int> = 0>
[[nodiscard]] constexpr Span<SrcB, Dest> broadcast_column0(const SrcB from, const Dest to, const RowCount rows, const M mods)
{
    return detail::make_broadcast(from, to, rows, Broadcast::Column0, detail::normalize(mods));
}

/** @brief Build a `MOVB2D` scalar-broadcast @ref Span replicating column 0 of one `SrcB` row across all 16 columns of @p rows `Dest` rows. */
template <typename M = Modifiers, std::enable_if_t<detail::is_modifier_arg_v<M>, int> = 0>
[[nodiscard]] constexpr Span<SrcB, Dest> broadcast_scalar(const SrcB from, const Dest to, const RowCount rows, const M mods)
{
    return detail::make_broadcast(from, to, rows, Broadcast::Scalar, detail::normalize(mods));
}

/** @brief Build a `MOVD2B` transposing @ref Span from `Dest` into `SrcB` across @p rows (partial face or whole faces). */
template <typename M = Modifiers, std::enable_if_t<detail::is_modifier_arg_v<M>, int> = 0>
[[nodiscard]] constexpr Span<Dest, SrcB> transpose_rows(const Dest from, const SrcB to, const RowCount rows, const M mods)
{
    const Modifiers normalized = detail::normalize(mods);
    return Span<Dest, SrcB> {
        .from                   = from,
        .to                     = to,
        .rows                   = rows,
        .address_modifier       = normalized.intermediate,
        .final_address_modifier = normalized.final,
        .options                = {.transpose = true},
    };
}

/** @brief Build a `MOVD2B` single-face (16x16) transposing @ref Span from `Dest` into `SrcB`. */
template <typename M = Modifiers, std::enable_if_t<detail::is_modifier_arg_v<M>, int> = 0>
[[nodiscard]] constexpr Span<Dest, SrcB> transpose_face(const Dest from, const SrcB to, const M mods)
{
    return transpose_rows(from, to, rows::Face, mods);
}

} // namespace hal::move
