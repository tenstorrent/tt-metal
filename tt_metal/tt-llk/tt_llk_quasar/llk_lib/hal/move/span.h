// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "transfer.h"

/**
 * @brief Compile-time greedy multi-row move planner (`hal::move::Span`).
 *
 * @note Address-modifier contract (unverifiable from `AddrModId` alone):
 *       - `address_modifier` applies to every intermediate instruction and MUST keep traversal RWC
 *         counters stationary (use Layer 1 @ref hal::move::Transfer for counter-incrementing loops).
 *       - `final_address_modifier` defaults to `address_modifier` when unset and applies once to
 *         the final instruction.
 * @note Effective addressing: see `transfer.h` for alignment, non-wraparound, `SyncHalf` bank
 *       bounds, synchronization, and format rules. Additionally, `MOVD2B` transpose derives
 *       `start_col` from `(to.row + SrcB_RWC)[3:0]`, so face-relative transpose spans require a
 *       face-aligned `SrcB` RWC (and partial transposes require `(effective_srcb % 16) + rows <= 16`).
 */
namespace hal::move
{

/** @brief Compile-time run of rows lowered into consecutive @ref Transfer instructions. */
template <typename Source, typename Destination>
struct Span
{
    static_assert(detail::is_valid_route_v<Source, Destination>, "Unsupported hal::move endpoint pair");

    Source from {};
    Destination to {};
    RowCount rows {0u};
    hal::rwc::AddrModId address_modifier = detail::UNSET_ADDR_MOD;
    OptionalAddrMod final_address_modifier {};
    RouteOptions<Source, Destination> options {};
};

namespace detail
{

template <typename T>
inline constexpr bool is_span_v = false;

template <typename Source, typename Destination>
inline constexpr bool is_span_v<Span<Source, Destination>> = true;

template <typename T>
inline constexpr bool is_descriptor_v = is_transfer_v<T> || is_span_v<T>;

enum class PlanError : std::uint8_t
{
    None                  = 0u,
    InvalidDescriptor     = 1u,
    SourceOverflow        = 2u,
    DestinationOverflow   = 3u,
    InvalidTransposeRange = 4u,
    NoLegalTransfer       = 5u,
};

struct PlanMeta
{
    std::uint32_t count = 0u;
    PlanError error     = PlanError::None;
};

template <std::size_t Count>
struct EncodedPlan
{
    std::uint32_t ops[Count] {};
};

constexpr bool is_stationary_source(const RouteOptions<SrcB, Dest> options)
{
    return broadcasts_rows(options.broadcast);
}

template <typename Source, typename Destination>
constexpr bool is_stationary_source(const RouteOptions<Source, Destination>)
{
    return false;
}

// Lower 1-row Row/Scalar broadcast edges to None/Column0.
constexpr RouteOptions<SrcB, Dest> step_options(const RouteOptions<SrcB, Dest> options, const std::uint16_t width)
{
    if (width == 1u)
    {
        if (options.broadcast == Broadcast::Row)
        {
            return RouteOptions<SrcB, Dest> {.broadcast = Broadcast::None};
        }
        if (options.broadcast == Broadcast::Scalar)
        {
            return RouteOptions<SrcB, Dest> {.broadcast = Broadcast::Column0};
        }
    }
    return options;
}

template <typename Source, typename Destination>
constexpr RouteOptions<Source, Destination> step_options(const RouteOptions<Source, Destination> options, const std::uint16_t)
{
    return options;
}

constexpr bool endpoint_overflows(const SrcA e, const std::uint32_t count)
{
    return e.row.value > SRC_ROW_MAX || (e.row.value + count) > (SRC_ROW_MAX + 1u);
}

constexpr bool endpoint_overflows(const SrcB e, const std::uint32_t count)
{
    return e.row.value > SRC_ROW_MAX || (e.row.value + count) > (SRC_ROW_MAX + 1u);
}

constexpr bool endpoint_overflows(const Dest e, const std::uint32_t count)
{
    const std::uint32_t max_row = dest_row_max(e.access);
    if (e.row.is_relative)
    {
        return e.row.value > DEST_RELATIVE_ROW_MASK || count > (max_row + 1u);
    }
    return e.row.value > max_row || (e.row.value + count) > (max_row + 1u);
}

constexpr SrcA step_endpoint(const SrcA e, const std::uint32_t delta)
{
    return SrcA {SrcRow {e.row.value + delta}};
}

constexpr SrcB step_endpoint(const SrcB e, const std::uint32_t delta)
{
    return SrcB {SrcRow {e.row.value + delta}};
}

constexpr Dest step_endpoint(const Dest e, const std::uint32_t delta)
{
    return Dest {
        e.row.is_relative ? make_relative_dest_row((e.row.value + delta) & DEST_RELATIVE_ROW_MASK) : DestRow {e.row.value + delta},
        e.access,
    };
}

constexpr bool has_valid_transpose_range(const Span<Dest, SrcB>& span)
{
    if (!span.options.transpose)
    {
        return true;
    }
    const std::uint32_t start_col = span.to.row.value % ROWS_PER_FACE;
    if (span.rows.value <= ROWS_PER_FACE)
    {
        // Single-face partial transpose must stay within one 16-column transpose box.
        return (start_col + span.rows.value) <= ROWS_PER_FACE;
    }
    // Multi-face transpose requires face-aligned SrcB start and whole-face row counts.
    return start_col == 0u && (span.rows.value % ROWS_PER_FACE) == 0u;
}

template <typename Source, typename Destination>
constexpr bool has_valid_transpose_range(const Span<Source, Destination>&)
{
    return true;
}

template <typename Source, typename Destination, typename EmitFn>
constexpr PlanMeta walk_plan(const Span<Source, Destination>& span, EmitFn&& emit)
{
    const hal::rwc::AddrModId final_mod = span.final_address_modifier.is_set ? span.final_address_modifier.value : span.address_modifier;
    if (span.rows.value == 0u || !hal::rwc::detail::is_valid(span.address_modifier) || !hal::rwc::detail::is_valid(final_mod) || !has_valid_access(span.from) ||
        !has_valid_access(span.to) || !is_valid_options(span.options))
    {
        return PlanMeta {0u, PlanError::InvalidDescriptor};
    }

    const bool stationary_src = is_stationary_source(span.options);
    if (endpoint_overflows(span.from, stationary_src ? 1u : span.rows.value))
    {
        return PlanMeta {0u, PlanError::SourceOverflow};
    }
    if (endpoint_overflows(span.to, span.rows.value))
    {
        return PlanMeta {0u, PlanError::DestinationOverflow};
    }
    if (!has_valid_transpose_range(span))
    {
        return PlanMeta {0u, PlanError::InvalidTransposeRange};
    }

    constexpr std::uint16_t candidate_widths[3] = {8u, 4u, 1u};

    auto cur_from           = span.from;
    auto cur_to             = span.to;
    std::uint32_t remaining = span.rows.value;
    std::uint32_t count     = 0u;

    while (remaining > 0u)
    {
        Transfer<Source, Destination> chosen {};
        std::uint32_t chosen_width = 0u;

        for (const std::uint16_t w : candidate_widths)
        {
            if (w > MAX_TRANSFER_ROWS || w > remaining)
            {
                continue;
            }
            const hal::rwc::AddrModId mod = (remaining == w) ? final_mod : span.address_modifier;
            const Transfer<Source, Destination> cand {
                .from             = cur_from,
                .to               = cur_to,
                .rows             = RowCount {w},
                .address_modifier = mod,
                .options          = step_options(span.options, w),
            };
            if (validate(cand) == TransferError::None)
            {
                chosen       = cand;
                chosen_width = w;
                break;
            }
        }

        if (chosen_width == 0u)
        {
            return PlanMeta {0u, PlanError::NoLegalTransfer};
        }

        emit(count, chosen);
        ++count;
        remaining -= chosen_width;
        if (!stationary_src)
        {
            cur_from = step_endpoint(cur_from, chosen_width);
        }
        cur_to = step_endpoint(cur_to, chosen_width);
    }

    return PlanMeta {count, PlanError::None};
}

template <typename Source, typename Destination>
constexpr PlanMeta plan_meta(const Span<Source, Destination>& span)
{
    return walk_plan(span, [](std::uint32_t, const Transfer<Source, Destination>&) {});
}

template <std::size_t Count, typename Source, typename Destination>
constexpr EncodedPlan<Count> plan_ops(const Span<Source, Destination>& span)
{
    EncodedPlan<Count> encoded {};
    (void)walk_plan(span, [&encoded](const std::uint32_t index, const Transfer<Source, Destination>& op) { encoded.ops[index] = encode(op); });
    return encoded;
}

template <PlanMeta Meta>
constexpr bool check_plan()
{
    static_assert(Meta.error != PlanError::InvalidDescriptor, "Span must specify non-zero rows, valid address modifiers, and valid DestAccess/route options");
    static_assert(Meta.error != PlanError::SourceOverflow, "Span from.row + rows exceeds source register capacity");
    static_assert(Meta.error != PlanError::DestinationOverflow, "Span to.row + rows exceeds destination register capacity");
    static_assert(
        Meta.error != PlanError::InvalidTransposeRange,
        "MOVD2B transpose span must stay within one 16-row face (partial) or start face-aligned with a multiple of 16 rows (multi-face)");
    static_assert(Meta.error != PlanError::NoLegalTransfer, "Span cannot be decomposed into legal MOV instructions");
    return Meta.error == PlanError::None;
}

template <auto Descriptor, std::size_t... Is>
constexpr auto plan_sequence(std::index_sequence<Is...>)
{
    constexpr auto encoded = plan_ops<sizeof...(Is)>(Descriptor);
    return hal::Sequence<hal::detail::make_operation(encoded.ops[Is])...> {};
}

} // namespace detail

/** @brief Return the exact number of `MOV*` instructions @ref transfer<SpanDesc>() emits (e.g., for `hal::replay::record`). */
template <auto SpanDesc>
[[nodiscard]] constexpr std::enable_if_t<detail::is_span_v<std::remove_cv_t<decltype(SpanDesc)>>, std::uint32_t> instruction_count()
{
    constexpr detail::PlanMeta meta = detail::plan_meta(SpanDesc);
    if constexpr (detail::check_plan<meta>())
    {
        return meta.count;
    }
    return 0u;
}

/** @brief Lower the validated span to its ordered MOV operations. */
template <typename Source, typename Destination, Span<Source, Destination> Descriptor>
constexpr auto as_sequence(std::integral_constant<Span<Source, Destination>, Descriptor>)
{
    constexpr auto count = instruction_count<Descriptor>();
    return detail::plan_sequence<Descriptor>(std::make_index_sequence<count> {});
}

/** @brief Emit a compile-time @ref Span as immediate `MOV*` instructions. */
template <auto SpanDesc>
inline __attribute__((always_inline)) std::enable_if_t<detail::is_span_v<std::remove_cv_t<decltype(SpanDesc)>>> transfer()
{
    hal::run(hal::sequence<SpanDesc>);
}

/** @brief Return the total instruction count across two or more compile-time @ref Transfer / @ref Span descriptors. */
template <auto First, auto Second, auto... Rest>
[[nodiscard]] constexpr std::enable_if_t<
    detail::is_descriptor_v<std::remove_cv_t<decltype(First)>> && detail::is_descriptor_v<std::remove_cv_t<decltype(Second)>> &&
        (detail::is_descriptor_v<std::remove_cv_t<decltype(Rest)>> && ...),
    std::uint32_t>
instruction_count()
{
    return instruction_count<First>() + instruction_count<Second>() + (instruction_count<Rest>() + ... + 0u);
}

/** @brief Emit two or more compile-time @ref Transfer / @ref Span descriptors in order as immediate `MOV*` instructions. */
template <auto First, auto Second, auto... Rest>
inline __attribute__((always_inline)) std::enable_if_t<
    detail::is_descriptor_v<std::remove_cv_t<decltype(First)>> && detail::is_descriptor_v<std::remove_cv_t<decltype(Second)>> &&
    (detail::is_descriptor_v<std::remove_cv_t<decltype(Rest)>> && ...)>
transfer()
{
    hal::run(hal::sequence<First, Second, Rest...>);
}

} // namespace hal::move
