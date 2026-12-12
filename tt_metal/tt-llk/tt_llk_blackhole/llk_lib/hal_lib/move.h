// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Matrix Unit row-move runs shared by the math kernels: hal_lib::move splits a contiguous run, described
// as a hal::move::Span, into the fewest instructions, and expands a Strided run whose two sides step by different
// amounts. A single move is one hal::move::Transfer issued with hal::fpu::MatrixUnit.transfer.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "hal/fpu.h"
#include "hal/move.h"

namespace hal_lib
{

/**
 * @brief A run of count row moves of one kind whose source and destination rows advance by their own strides, for
 *        the gapped or interleaved runs hal::move::Span cannot describe (a Span steps both sides by its block).
 *
 * Move i is first with from_row + i * from_stride and to_row + i * to_stride. Every move uses first.address_modifier
 * except the last, which uses final_address_modifier. The strides default to first.number_of_rows, a contiguous run.
 */
template <typename Source, typename Destination>
struct Strided
{
    hal::move::Transfer<Source, Destination> first;
    std::uint32_t count                         = 1;
    std::uint32_t from_stride                   = first.number_of_rows.value;
    std::uint32_t to_stride                     = first.number_of_rows.value;
    hal::AddressModifier final_address_modifier = first.address_modifier;
};

namespace detail
{
namespace mv = hal::move;

template <typename T>
inline constexpr bool is_strided = false;

template <typename Source, typename Destination>
inline constexpr bool is_strided<Strided<Source, Destination>> = true;

template <typename T>
inline constexpr bool is_span = false;

template <typename Source, typename Destination>
inline constexpr bool is_span<mv::Span<Source, Destination>> = true;

template <auto Run, std::size_t I>
constexpr auto strided_step()
{
    auto step = Run.first;
    step.from_row += static_cast<std::uint32_t>(I) * Run.from_stride;
    step.to_row += static_cast<std::uint32_t>(I) * Run.to_stride;
    if (I + 1 == Run.count)
    {
        step.address_modifier = Run.final_address_modifier;
    }
    return step;
}

template <auto Run, std::size_t... I>
inline __attribute__((always_inline)) void move_strided(std::index_sequence<I...>)
{
    (hal::fpu::MatrixUnit.transfer<strided_step<Run, I>()>(), ...);
}

// Largest rows one instruction of the pair moves: eight for MOVA2D and for a MOVB2D row broadcast, four otherwise.
constexpr bool broadcasts_rows(const mv::Broadcast broadcast)
{
    return broadcast == mv::Broadcast::Row || broadcast == mv::Broadcast::Scalar;
}

template <typename Source, typename Destination>
constexpr std::uint32_t big_block(const mv::Span<Source, Destination> span)
{
    if constexpr (std::is_same_v<Source, mv::SrcA>)
    {
        return 8u;
    }
    else if constexpr (std::is_same_v<Source, mv::SrcB> && std::is_same_v<Destination, mv::Dst>)
    {
        return broadcasts_rows(span.broadcast) ? 8u : 4u;
    }
    else
    {
        return 4u;
    }
}

// A row broadcast reads the same SrcB row for every block.
template <typename Source, typename Destination>
constexpr bool repeats_source_row(const mv::Span<Source, Destination> span)
{
    if constexpr (std::is_same_v<Source, mv::SrcB> && std::is_same_v<Destination, mv::Dst>)
    {
        return broadcasts_rows(span.broadcast);
    }
    else
    {
        return false;
    }
}

inline constexpr std::size_t MaxRunInstructions = 64;

struct Block
{
    std::uint32_t offset;
    std::uint32_t rows;
};

struct Plan
{
    std::array<Block, MaxRunInstructions> blocks {};
    std::size_t count = 0;
    bool complete     = false;
};

/**
 * Split a run into the fewest instructions: big blocks wherever one fits, single rows only to reach aligned rows or
 * for the remainder. A block move aligns both of its rows down to the block size, so a block is used only where the
 * source and target rows are both multiples of it. A row broadcast always moves eight rows per instruction and
 * re-reads one source row, so only its target row matters.
 */
template <typename Source, typename Destination>
constexpr Plan plan(const mv::Span<Source, Destination> span)
{
    Plan p;
    const std::uint32_t big   = big_block(span);
    const std::uint32_t total = span.rows.value;
    std::uint32_t offset      = 0;
    while (offset < total && p.count < MaxRunInstructions)
    {
        const bool aligned       = (repeats_source_row(span) || (span.from_row + offset) % big == 0u) && (span.to_row + offset) % big == 0u;
        const std::uint32_t rows = (total - offset >= big && aligned) || repeats_source_row(span) ? big : 1u;
        p.blocks[p.count++]      = Block {offset, rows};
        offset += rows;
    }
    p.complete = offset >= total;
    return p;
}

template <typename Source, typename Destination>
constexpr mv::Transfer<Source, Destination> block_transfer(const mv::Span<Source, Destination> span, const Block block, const bool last)
{
    mv::Transfer<Source, Destination> t {};
    t.from_row         = span.from_row + (repeats_source_row(span) ? 0u : block.offset);
    t.to_row           = span.to_row + block.offset;
    t.number_of_rows   = mv::RowCount {static_cast<std::uint16_t>(block.rows)};
    t.address_modifier = last ? span.final_address_modifier : span.address_modifier;
    if constexpr (std::is_same_v<Source, mv::SrcB> && std::is_same_v<Destination, mv::Dst>)
    {
        t.broadcast = span.broadcast;
    }
    if constexpr (std::is_same_v<Destination, mv::Dst>)
    {
        t.destination_32bit_low = span.destination_32bit_low;
    }
    if constexpr (std::is_same_v<Source, mv::Dst>)
    {
        t.source_32bit_low = span.source_32bit_low;
    }
    return t;
}

template <auto Run, std::size_t... I>
inline __attribute__((always_inline)) void move_run(std::index_sequence<I...>)
{
    constexpr Plan p = plan(Run);
    (hal::fpu::MatrixUnit.transfer<block_transfer(Run, p.blocks[I], I + 1 == p.count)>(), ...);
}
} // namespace detail

/**
 * @brief Issue a compile-time run of row moves.
 *
 * A hal::move::Span is a contiguous run split into the fewest instructions: blocks of eight (MOVA2D, MOVB2D row
 * broadcast) or four rows wherever one fits, single rows only to reach rows aligned to the block size on both sides
 * or for the remainder; 11 rows from Dst row 0 into SrcB row 16 are 4 + 4 + 1 + 1 + 1. Every instruction of a run
 * uses address_modifier except the last, which uses final_address_modifier. A Strided run is one instruction per
 * step.
 */
template <auto Options>
inline __attribute__((always_inline)) void move()
{
    if constexpr (detail::is_strided<std::remove_cv_t<decltype(Options)>>)
    {
        static_assert(Options.count >= 1, "a strided run moves at least once");
        detail::move_strided<Options>(std::make_index_sequence<Options.count> {});
    }
    else if constexpr (detail::is_span<std::remove_cv_t<decltype(Options)>>)
    {
        constexpr detail::Plan p = detail::plan(Options);
        static_assert(Options.rows.value >= 1, "a run moves at least one row");
        static_assert(!detail::repeats_source_row(Options) || Options.rows.value % 8u == 0u, "a row broadcast covers whole blocks of eight rows");
        static_assert(p.complete, "a run is at most 64 instructions");
        detail::move_run<Options>(std::make_index_sequence<p.count> {});
    }
    else
    {
        static_assert(
            detail::is_span<std::remove_cv_t<decltype(Options)>>,
            "hal_lib::move takes a run: a hal::move::Span or a Strided; issue one Transfer with hal::fpu::MatrixUnit.transfer");
    }
}

} // namespace hal_lib
