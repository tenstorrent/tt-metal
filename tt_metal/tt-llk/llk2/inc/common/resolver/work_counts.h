// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The run-time counts of a call: each of the Work's three counts is a ct (Fixed, the value in the type) or an rt
// read from the tensor that holds it, checked against the Work's bound. Empty when every size is compile time.

#include <cstdint>
#include <type_traits>

#include "resolver/plan.h"
#include "tensor/tensor.h"
#include "wrapper/wrapper.h"

namespace llk
{

template <CountSource Src, std::uint32_t Bound>
using count_t = std::conditional_t<Src == CountSource::Fixed, ct<Bound>, rt<std::uint32_t>>;

template <Work W>
struct WorkCounts
{
    count_t<W.rows_from, W.tile_rows> rows;
    count_t<W.cols_from, W.tile_cols> cols;
    count_t<W.k_from, W.k_tiles> k;
};

template <CountSource Src, std::uint32_t Bound, class T0, class T1>
constexpr count_t<Src, Bound> read_count(const T0& in0, const T1& in1)
{
    if constexpr (Src == CountSource::Fixed)
    {
        return {};
    }
    else
    {
        std::uint32_t n = 0;
        if constexpr (Src == CountSource::In0TileY)
        {
            n = size_of(in0, TileY);
        }
        else if constexpr (Src == CountSource::In0TileX)
        {
            n = size_of(in0, TileX);
        }
        else if constexpr (Src == CountSource::In1TileY)
        {
            n = size_of(in1, TileY);
        }
        else
        {
            n = size_of(in1, TileX);
        }
        LLK2_ASSERT(n >= 1 && n <= Bound, "a run-time count is 1 .. its bound");
        return rt<std::uint32_t> {n};
    }
}

template <Work W, class T0, class T1>
constexpr WorkCounts<W> work_counts(const T0& in0, const T1& in1)
{
    return WorkCounts<W> {
        read_count<W.rows_from, W.tile_rows>(in0, in1), read_count<W.cols_from, W.tile_cols>(in0, in1), read_count<W.k_from, W.k_tiles>(in0, in1)};
}

// The count a walk loop runs to (UnpackWalk's steps_of, runs_of, tiles_of): one of the call's counts, kept a ct
// when it is compile time; Fixed is the walk's own number.
template <WorkCount Of, std::uint32_t Fixed, class Counts>
constexpr auto walk_count(const Counts& counts)
{
    if constexpr (Of == WorkCount::Rows)
    {
        return counts.rows;
    }
    else if constexpr (Of == WorkCount::Cols)
    {
        return counts.cols;
    }
    else if constexpr (Of == WorkCount::K)
    {
        return counts.k;
    }
    else if constexpr (Of == WorkCount::RowsTimesCols)
    {
        return value(counts.rows) * value(counts.cols);
    }
    else
    {
        return ct<Fixed> {};
    }
}

} // namespace llk
