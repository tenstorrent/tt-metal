// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "llk_assert.h"
#include "llk_sfpu/ckernel_sfpu_srcs.h"
#include "sfpi.h"
#include "sfpu_impl.h"

// Test-only: the harness knows the SrcS format at runtime, a kernel knows it at compile time and names
// srcs_op_t<OP, LAYOUT> directly.
namespace ckernel::sfpu
{

// srcs_op_t with the impl IMPL names, or its default when IMPL is empty; an alias template cannot take the pack directly.
template <typename OP, sfpi::DataLayout LAYOUT, SfpuImpl... IMPL>
struct srcs_dispatch_op
{
    using type = srcs_op_t<OP, LAYOUT>;
};

template <typename OP, sfpi::DataLayout LAYOUT, SfpuImpl IMPL>
struct srcs_dispatch_op<OP, LAYOUT, IMPL>
{
    using type = srcs_op_t<OP, LAYOUT, IMPL>;
};

/**
 * @brief True when @p OP has a SrcS op type on @p LAYOUT: its math takes the layout (an I32 slice is sign-magnitude,
 *        @ref srcs_math_layout) and its result has the width of the input, the one width a SrcS kernel has.
 */
template <typename OP, sfpi::DataLayout LAYOUT>
constexpr bool srcs_op_takes_layout()
{
    constexpr sfpi::DataLayout math_layout = srcs_math_layout<LAYOUT>;
    if constexpr (op_takes_layout<OP, math_layout>)
    {
        constexpr sfpi::DataLayout out = op_out_layout<OP, math_layout>;
        return SrcsLayout<LAYOUT>::is_32bit == (out == sfpi::DataLayout::F32 || out == sfpi::DataLayout::I32 || out == sfpi::DataLayout::SM32);
    }
    else
    {
        return false;
    }
}

/**
 * @brief Call fn(op) with the SrcS op type of the op tag @p OP for the LAYOUT matching the runtime SrcS format,
 *        once outside the tile loop. Only the layouts OP takes are compiled in.
 *
 * @tparam OP: Op tag (ckernel::op).
 * @tparam IMPL: none for each layout's default (@ref srcs_default_impl), or one of Sfpi, LoadMacro, Tti for every layout.
 * @param unpack_S_dst_format: SrcS format the unpacker writes.
 * @param pack_S_src_format: SrcS format the packer reads; must equal unpack_S_dst_format.
 * @param fn: Callable taking the op type by value; use decltype(op)::init / run.
 */
template <typename OP, SfpuImpl... IMPL, typename Fn>
sfpi_inline void dispatch_sfpu_srcs_op(const DataFormat unpack_S_dst_format, const DataFormat pack_S_src_format, Fn&& fn)
{
    static_assert(sizeof...(IMPL) <= 1, "dispatch_sfpu_srcs_op takes at most one SfpuImpl");
    LLK_ASSERT(unpack_S_dst_format == pack_S_src_format, "SrcS ops require matching unpack destination and pack source formats");
    bool handled          = false;
    const auto try_layout = [&](auto op)
    {
        using Op = decltype(op);
        if (unpack_S_dst_format == Op::Layout::format)
        {
            fn(op);
            handled = true;
        }
    };
    if constexpr (srcs_op_takes_layout<OP, sfpi::DataLayout::F16a>())
    {
        try_layout(typename srcs_dispatch_op<OP, sfpi::DataLayout::F16a, IMPL...>::type {});
    }
    if constexpr (srcs_op_takes_layout<OP, sfpi::DataLayout::F16b>())
    {
        try_layout(typename srcs_dispatch_op<OP, sfpi::DataLayout::F16b, IMPL...>::type {});
    }
    if constexpr (srcs_op_takes_layout<OP, sfpi::DataLayout::F32>())
    {
        try_layout(typename srcs_dispatch_op<OP, sfpi::DataLayout::F32, IMPL...>::type {});
    }
    if constexpr (srcs_op_takes_layout<OP, sfpi::DataLayout::I32>())
    {
        try_layout(typename srcs_dispatch_op<OP, sfpi::DataLayout::I32, IMPL...>::type {});
    }
    LLK_ASSERT(handled, "SrcS format not supported by this op");
}

} // namespace ckernel::sfpu
