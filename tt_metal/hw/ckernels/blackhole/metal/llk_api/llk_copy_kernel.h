// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "llk_size_mode.h"

namespace ckernel {

// One input and one output CB of Float16_b, integer (Int32 / UInt32) CBs aside
template <std::size_t n, typename T>
constexpr bool llk_copy16_cbs(const T (&formats)[n]) {
    std::uint32_t count = 0;
    for (std::size_t i = 0; i < n; i++) {
        if (llk_format_is(formats[i], DataFormat::Invalid) || llk_int32_format(formats[i])) {
            continue;
        }
        if (!llk_format_is(formats[i], DataFormat::Float16_b)) {
            return false;
        }
        count++;
    }
    return count == 2;
}

}  // namespace ckernel

#define LLK_COPY_KERNEL_STR_(...) #__VA_ARGS__
#define LLK_COPY_KERNEL_STR(x) LLK_COPY_KERNEL_STR_(x)
// An empty SFPU chain: an identity or bitcast unary op copies tiles through with no math between unpack and pack. The
// hardswish, logsigmoid and lgamma ops get an empty chain too and run their math in their own kernels. A true key only keeps
// main's code (late pack start, no early unpack poll), which is correct for any kernel, so for them it costs speed only.
#if defined(SFPU_OP_CHAIN_0) && defined(SFPU_OP_CHAIN_0_FUNC_0)
#define LLK_SFPU_CHAIN_EMPTY (sizeof(LLK_COPY_KERNEL_STR(SFPU_OP_CHAIN_0_FUNC_0)) == 1)
#else
#define LLK_SFPU_CHAIN_EMPTY false
#endif

// Use after the JIT descriptors: a half-sync 16-bit DEST identity copy of one Float16_b input to one output, whose pack runs as
// its unpacker reads the next tile
#define LLK_COPY_KERNEL \
    (LLK_SFPU_CHAIN_EMPTY && !DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncHalf && ::ckernel::llk_copy16_cbs(unpack_src_format))
