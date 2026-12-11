// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "llk_kernel_flags.h"
#include "llk_kernel_formats.h"

namespace ckernel {

/**
 * @brief Whether the kernel has one input and one output CB of Float16_b, integer (Int32 / UInt32) CBs aside.
 */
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

// Use after the JIT descriptors: a half-sync 16-bit DEST copy of one Float16_b input to one output, whose pack runs as its unpacker
// reads the next tile. The program factory says the kernel copies (LLK_COPY_KERNEL_HINT); a true key only keeps main's code (late
// pack start, no early unpack poll), which is correct for any kernel, so a wrong hint costs speed only.
#define LLK_COPY_KERNEL \
    (LLK_COPY_KERNEL_HINT && !DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncHalf && ::ckernel::llk_copy16_cbs(unpack_src_format))
