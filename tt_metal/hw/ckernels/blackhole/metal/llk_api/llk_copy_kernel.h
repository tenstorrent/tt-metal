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

// Use after the JIT descriptors: true for a program the unary factory lists (LLK_COPY_KERNEL_HINT) whose DEST is half-sync 16-bit and
// whose CBs are one Float16_b input and one output, the shape of a copy whose pack runs as its unpacker reads the next tile. The key
// does not say that the kernel copies: the factory also lists three kernels that do math. A true key only keeps main's code (late pack
// start, no early unpack poll), which is correct for any kernel. A reader may use the key only to choose main's form, never a path
// that is valid for a copy alone.
#define LLK_COPY_KERNEL \
    (LLK_COPY_KERNEL_HINT && !DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncHalf && ::ckernel::llk_copy16_cbs(unpack_src_format))
