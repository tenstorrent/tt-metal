// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Matmul throttle for the custom_mm family (custom_mm, compressed_custom_mm, sdpa_custom_mm, sdpa_custom_mm_reuse_dest_srcb).
//
// The standard matmul throttles by interleaving NOPs between MVMULs in its replay buffer (run_throttled_sequence<L>).
// The custom_mm family shares its replay buffer and address mods with the ops Blaze fuses around it, so instead of a
// second replay sequence it issues the same NOPs right after each group of MVMULs: the math thread's issue slots per
// MVMUL, and so the MVMUL throughput of a compute-bound loop, match the standard sequence's fraction of max at each
// level (1 -> 73%, 2 -> 67%, 3 -> 50%, 4 -> 40%, 5 -> 33%, 6 -> 25%). The level is the kernel's MM_THROTTLE define (set
// per op by throttle_mm_perf, or for every kernel by TT_MM_THROTTLE_PERF_GLOBAL); without it nothing is emitted.

#include <cstdint>

#include "ckernel_ops.h"

// Which variants pad (bit set = pad): 1 custom_mm, 2 compressed_custom_mm, 4 sdpa_custom_mm, 8 sdpa_custom_mm_reuse_dest_srcb.
// For bisecting; all four by default.
#ifndef LLK_MM_PAD_MASK
#define LLK_MM_PAD_MASK 0xF
#endif

namespace ckernel
{

// NOPs per 8 MVMULs at throttle level L: 8 / (8 + n) is the level's fraction of max MVMUL issue.
inline constexpr std::uint32_t llk_mm_throttle_nops_per_8_mvmul(const int level)
{
    return level == 1 ? 3 : level == 2 ? 4 : level == 3 ? 8 : level == 4 ? 12 : level == 5 ? 16 : level >= 6 ? 24 : 0;
}

/**
 * @brief Pad the math thread after @p n_mvmul MVMULs so they issue at the MM_THROTTLE level's fraction of max.
 * @tparam variant_bit: The caller's LLK_MM_PAD_MASK bit.
 * @param n_mvmul: MVMULs just issued (directly, by a replay or by a MOP run).
 */
template <std::uint32_t variant_bit>
inline void llk_mm_throttle_pad([[maybe_unused]] const std::uint32_t n_mvmul)
{
#if defined(MM_THROTTLE) && (MM_THROTTLE > 0)
    if constexpr ((LLK_MM_PAD_MASK & variant_bit) == 0)
    {
        return;
    }
    constexpr std::uint32_t nops_per_8 = llk_mm_throttle_nops_per_8_mvmul(MM_THROTTLE);
    const std::uint32_t n              = (n_mvmul * nops_per_8 + 7) / 8;
    for (std::uint32_t i = 0; i < n; i++)
    {
        TTI_NOP;
    }
#endif
}

} // namespace ckernel
