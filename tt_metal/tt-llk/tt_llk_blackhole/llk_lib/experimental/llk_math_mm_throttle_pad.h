// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Matmul throttle for the custom_mm family (custom_mm, compressed_custom_mm, sdpa_custom_mm, sdpa_custom_mm_reuse_dest_srcb).
//
// Like the standard matmul (run_throttled_sequence<L> in llk_math_matmul.h), this interleaves NOPs between the MVMULs
// inside the FPU replay buffer [replay_buf_offset .. replay_buf_offset + 15]. A 4-MVMUL tile fits in 16 slots at every
// level up to 6 (3 MVMULs + 12 NOPs = 15 entries, plus the 4th MVMUL from the MOP/caller or as entry 16), matching the
// standard sequence's per-MVMUL spacing and zero-RISC-V-loop-overhead execution:
//   level 1 ->  4/5  (80%), level 2 -> 4/6  (67%), level 3 -> 4/8  (50%),
//   level 4 ->  4/10 (40%), level 5 -> 4/12 (33%), level 6 -> 4/16 (25%).
// The level is the kernel's MM_THROTTLE define (set per op by throttle_mm_perf, or for every kernel by
// TT_MM_THROTTLE_PERF_GLOBAL); without it the unthrottled paths are unchanged.

#include <cstdint>

#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"

// Which variants throttle (bit set = throttle):
//   0x01 custom_mm, 0x02 compressed_custom_mm, 0x04 sdpa_custom_mm, 0x08 sdpa_custom_mm_reuse_dest_srcb,
//   0x10 custom_mm_reuse_dest_srcb, 0x20 face_compressed_mm, 0x40 hadamard, 0x80 sdpa_weighted_reduce.
// For bisecting; all enabled by default.
#ifndef LLK_MM_PAD_MASK
#define LLK_MM_PAD_MASK 0xFF
#endif

namespace ckernel
{

inline constexpr int llk_mm_throttle_level()
{
#if defined(MM_THROTTLE) && (MM_THROTTLE > 0)
    static_assert(MM_THROTTLE <= 6, "MM_THROTTLE must be in [0, 6]");
    return MM_THROTTLE;
#else
    return 0;
#endif
}

template <std::uint32_t variant_bit>
inline constexpr bool llk_mm_throttle_enabled()
{
    return (llk_mm_throttle_level() > 0) && ((LLK_MM_PAD_MASK & variant_bit) != 0);
}

// Replay length of the interleaved 3-MVMUL sequence (the 4th MVMUL is issued by the MOP / caller or as slot 16).
inline constexpr std::uint32_t llk_mm_throttle_3mvmul_replay_len()
{
    constexpr int level = llk_mm_throttle_level();
    return level == 1 ? 4 : level == 2 ? 5 : level == 3 ? 7 : level == 4 ? 9 : level == 5 ? 11 : level == 6 ? 15 : 3;
}

/**
 * @brief Emit the 3-MVMUL custom_mm core (ADDR_MOD_0, ADDR_MOD_1, ADDR_MOD_0) with per-MVMUL interleaved NOPs
 *        for recording into the FPU replay buffer.
 */
inline void llk_mm_throttle_emit_3mvmul_sequence()
{
    constexpr int level = llk_mm_throttle_level();
    if constexpr (level == 1)
    {
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    }
    else if constexpr (level == 2)
    {
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    }
    else if constexpr (level == 3)
    {
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_NOP;
    }
    else if constexpr (level == 4)
    {
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_NOP;
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_NOP;
        TTI_NOP;
    }
    else if constexpr (level == 5)
    {
        TTI_NOP;
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_NOP;
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_NOP;
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_NOP;
        TTI_NOP;
    }
    else if constexpr (level == 6)
    {
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
    }
    else
    {
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    }
}

} // namespace ckernel
