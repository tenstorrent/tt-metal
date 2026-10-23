// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace detail {

// Hit map of all_to_all_combine_untilize: one byte per (32-token block, local expert) block of the expert output, 1 if
// all_to_all_combine will read at least one of its rows. The last token block is partial when the token count is not a
// multiple of 32; its tile rows past the last token are padding. The token blocks are split evenly over the planner
// cores; planner p owns token blocks [p * BlocksPerPlanner, (p + 1) * BlocksPerPlanner) and writes them as one segment
// of SegmentBytes, token block major, so that each planner multicasts one contiguous range.
template <uint32_t NumLocalExperts, uint32_t TokenBlocks, uint32_t NumPlanners, uint32_t SegmentBytes>
struct HitMap {
    static constexpr uint32_t num_local_experts = NumLocalExperts;
    static constexpr uint32_t token_blocks = TokenBlocks;
    static constexpr uint32_t num_planners = NumPlanners;
    static constexpr uint32_t segment_bytes = SegmentBytes;
    static constexpr uint32_t blocks_per_planner = TokenBlocks / NumPlanners;
    static_assert(TokenBlocks % NumPlanners == 0, "token blocks must split evenly over the planners");
    static_assert(blocks_per_planner * NumLocalExperts <= SegmentBytes, "segment too small");

    // Byte of (token block local to planner, slot) within the planner's segment.
    static constexpr uint32_t segment_offset(uint32_t local_token_block, uint32_t slot) {
        return local_token_block * NumLocalExperts + slot;
    }
};

// The work is split into units of (hit block, width chunk). Units are numbered over the hit blocks in hit map order,
// chunk-minor, and dealt round-robin to the cores. The reader, compute and writer kernels of a core all walk this
// order, so they agree on which units the core owns. fn gets the block's expert slot, token block and chunk; the
// block's tile row in the expert output is slot * token_blocks + token block.
template <typename Map, uint32_t NumChunks, uint32_t NumCores, typename Fn>
inline void for_each_owned_unit(volatile tt_l1_ptr uint8_t* hit_map, const uint32_t core_idx, Fn&& fn) {
    uint32_t owner = 0;
    for (uint32_t planner = 0; planner < Map::num_planners; ++planner) {
        volatile tt_l1_ptr uint8_t* segment = hit_map + planner * Map::segment_bytes;
        for (uint32_t local_token_block = 0; local_token_block < Map::blocks_per_planner; ++local_token_block) {
            const uint32_t token_block = planner * Map::blocks_per_planner + local_token_block;
            for (uint32_t slot = 0; slot < Map::num_local_experts; ++slot) {
                if (segment[Map::segment_offset(local_token_block, slot)] == 0) {
                    continue;
                }
                for (uint32_t chunk = 0; chunk < NumChunks; ++chunk) {
                    if (owner == core_idx) {
                        fn(slot, token_block, chunk);
                    }
                    owner = owner + 1 == NumCores ? 0 : owner + 1;
                }
            }
        }
    }
}

}  // namespace detail
