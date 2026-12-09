// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "kernels/aten_typecast_args.hpp"

// The Python planner (plan_work, range_group with RANGE_ORDER = "dram_column", core_segments with BANK_STAGGER,
// affinity_cores with BANK_AFFINITY on and AFFINITY_ROWS off). Knobs that the source only ever set one way are
// collapsed into the implementation; the tunables stay named constants there.
namespace ttnn::operations::aten_typecast::detail {

struct PlanInputs {
    uint32_t num_tiles = 0;               // x's page count (== the output's)
    CoreCoord grid;                       // device->compute_with_storage_grid_size()
    bool dram_input = false;              // x's buffer type is DRAM
    std::vector<CoreCoord> read_anchors;  // NOC_0 DRAM-bank -> logical worker assignment; size = bank count
};

using WalkWords = std::array<uint32_t, ::aten_typecast::walk_word::COUNT>;

struct TypecastPlan {
    // plan_work
    uint32_t tiles_per_core = 0;
    uint32_t num_cores = 0;
    uint32_t num_blocks_per_core = 0;
    uint32_t block_tiles = 0;
    uint32_t cb_depth_blocks = 0;
    uint32_t read_depth = 0;
    // walk compile-time args (walk_ct_args)
    uint32_t walk_group = 0;
    uint32_t walk_skip = 0;
    // range k: its core (affinity_cores) and its walk (core_segments), k = 0 .. num_cores - 1
    std::vector<CoreCoord> cores;
    std::vector<WalkWords> walks;
    // num_cores_to_corerangeset(num_cores, grid, row_wise = true), merged
    CoreRangeSet core_set;
};

// Memoized on every input; the reference stays valid for the process. Every assert of the Python is a TT_FATAL.
const TypecastPlan& plan_typecast(const PlanInputs& inputs);

}  // namespace ttnn::operations::aten_typecast::detail
