// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/device.hpp>

namespace ttnn::operations::aten_where::planner {

// Operand kinds of the Python tagger (_kind): how an operand reaches the output shape.
enum class Kind : uint32_t { NUMBER, NONE, BATCH, SCALAR, ROW, COL };

// Translation of aten_where_program_descriptor.py's planner (create_program_descriptor up to the CBs), with its
// knobs collapsed to the values the source uses: MIN_TILES_PER_CORE 1, CB_L1_BUDGET_BYTES 1 MiB, PUSH_TILES 1,
// DEST_BLOCK_TILES 1, DST_FULL_SYNC false, STAGGER_BANKS false (in-order issue), SPREAD_REMAINDER true,
// DECLUSTER_STARTS true, BANK_AFFINITY true, AFFINITY_EXTRA_CORES false, AFFINITY_SLACK_TILES 1,
// SPLIT_READS true.

// Everything the plan depends on, integers only (the memo key). Shapes are logical, outermost first.
struct PlanInputs {
    std::vector<uint32_t> out_shape;
    std::array<std::optional<std::vector<uint32_t>>, 3> operand_shapes;  // cond, a, b; nullopt = number
    std::array<Kind, 3> kinds;                                           // _kind of each operand
    uint32_t cond_page_bytes = 0;                                        // tile_size(cond CB format)
    uint32_t value_page_bytes = 0;                                       // tile_size(value CB format)
    bool all_dram = false;                                               // every tensor (operands and output) in DRAM
    uint32_t grid_x = 0;
    uint32_t grid_y = 0;
    int device_id = 0;  // the DRAM anchors (per device) are looked up by it

    bool operator==(const PlanInputs&) const = default;
};

// One core's contiguous walk range.
struct CoreRange1D {
    CoreCoord core;
    uint32_t start = 0;
    uint32_t tiles = 0;
};

struct Plan {
    std::array<uint32_t, 3> modes{};  // MODE_* of cond, a, b, after the split-reader assignment
    uint32_t walk_order = 0;
    uint32_t tensor_mat = 0, tensor_ht = 0, tensor_wt = 0;
    std::vector<uint32_t> lead_sizes;
    std::array<std::vector<uint32_t>, 3> lead_strides;
    CoreRangeSet all_cores;               // merged rectangles
    std::vector<CoreRange1D> assignment;  // in the Python's order (per-core args emitted in this order)
    uint32_t core_tiles_max = 0;
    uint32_t block_tiles = 0;
    uint32_t push_tiles = 0;
    uint32_t cb_depth = 0;
    uint32_t stream_pages = 0;  // cb_depth * block_tiles
    uint32_t dest_block = 1;
    uint32_t valid_rows_last = 0, valid_cols_last = 0;
};

// Per-core lead digits and operand matrix indices of a walk start m (the reader's LEAD_DIGITS tail):
// _lead_digits(m) followed by lead_index[3].
std::vector<uint32_t> lead_tail(const Plan& plan, uint32_t m);

// Walk coordinates (m, h, w) of walk position k (_walk_coords).
std::array<uint32_t, 3> walk_coords(uint32_t k, uint32_t walk_order, uint32_t mat, uint32_t ht, uint32_t wt);

// The plan for these inputs, memoized on them (the DRAM anchors are queried once per device id through
// device->get_optimal_dram_bank_to_logical_worker_assignment(NOC_0 / NOC_1) and
// device->allocator()->get_num_banks(BufferType::DRAM)). The reference stays valid for the process lifetime.
const Plan& solve_plan(const PlanInputs& inputs, tt::tt_metal::IDevice* device);

}  // namespace ttnn::operations::aten_where::planner
