// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <compare>
#include <cstdint>
#include <utility>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tt_backend_api_types.hpp>

#include "aten_compare_device_operation_types.hpp"
#include "kernels/aten_compare_args.hpp"

// The planner of aten_compare_program_descriptor.py: the walk plan (_WalkPlan), the regime, the blocking knobs, the
// NoC split shares, the operand kinds and the work split. Solved once per distinct PlanInputs and memoized; callers
// take the plan by const&.
namespace ttnn::operations::aten_compare {

using WalkArray = std::array<uint32_t, ::aten_compare::WALK_DIMS>;

// Everything the solve reads, as plain integers. Shapes are logical shapes (rank 1..5); b_shape is empty when b is
// a number. Holders are the operands' tensor dtypes (b's = a's when b is a number, as the Python does).
struct PlanInputs {
    std::vector<uint32_t> a_shape;
    std::vector<uint32_t> b_shape;
    std::vector<uint32_t> out_shape;
    tt::tt_metal::DataType a_holder = tt::tt_metal::DataType::BFLOAT16;
    tt::tt_metal::DataType b_holder = tt::tt_metal::DataType::BFLOAT16;
    CompareDtype compare_dtype = CompareDtype::BFLOAT16;
    uint32_t op_code = 0;
    bool b_is_number = false;
    uint32_t grid_x = 0;  // device->compute_with_storage_grid_size()
    uint32_t grid_y = 0;
    auto operator<=>(const PlanInputs&) const = default;
};

using NocShare = std::pair<uint32_t, uint32_t>;  // (num, den); (0, 1) = none

struct AtenComparePlan {
    // walk (_WalkPlan, in walk order)
    WalkArray ext{};
    WalkArray out_strides{};
    WalkArray a_strides{};
    WalkArray b_strides{};
    WalkArray out_deltas{};
    WalkArray a_deltas{};
    WalkArray b_deltas{};
    uint32_t ht_level = 0;
    bool ht_fastest = false;
    uint32_t num_tiles = 0;
    uint32_t last_row_valid_rows = 0;
    uint32_t last_col_valid_cols = 0;
    bool has_padding = false;

    // regime and variant
    bool gather = false;  // row1_gather
    bool linear = false;  // walk_linear (tile_stream only)
    bool invariant_resident = false;
    bool any_resident = false;
    uint32_t a_expand = 0;  // after row1_gather's col -> scalar mapping
    uint32_t b_expand = 0;
    uint32_t domain = 0;  // aten_compare::HOLDER_*
    uint32_t a_kind = 0;
    uint32_t b_kind = 0;
    bool fp32_dest = false;
    uint32_t a_bcast = 0;  // aten_compare::BCAST_*
    uint32_t b_bcast = 0;

    // blocking
    uint32_t block_tiles = 0;
    uint32_t cb_depth = 0;
    uint32_t read_ahead = 0;
    uint32_t stream_pages = 0;
    uint32_t resident_pages = 0;
    uint32_t a_pages = 0;
    uint32_t b_pages = 0;
    uint32_t write_flush_blocks = 0;
    uint32_t gather_tiles = 0;
    uint32_t row_stride = 1;
    uint32_t gather_breaks = 0;
    uint32_t staging_tiles = 0;
    uint32_t staging_batch = 0;
    NocShare noc0_share{0, 1};
    NocShare noc1_share{0, 1};
    NocShare res_share{0, 1};
    bool dynamic_noc = false;

    // work split (split_work_to_cores over num_cores_to_corerangeset, row-wise)
    uint32_t num_cores = 0;
    tt::tt_metal::CoreRangeSet all_cores;
    tt::tt_metal::CoreRangeSet core_group_1;
    tt::tt_metal::CoreRangeSet core_group_2;
    uint32_t tiles_per_core_g1 = 0;
    uint32_t tiles_per_core_g2 = 0;
    uint32_t linear_stride = 1;
};

// An operand holder's CB page format: bf16 bits travel as 16-bit integers (UInt16), so no float-format unpack
// flushes a subnormal or canonicalizes -0.0; float32 / int32 travel in their own 32-bit formats.
tt::DataFormat holder_cb_format(tt::tt_metal::DataType holder);

// Bytes per element of an operand holder's CB page (the reader's piece math, the gather row stride).
uint32_t holder_elem_bytes(tt::tt_metal::DataType holder);

// Whether an operand holder needs a 32-bit DEST (float32 / int32; a UInt16 page goes through a 16-bit DEST).
bool holder_fp32_dest(tt::tt_metal::DataType holder);

// The memoized solve (all Python planner asserts are TT_FATALs inside).
const AtenComparePlan& plan_for(const PlanInputs& inputs);

// _WalkPlan.position: the walk counters at walk_index (mixed radix, outermost first).
WalkArray walk_position(const AtenComparePlan& plan, uint32_t walk_index);

// _WalkPlan.page: sum of ctr[d] * strides[d] (mod 2^32).
uint32_t walk_page(const WalkArray& ctr, const WalkArray& strides);

}  // namespace ttnn::operations::aten_compare
