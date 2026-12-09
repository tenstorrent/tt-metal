// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "aten_unary_device_operation_types.hpp"

// The Python planner (aten_unary_program_descriptor.py): geometry of the folded tile axis, the work unit
// (_unit_shift, UnitAxis), the SFPU scope, the work split and the blocking knobs. Runs on a cache miss only;
// every value it produces is fixed by the cache key (op, input spec, the device's grid).
namespace ttnn::operations::aten_unary::detail {

// _tile_geometry: rank < 2 defaults H = 1, W = 1 (from the LOGICAL shape).
struct TileGeometry {
    uint32_t tensor_tiles = 0;
    uint32_t row_tiles = 0;
    uint32_t col_tiles = 0;
    uint32_t last_row_valid = 0;  // [1, TILE_HEIGHT]
    uint32_t last_col_valid = 0;  // [1, TILE_WIDTH]
    bool has_edge_tiles() const;
};

TileGeometry tile_geometry(const ttnn::Shape& logical_shape);

// One core of the work split, in the Python's (possibly re-sorted) core order, with its locate()d start.
struct CoreWork {
    CoreCoord core;
    uint32_t units = 0;       // core_tiles
    uint32_t start_tile = 0;  // edge_tile_stream: the first unit's tile page; else the first unit index
    uint32_t start_sub = 0;
    uint32_t start_row = 0;
    uint32_t start_col = 0;
};

struct AtenUnaryPlan {
    TileGeometry geometry;
    bool has_edge_tiles = false;
    uint32_t unit_shift = 0;
    uint32_t tensor_units = 0;
    uint32_t sfpu_vector_mode = 0;  // aten_unary::vector_mode
    uint32_t sfpu_row_iterations = 0;
    bool compute_heavy = false;
    uint32_t block_tiles = 1;
    uint32_t cb_pages = 1;  // cb_depth * block_tiles
    uint32_t release_tiles = 1;
    uint32_t lead_tiles = 0;
    uint32_t window_groups = 0;
    bool bank_stagger = false;
    bool empty_faces_from_zero_page = false;
    bool empty_faces_by_reader = false;
    bool stage_column_tails = false;
    bool has_row_tails = false;
    bool in_place_column_tails = false;
    CoreRangeSet all_cores;       // split_work_to_cores' all_cores (merged rectangles)
    std::vector<CoreWork> cores;  // per-core args in the Python's assignment order (rotation = index % block_tiles)
};

// The whole Python planner: create_program_descriptor up to the circular buffers.
AtenUnaryPlan solve_plan(AtenUnaryOp op, const ttnn::Shape& logical_shape, const CoreCoord& grid);

}  // namespace ttnn::operations::aten_unary::detail
