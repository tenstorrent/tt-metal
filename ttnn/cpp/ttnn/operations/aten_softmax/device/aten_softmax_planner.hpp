// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "aten_softmax_device_operation_types.hpp"

// The aten_softmax planner: the C++ of aten_softmax_program_descriptor.py's blocking (last_resident_blocking,
// last_long_blocking, column_blocking, last_dim_regime / column_regime, the CB lists, exp_core_sfpi, prezero_output,
// read_nocs, max_on_arrival) and aten_softmax.py's _select_regime. Pure integers in, a plan out; no device access.
namespace ttnn::operations::aten_softmax::planner {

// Every input the solve reads. Equal inputs give the same plan (the memo key).
struct PlanInputs {
    std::vector<uint32_t> shape;  // x's logical shape (rank >= 1)
    uint32_t dim = 0;             // canonical
    SoftmaxMode mode = SoftmaxMode::SOFTMAX;
    bool x_is_float32 = false;       // exp_core_sfpi's dtype test
    uint32_t x_tile_bytes = 0;       // x.buffer_page_size()
    uint32_t out_tile_bytes = 0;     // out.buffer_page_size()
    uint32_t scaler_tile_bytes = 0;  // tile_size(BFLOAT16)
    uint32_t grid_x = 0;             // compute_with_storage_grid_size()
    uint32_t grid_y = 0;
    uint32_t l1_budget = 0;  // hal::get_max_worker_l1_unreserved_size()
    // knob overrides (AtenSoftmaxParams)
    std::optional<Regime> regime;
    std::optional<uint32_t> group_size;
    std::optional<uint32_t> chunk_tiles;
    std::optional<uint32_t> block_lines;
    std::optional<uint32_t> rows_per_group;
    std::optional<uint32_t> block_tile_rows;
    std::optional<uint32_t> x_depth;

    bool operator==(const PlanInputs&) const = default;
};

// What a CB's pages hold: x's dtype, the output's dtype, float32 or the bfloat16 scaler.
enum class CbFormat : uint8_t { X, OUT, FLOAT32, SCALER };

struct CbPlan {
    uint32_t id = 0;  // aten_softmax::cb
    CbFormat format = CbFormat::FLOAT32;
    uint32_t page_size = 0;
    uint32_t num_pages = 0;
};

// One core's per-core runtime args, in the generic op's order and length. Slot 0 of reader / writer (the
// x / out address) is a placeholder 0 the factory replaces by the Buffer*. writer's ROOT_X / ROOT_Y hold 0; the
// factory writes the virtual coordinates of `root` there (exchange regimes only).
struct CoreArgs {
    CoreCoord core;
    std::vector<uint32_t> reader;
    std::vector<uint32_t> writer;
    std::vector<uint32_t> compute;
    std::optional<CoreCoord> root;  // logical group root (last_split_row / last_streaming)
};

struct Plan {
    Regime regime = Regime::LAST_RESIDENT;
    CoreRangeSet all_cores;  // merged rectangles
    std::vector<CoreArgs> cores;
    std::vector<CbPlan> cbs;
    std::vector<uint32_t> fp32_cbs;  // UnpackToDestFp32 (plus INPUT_TILES / INPUT_TAIL when x is float32)
    uint32_t total_cb_bytes = 0;     // checked <= l1_budget (_check_l1)
    // shared compile-time values
    uint32_t row_tiles = 0;
    uint32_t block_row_tiles = 0;
    uint32_t block_tile_rows = 0;
    uint32_t group_size = 1;
    uint32_t gather_tiles = 0;
    uint32_t out_batch_tiles = 0;
    uint32_t exp_block_lanes = 0;
    uint32_t emit_lanes = 0;
    // named compile-time values
    uint32_t rows_per_group = 1;
    uint32_t out_ring_tiles = 0;
    uint32_t read_batch_tiles = 0;
    uint32_t read_window_batches = 0;
    bool max_on_arrival = false;
    uint32_t read_nocs = 1;
    bool prezero = false;
    // padding (TilePadding)
    uint32_t ht = 1;
    uint32_t wt = 1;
    uint32_t h_last = 0;
    uint32_t w_last = 0;
    bool exp_sfpi = false;  // compute define ATEN_SOFTMAX_EXP_SFPI
    bool exchange() const { return group_size > 1; }
};

// The memoized solve: one plan per distinct PlanInputs, held for the process (create_descriptor reads it by
// const&). TT_FATALs every assert of the Python planner.
const Plan& solve_plan(const PlanInputs& inputs);

}  // namespace ttnn::operations::aten_softmax::planner
