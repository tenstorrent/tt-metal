// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "aten_reduce_device_operation_types.hpp"

// The Python planner (aten_reduce.py: _stream_geometry, select_cores_per_row, _plan_last_dim, _plan_general,
// _finish_plan, and the row_packed / point_gather / face_sparse decisions in aten_reduce()).
namespace ttnn::operations::aten_reduce::planner {

// x's dtype class (the Python contract's DTYPE_CLASS of the src name).
enum class DtypeClass : uint8_t { FLOAT32, BFLOAT16, INT32, BOOL };

struct StreamGeometry {
    std::vector<std::array<uint32_t, 2>> ot_axes;   // (extent, x tile-id stride), outer -> inner
    std::vector<std::array<uint32_t, 2>> red_axes;  // (extent, stride), inner -> outer
    uint32_t out_h = 1;
    uint32_t out_w = 1;
    uint32_t unit_row_stride = 0;
    uint32_t unit_col_stride = 0;
    uint32_t collapse = 0;   // ::aten_reduce::collapse::*
    uint32_t placement = 0;  // ::aten_reduce::place::*
    uint32_t mask_w_cols = 0;
    uint32_t mask_h_rows = 0;
    uint32_t h_axis = 0;
    uint32_t unit_stream = 0;
    uint64_t reduced_count = 0;
    uint32_t num_output_tiles = 0;
    std::vector<uint32_t> red_index_strides;
    uint32_t lane_s_h = 0;
    uint32_t lane_s_w = 0;
    uint32_t x_h_mod = 0;
    std::array<uint32_t, 2> h_digit{};  // (::aten_reduce::face_sparse::RED, h_axis) or (OT, 1 | 2)

    bool is_last_dim_keepdim() const;
    uint32_t out_tile_rows() const { return ot_axes[ot_axes.size() - 2][0]; }
    uint32_t out_tile_cols() const { return ot_axes.back()[0]; }
    uint32_t units_before(uint32_t ot) const;
    uint32_t ot_valid_rows(uint32_t ot) const;
    std::vector<uint32_t> reader_args() const;                 // the reader's common geometry tail
    std::vector<uint32_t> select_args(bool row_packed) const;  // compute_select_rt tail from LANE_S_H
};

struct CorePlan {
    CoreCoord logical;
    uint32_t ot_start = 0;
    uint32_t u0 = 0;
    uint32_t s0 = 0;
    uint32_t stream_tiles = 0;
    uint32_t n_units = 0;
    uint32_t member = 0;
    CoreCoord root_logical;
    uint32_t group_size = 1;
    uint32_t read_rotation = 0;
    bool is_root() const { return member == 0; }
};

struct ReducePlan {
    bool general = false;
    StreamGeometry geometry;
    uint32_t cores_per_row = 1;
    CoreRangeSet core_range_set;  // num_cores_to_corerangeset(cores.size(), grid, row_wise=true)
    std::vector<CorePlan> cores;
    uint32_t read_batch_tiles = 1;
    uint32_t input_buffer_depth = 0;
    uint32_t output_buffer_depth = 0;
    uint32_t inv_n_bits = 0;  // float32(1.0 / reduced_count) bits, computed in double then rounded
    uint32_t h_tiles = 1;
    uint32_t h_valid_rows = 0;
    bool face_sparse = false;
    bool row_packed = false;
    bool point_gather = false;
    uint32_t row_landing_slots = 0;
    uint32_t row_landing_rows = 0;
    std::array<uint32_t, 2> general_face_sparse{};  // (fs_kind, fs_axis)
};

// What the plan depends on: x's logical shape and dtype, the resolved attributes, the device's grid and DRAM banks.
struct PlanInputs {
    std::vector<uint32_t> shape;
    std::vector<uint32_t> reduced_dims;
    bool keepdim = false;
    ReduceOp op = ReduceOp::SUM;
    DtypeClass dtype_class = DtypeClass::FLOAT32;
    tt::tt_metal::DataType x_dtype = tt::tt_metal::DataType::FLOAT32;
    uint32_t grid_x = 0;
    uint32_t grid_y = 0;
    uint32_t num_dram_banks = 0;
    bool operator==(const PlanInputs&) const = default;
};

PlanInputs plan_inputs(const AtenReduceParams& attrs, const Tensor& input);

// Memoized on PlanInputs: create_descriptor and the hit path look the plan up by const&, never copy it.
const ReducePlan& get_plan(const PlanInputs& inputs);

DtypeClass dtype_class(SrcDtype src);
bool is_select(ReduceOp op);
uint32_t select_cores_per_row(uint32_t tile_rows, uint32_t w_tiles, uint32_t num_cores);
std::vector<uint32_t> output_shape(const std::vector<uint32_t>& shape, const std::vector<uint32_t>& red, bool keepdim);
// torch's result dtype of the values output (_result_dtype).
tt::tt_metal::DataType result_dtype(ReduceOp op, SrcDtype src, tt::tt_metal::DataType x_dtype);

}  // namespace ttnn::operations::aten_reduce::planner
