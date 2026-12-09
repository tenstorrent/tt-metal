// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_reduce_planner.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <functional>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_map>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/work_split.hpp>

#include "kernels/aten_reduce_args.hpp"

namespace ttnn::operations::aten_reduce::planner {

namespace {

constexpr uint32_t kTile = tt::constants::TILE_WIDTH;
constexpr uint32_t kHalfTile = tt::constants::FACE_HEIGHT;

// Knob constants of the Python planner (aten_reduce.py), each the one value the source uses.
constexpr uint32_t kInputBufferDepth = 12;      // reader blocks in flight (one transaction id each)
constexpr uint32_t kReadBatchTiles = 1;         // pages per reader block
constexpr uint32_t kOutputBufferDepth = 2;      // result CB pages
constexpr double kCombineWeight = 1.0;          // general-dims combine cost per slice tile
constexpr double kLastDimCombineWeight = 0.5;   // last-dim W split (Refinement 3)
constexpr uint32_t kDramFoldCores = 20;         // last-dim: cores that keep pace with DRAM
constexpr uint32_t kMaxCoresPerRow = 64;        // bounds the gather buffer
constexpr uint32_t kLandingSlots = 8;           // row_packed landing sub-blocks in flight
constexpr uint32_t kLandingRows = 8;            // rows per landing sub-block
constexpr uint32_t kPointGatherMaxCores = 256;  // 16-B chunks of one gather tile
constexpr uint32_t kPointGatherMinTiles = 8;    // stream tiles per point-gather member
constexpr uint32_t kGroupMinStreamTiles = 24;   // shorter streams run as a row split
constexpr uint32_t kSelectTileWeight = 4;       // whole-tile select fold vs sum fold

uint32_t planner_cores_per_row(
    uint32_t tile_rows,
    uint32_t w_tiles,
    uint32_t num_cores,
    double combine_weight,
    std::optional<uint32_t> fold_cores) {
    if (2 * tile_rows > num_cores) {
        return 1;
    }
    auto g = static_cast<uint32_t>(std::sqrt(static_cast<double>(w_tiles) / kCombineWeight) + 0.5);
    g = std::min({g, w_tiles, num_cores / tile_rows, kMaxCoresPerRow});
    if (g < 2) {
        return 1;
    }
    if (fold_cores.has_value()) {
        g = static_cast<uint32_t>(std::sqrt(static_cast<double>(w_tiles) / combine_weight) + 0.5);
        g = std::min({g, tt::div_up(*fold_cores, tile_rows), w_tiles, num_cores / tile_rows, kMaxCoresPerRow});
        g = std::max(g, 2u);
    }
    return g;
}

uint32_t planner_point_gather_cores(uint32_t tile_count, uint32_t stream_tiles, uint32_t num_cores) {
    const uint32_t g =
        std::min({num_cores / tile_count, tt::div_up(stream_tiles, kPointGatherMinTiles), kPointGatherMaxCores});
    return std::max(g, 2u);
}

CoreCoord planner_logical(uint32_t c, uint32_t grid_x) { return CoreCoord(c % grid_x, c / grid_x); }

uint32_t planner_bank_rotation(uint32_t c, uint32_t first_page, uint32_t core_w, uint32_t num_banks) {
    const int64_t nb = num_banks;
    const auto rot = static_cast<uint32_t>(((static_cast<int64_t>(c) - first_page) % nb + nb) % nb);
    return rot < core_w ? rot : rot % core_w;
}

StreamGeometry planner_stream_geometry(
    const std::vector<uint32_t>& shape, const std::vector<uint32_t>& red, bool keepdim) {
    std::vector<uint32_t> xs = shape.size() >= 2 ? shape : std::vector<uint32_t>{1, shape[0]};
    const size_t rank = xs.size();
    std::set<size_t> redi;
    for (uint32_t d : red) {
        redi.insert(d + rank - shape.size());
    }
    const size_t hd = rank - 2;
    const size_t wd = rank - 1;
    const uint32_t h = xs[hd];
    const uint32_t w = xs[wd];
    const uint32_t h_tiles = tt::div_up(h, kTile);
    const uint32_t w_tiles = tt::div_up(w, kTile);
    std::vector<uint32_t> stride(rank, 0);
    stride[wd] = 1;
    stride[hd] = w_tiles;
    uint32_t acc = h_tiles * w_tiles;
    for (size_t i = rank - 2; i-- > 0;) {
        stride[i] = acc;
        acc *= xs[i];
    }
    std::vector<uint32_t> index_stride(rank, 0);
    acc = 1;
    for (size_t d = rank; d-- > 0;) {
        if (redi.contains(d)) {
            index_stride[d] = acc;
            acc *= xs[d];
        }
    }

    std::vector<std::array<uint32_t, 3>> red_axes;
    uint32_t h_axis = 0;
    if (redi.contains(wd)) {
        red_axes.push_back({w_tiles, 1, kTile * index_stride[wd]});
    }
    if (redi.contains(hd)) {
        h_axis = static_cast<uint32_t>(red_axes.size());
        red_axes.push_back({h_tiles, w_tiles, kTile * index_stride[hd]});
    }
    const size_t n_fixed = red_axes.size();
    for (size_t i = rank - 2; i-- > 0;) {
        if (!redi.contains(i) || xs[i] == 1) {
            continue;
        }
        if (red_axes.size() > n_fixed && red_axes.back()[0] * red_axes.back()[1] == stride[i]) {
            red_axes.back()[0] *= xs[i];
        } else {
            red_axes.push_back({xs[i], stride[i], index_stride[i]});
        }
    }

    std::vector<size_t> out_map;
    std::vector<uint32_t> out_dims;
    for (size_t i = 0; i < rank; ++i) {
        if (keepdim) {
            out_map.push_back(i);
            out_dims.push_back(redi.contains(i) ? 1 : xs[i]);
        } else if (!redi.contains(i)) {
            out_map.push_back(i);
            out_dims.push_back(xs[i]);
        }
    }
    // (tile extent, x tile-id stride per output tile, x tile-id stride per unit) of output dim j
    auto tile_axis = [&](size_t j) -> std::array<uint32_t, 3> {
        const size_t i = out_map[j];
        const uint32_t size = out_dims[j];
        if (redi.contains(i)) {
            return {1, 0, 0};
        }
        if (i == wd) {
            return {tt::div_up(size, kTile), 1, 0};
        }
        if (i == hd) {
            return {tt::div_up(size, kTile), w_tiles, 0};
        }
        return {tt::div_up(size, kTile), kTile * stride[i], stride[i]};
    };
    const size_t n_out = out_dims.size();
    StreamGeometry geo;
    geo.out_w = n_out >= 1 ? out_dims[n_out - 1] : 1;
    geo.out_h = n_out >= 2 ? out_dims[n_out - 2] : 1;
    const std::array<uint32_t, 3> wa = n_out >= 1 ? tile_axis(n_out - 1) : std::array<uint32_t, 3>{1, 0, 0};
    const std::array<uint32_t, 3> ha = n_out >= 2 ? tile_axis(n_out - 2) : std::array<uint32_t, 3>{1, 0, 0};
    geo.unit_col_stride = wa[2];
    geo.unit_row_stride = ha[2];
    for (size_t j = 0; j + 2 < n_out; ++j) {
        const uint32_t extent = out_dims[j];
        if (extent == 1) {
            continue;
        }
        const uint32_t s = stride[out_map[j]];
        if (!geo.ot_axes.empty() && geo.ot_axes.back()[1] == s * extent) {
            geo.ot_axes.back() = {geo.ot_axes.back()[0] * extent, s};
        } else {
            geo.ot_axes.push_back({extent, s});
        }
    }
    geo.ot_axes.push_back({ha[0], ha[1]});
    geo.ot_axes.push_back({wa[0], wa[1]});

    const bool w_red = redi.contains(wd);
    const bool h_red = redi.contains(hd);
    if (h_red) {
        geo.h_digit = {::aten_reduce::face_sparse::RED, h_axis};
    } else {
        const auto it = std::find(out_map.begin(), out_map.end(), hd);
        const auto from_end = static_cast<uint32_t>(n_out - static_cast<size_t>(it - out_map.begin()));
        TT_FATAL(from_end == 1 || from_end == 2, "aten_reduce: a kept H is one of the output's last two dims");
        geo.h_digit = {::aten_reduce::face_sparse::OT, from_end};
    }
    if (w_red && h_red) {
        geo.collapse = ::aten_reduce::collapse::SCALAR;
        geo.placement = ::aten_reduce::place::POINT;
    } else if (w_red) {
        geo.collapse = ::aten_reduce::collapse::ROW;
        geo.placement = keepdim ? ::aten_reduce::place::COL_TO_COL : ::aten_reduce::place::COL_TO_ROW;
    } else if (h_red) {
        geo.collapse = ::aten_reduce::collapse::COL;
        geo.placement = ::aten_reduce::place::ROW_TO_ROW;
    } else {
        geo.collapse = ::aten_reduce::collapse::NONE;
        geo.placement = ::aten_reduce::place::DIRECT;
    }
    geo.mask_w_cols = w_red ? w % kTile : 0;
    geo.mask_h_rows = h_red ? h % kTile : 0;
    geo.h_axis = h_axis;
    geo.unit_stream = 1;
    for (const auto& a : red_axes) {
        geo.red_axes.push_back({a[0], a[1]});
        geo.red_index_strides.push_back(a[2]);
        geo.unit_stream *= a[0];
    }
    geo.reduced_count = 1;
    for (size_t i : redi) {
        geo.reduced_count *= xs[i];
    }
    geo.num_output_tiles = 1;
    for (const auto& a : geo.ot_axes) {
        geo.num_output_tiles *= a[0];
    }
    geo.lane_s_h = h_red ? index_stride[hd] : 0;
    geo.lane_s_w = w_red ? index_stride[wd] : 0;
    geo.x_h_mod = h % kTile;
    return geo;
}

ReducePlan planner_finish(
    bool general,
    const StreamGeometry& geo,
    uint32_t g,
    std::vector<CorePlan> cores,
    const PlanInputs& in,
    uint32_t h_tiles,
    uint32_t h_valid_rows,
    bool face_sparse,
    bool row_packed,
    bool point_gather) {
    TT_FATAL(!cores.empty(), "aten_reduce: the plan has no cores");
    ReducePlan plan;
    uint32_t most_stream = 0;
    uint32_t most_units = 0;
    for (const auto& cp : cores) {
        most_stream = std::max(most_stream, cp.stream_tiles);
        if (general || cp.is_root()) {
            most_units = std::max(most_units, cp.n_units);
        }
    }
    plan.general = general;
    plan.geometry = geo;
    plan.cores_per_row = g;
    plan.core_range_set = tt::tt_metal::num_cores_to_corerangeset(
        static_cast<uint32_t>(cores.size()), CoreCoord(in.grid_x, in.grid_y), /*row_wise=*/true);
    plan.cores = std::move(cores);
    plan.read_batch_tiles = std::min(kReadBatchTiles, most_stream);
    plan.input_buffer_depth = kInputBufferDepth;
    plan.output_buffer_depth = std::min(kOutputBufferDepth, most_units);
    plan.inv_n_bits = std::bit_cast<uint32_t>(static_cast<float>(1.0 / static_cast<double>(geo.reduced_count)));
    plan.h_tiles = h_tiles;
    plan.h_valid_rows = h_valid_rows;
    plan.face_sparse = face_sparse;
    plan.row_packed = row_packed;
    plan.point_gather = point_gather && g > 1;
    plan.row_landing_slots = row_packed ? kLandingSlots : 0;
    plan.row_landing_rows = row_packed ? kLandingRows : 0;
    return plan;
}

ReducePlan planner_last_dim(const PlanInputs& in, const StreamGeometry& geo) {
    const auto& shape = in.shape;
    const uint32_t h = shape.size() > 1 ? shape[shape.size() - 2] : 1;
    const uint32_t tile_rows = geo.num_output_tiles;
    const uint32_t w_tiles = geo.unit_stream;
    const uint32_t num_grid_cores = in.grid_x * in.grid_y;
    TT_FATAL(in.num_dram_banks > 0, "aten_reduce: the device reports no DRAM banks");
    const uint32_t g = planner_cores_per_row(tile_rows, w_tiles, num_grid_cores, kLastDimCombineWeight, kDramFoldCores);
    std::vector<CorePlan> cores;
    if (g == 1) {
        const uint32_t rows_per_core = tt::div_up(tile_rows, num_grid_cores);
        const uint32_t num_cores = tt::div_up(tile_rows, rows_per_core);
        for (uint32_t c = 0; c < num_cores; ++c) {
            const uint32_t row_start = c * rows_per_core;
            const uint32_t core_rows = std::min(tile_rows, (c + 1) * rows_per_core) - row_start;
            CorePlan cp;
            cp.logical = planner_logical(c, in.grid_x);
            cp.ot_start = row_start;
            cp.stream_tiles = core_rows * w_tiles;
            cp.n_units = core_rows;
            cp.root_logical = cp.logical;
            cp.group_size = 1;
            cp.read_rotation = planner_bank_rotation(c, row_start * w_tiles, w_tiles, in.num_dram_banks);
            cores.push_back(cp);
        }
    } else {
        const uint32_t base = w_tiles / g;
        const uint32_t rem = w_tiles % g;
        for (uint32_t c = 0; c < tile_rows * g; ++c) {
            const uint32_t row = c / g;
            const uint32_t k = c % g;
            const uint32_t extra = k > g - rem ? k - (g - rem) : 0;
            const uint32_t core_w = base + (k >= g - rem ? 1 : 0);
            CorePlan cp;
            cp.logical = planner_logical(c, in.grid_x);
            cp.ot_start = row;
            cp.s0 = (k * base) + extra;
            cp.stream_tiles = core_w;
            cp.read_rotation = planner_bank_rotation(c, (row * w_tiles) + cp.s0, core_w, in.num_dram_banks);
            cp.n_units = 1;
            cp.member = k;
            cp.root_logical = planner_logical(row * g, in.grid_x);
            cp.group_size = g;
            cores.push_back(cp);
        }
    }
    const uint32_t h_mod = h % kTile;
    const bool face_sparse = h_mod >= 1 && h_mod <= kHalfTile;
    return planner_finish(false, geo, g, std::move(cores), in, tt::div_up(h, kTile), h_mod, face_sparse, false, false);
}

ReducePlan planner_general(
    const PlanInputs& in, const StreamGeometry& geo, bool row_packed, bool point_gather, bool select) {
    const uint32_t num_grid_cores = in.grid_x * in.grid_y;
    const uint32_t tile_count = geo.num_output_tiles;
    const uint32_t unit_stream = geo.unit_stream;
    const uint32_t max_units = (geo.unit_row_stride != 0 ? std::min(kTile, geo.out_h) : 1) *
                               (geo.unit_col_stride != 0 ? std::min(kTile, geo.out_w) : 1);
    uint32_t g = planner_cores_per_row(tile_count, max_units * unit_stream, num_grid_cores, kCombineWeight, {});
    const uint32_t stream_weight = (select && !row_packed) ? kSelectTileWeight : 1;
    if (g > 1 && max_units * unit_stream * stream_weight <= kGroupMinStreamTiles) {
        g = 1;
    }
    if (g > 1 && point_gather) {
        TT_FATAL(max_units == 1, "aten_reduce: a point gather's output tile holds one element (one unit)");
        g = planner_point_gather_cores(tile_count, unit_stream, num_grid_cores);
    }
    std::vector<CorePlan> cores;
    if (g == 1) {
        const uint32_t per_core = tt::div_up(tile_count, num_grid_cores);
        const uint32_t n = tt::div_up(tile_count, per_core);
        for (uint32_t c = 0; c < n; ++c) {
            const uint32_t a = c * per_core;
            const uint32_t b = std::min(tile_count, (c + 1) * per_core);
            const uint32_t units = geo.units_before(b) - geo.units_before(a);
            CorePlan cp;
            cp.logical = planner_logical(c, in.grid_x);
            cp.ot_start = a;
            cp.stream_tiles = units * unit_stream;
            cp.n_units = units;
            cp.root_logical = cp.logical;
            cp.group_size = 1;
            cores.push_back(cp);
        }
    } else {
        for (uint32_t ot = 0; ot < tile_count; ++ot) {
            const uint32_t stream = (geo.units_before(ot + 1) - geo.units_before(ot)) * unit_stream;
            const uint32_t members = std::min(g, stream);
            const auto root = static_cast<uint32_t>(cores.size());
            const uint32_t base = stream / members;
            const uint32_t rem = stream % members;
            uint32_t start = 0;
            for (uint32_t k = 0; k < members; ++k) {
                const uint32_t length = base + (k < rem ? 1 : 0);
                const uint32_t u0 = start / unit_stream;
                CorePlan cp;
                cp.logical = planner_logical(static_cast<uint32_t>(cores.size()), in.grid_x);
                cp.ot_start = ot;
                cp.u0 = u0;
                cp.s0 = start % unit_stream;
                cp.stream_tiles = length;
                cp.n_units = ((start + length - 1) / unit_stream) - u0 + 1;
                cp.member = k;
                cp.root_logical = planner_logical(root, in.grid_x);
                cp.group_size = members;
                cores.push_back(cp);
                start += length;
            }
        }
    }
    return planner_finish(true, geo, g, std::move(cores), in, 1, 0, false, row_packed, point_gather);
}

ReducePlan planner_solve(const PlanInputs& in) {
    TT_FATAL(!in.shape.empty(), "aten_reduce: x is rank 0");
    const auto rank = static_cast<uint32_t>(in.shape.size());
    const StreamGeometry geo = planner_stream_geometry(in.shape, in.reduced_dims, in.keepdim);
    const bool select = is_select(in.op);
    const bool float_sum = (in.op == ReduceOp::SUM || in.op == ReduceOp::MEAN) &&
                           (in.dtype_class == DtypeClass::FLOAT32 || in.dtype_class == DtypeClass::BFLOAT16);
    const bool last_only = in.reduced_dims.size() == 1 && in.reduced_dims[0] == rank - 1;
    if (float_sum && in.keepdim && last_only) {
        return planner_last_dim(in, geo);
    }
    const uint32_t x_h = rank > 1 ? in.shape[rank - 2] : 1;
    const bool w_red = std::find(in.reduced_dims.begin(), in.reduced_dims.end(), rank - 1) != in.reduced_dims.end();
    const bool packed_dtype = in.x_dtype == tt::tt_metal::DataType::FLOAT32 ||
                              in.x_dtype == tt::tt_metal::DataType::INT32 ||
                              in.x_dtype == tt::tt_metal::DataType::BFLOAT16;  // bf16 through the landing path
    const bool row_packed = select && packed_dtype && x_h == 1 && w_red && geo.unit_stream == geo.red_axes[0][0];
    const bool point_gather = select && geo.out_h == 1 && geo.out_w == 1;
    ReducePlan plan = planner_general(in, geo, row_packed, point_gather, select);
    if (!row_packed && geo.x_h_mod >= 1 && geo.x_h_mod <= kHalfTile) {
        if (geo.is_last_dim_keepdim()) {
            plan.face_sparse = true;
        } else {
            plan.general_face_sparse = geo.h_digit;
        }
    }
    return plan;
}

struct PlanInputsHash {
    size_t operator()(const PlanInputs& p) const {
        size_t h = std::hash<size_t>{}(p.shape.size());
        auto mix = [&h](size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        for (uint32_t d : p.shape) {
            mix(d);
        }
        mix(p.reduced_dims.size());
        for (uint32_t d : p.reduced_dims) {
            mix(d);
        }
        mix(p.keepdim ? 1 : 0);
        mix(static_cast<size_t>(p.op));
        mix(static_cast<size_t>(p.dtype_class));
        mix(static_cast<size_t>(p.x_dtype));
        mix(p.grid_x);
        mix(p.grid_y);
        mix(p.num_dram_banks);
        return h;
    }
};

}  // namespace

bool StreamGeometry::is_last_dim_keepdim() const {
    return collapse == ::aten_reduce::collapse::ROW && placement == ::aten_reduce::place::COL_TO_COL &&
           red_axes.size() == 1 && red_axes[0][1] == 1 && out_tile_cols() == 1 && unit_row_stride == 0 &&
           unit_col_stride == 0;
}

uint32_t StreamGeometry::units_before(uint32_t ot) const {
    const uint32_t oht_n = out_tile_rows();
    const uint32_t owt_n = out_tile_cols();
    const bool rows = unit_row_stride != 0;
    const bool cols = unit_col_stride != 0;
    auto rows_before = [&](uint32_t i) { return rows ? std::min(kTile * i, out_h) : i; };
    auto cols_before = [&](uint32_t i) { return cols ? std::min(kTile * i, out_w) : i; };
    const uint32_t periods = ot / (oht_n * owt_n);
    const uint32_t rem = ot % (oht_n * owt_n);
    const uint32_t ih = rem / owt_n;
    const uint32_t iw = rem % owt_n;
    return (periods * rows_before(oht_n) * cols_before(owt_n)) + (rows_before(ih) * cols_before(owt_n)) +
           ((rows_before(ih + 1) - rows_before(ih)) * cols_before(iw));
}

uint32_t StreamGeometry::ot_valid_rows(uint32_t ot) const {
    const uint32_t oht = (ot / out_tile_cols()) % out_tile_rows();
    return std::min(kTile, out_h - (kTile * oht));
}

std::vector<uint32_t> StreamGeometry::reader_args() const {
    TT_FATAL(
        ot_axes.size() <= ::aten_reduce::MAX_STREAM_AXES && red_axes.size() <= ::aten_reduce::MAX_STREAM_AXES,
        "aten_reduce: more stream axes than the kernels' {}",
        ::aten_reduce::MAX_STREAM_AXES);
    std::vector<uint32_t> args;
    args.push_back(static_cast<uint32_t>(ot_axes.size()));
    for (const auto& [extent, stride] : ot_axes) {
        args.push_back(extent);
        args.push_back(stride);
    }
    args.insert(args.end(), {out_h, out_w, unit_row_stride, unit_col_stride, static_cast<uint32_t>(red_axes.size())});
    for (const auto& [extent, stride] : red_axes) {
        args.push_back(extent);
        args.push_back(stride);
    }
    return args;
}

std::vector<uint32_t> StreamGeometry::select_args(bool row_packed) const {
    std::vector<uint32_t> args;
    if (row_packed) {
        args = {red_index_strides[0], lane_s_w, static_cast<uint32_t>(red_axes.size())};
    } else {
        args = {lane_s_h, lane_s_w, static_cast<uint32_t>(red_axes.size())};
    }
    for (size_t i = 0; i < red_axes.size(); ++i) {
        args.push_back(red_axes[i][0]);
        args.push_back(red_index_strides[i]);
    }
    return args;
}

DtypeClass dtype_class(SrcDtype src) {
    switch (src) {
        case SrcDtype::FLOAT32: return DtypeClass::FLOAT32;
        case SrcDtype::BFLOAT16: return DtypeClass::BFLOAT16;
        case SrcDtype::BOOL: return DtypeClass::BOOL;
        default: return DtypeClass::INT32;
    }
}

bool is_select(ReduceOp op) {
    return op == ReduceOp::AMAX || op == ReduceOp::AMIN || op == ReduceOp::MAX || op == ReduceOp::MIN ||
           op == ReduceOp::ARGMAX || op == ReduceOp::ARGMIN;
}

uint32_t select_cores_per_row(uint32_t tile_rows, uint32_t w_tiles, uint32_t num_cores) {
    return planner_cores_per_row(tile_rows, w_tiles, num_cores, kCombineWeight, {});
}

std::vector<uint32_t> output_shape(const std::vector<uint32_t>& shape, const std::vector<uint32_t>& red, bool keepdim) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < shape.size(); ++i) {
        const bool reduced = std::find(red.begin(), red.end(), i) != red.end();
        if (keepdim) {
            out.push_back(reduced ? 1 : shape[i]);
        } else if (!reduced) {
            out.push_back(shape[i]);
        }
    }
    if (out.empty()) {
        out.push_back(1);
    }
    return out;
}

tt::tt_metal::DataType result_dtype(ReduceOp op, SrcDtype src, tt::tt_metal::DataType x_dtype) {
    const bool integral = src != SrcDtype::FLOAT32 && src != SrcDtype::BFLOAT16;
    if (op == ReduceOp::SUM || op == ReduceOp::PROD) {
        return integral ? tt::tt_metal::DataType::INT32 : x_dtype;
    }
    if (op == ReduceOp::ALL || op == ReduceOp::ANY) {
        return src == SrcDtype::UINT8 ? tt::tt_metal::DataType::INT32 : tt::tt_metal::DataType::BFLOAT16;
    }
    return x_dtype;
}

PlanInputs plan_inputs(const AtenReduceParams& attrs, const Tensor& input) {
    PlanInputs in;
    const auto& shape = input.logical_shape();
    for (size_t i = 0; i < shape.rank(); ++i) {
        in.shape.push_back(shape[static_cast<int32_t>(i)]);
    }
    in.reduced_dims = attrs.reduced_dims;
    in.keepdim = attrs.keepdim;
    in.op = attrs.op;
    in.dtype_class = dtype_class(attrs.src);
    in.x_dtype = input.dtype();
    auto* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    in.grid_x = static_cast<uint32_t>(grid.x);
    in.grid_y = static_cast<uint32_t>(grid.y);
    const CoreCoord dram = device->dram_grid_size();
    in.num_dram_banks = static_cast<uint32_t>(dram.x * dram.y);
    return in;
}

const ReducePlan& get_plan(const PlanInputs& inputs) {
    // Node-based map: a returned reference stays valid while later plans are inserted.
    static std::mutex mutex;
    static std::unordered_map<PlanInputs, ReducePlan, PlanInputsHash> plans;
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = plans.find(inputs);
    if (it == plans.end()) {
        it = plans.emplace(inputs, planner_solve(inputs)).first;
    }
    return it->second;
}

}  // namespace ttnn::operations::aten_reduce::planner
