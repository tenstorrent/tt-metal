// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_pool_planner.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <vector>

#include <string>

#include <fmt/format.h>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>
#include <tt_stl/indestructible.hpp>

// The Python planner of aten_pool_program_descriptor.py, branch for branch, in int64 arithmetic with Python's
// floor division. Its knobs are the values the Python module fixed (one value each, so no policy switch here).
namespace ttnn::operations::aten_pool {

namespace planner_detail {

using tt::tt_metal::DataType;
using tt::tt_metal::tile_size;  // bytes of one 32 x 32 tile of a DataType (Python _tile_bytes)

constexpr int64_t kTile = tt::constants::TILE_HEIGHT;
constexpr int64_t kTileHw = tt::constants::TILE_HW;
constexpr int64_t kGwFace = tt::constants::FACE_HEIGHT;  // a plane slot lives in one tile face

// Knobs of the Python module (each the one value it selects): scheduling choices, measured, not hardware facts.
// 2-D planes per block (lamp L3: more than 1 amortizes the four pass inits on tiny planes). A 3-D block is one output
// plane whose sections are its kD depth taps, so the knob is 2-D only.
constexpr int64_t kBlockPlanes = 1;
// Input tiles per reader barrier the reader aims for (whole input tile rows, a divisor of the footprint's), issued in
// row-major page order so a batch spreads over consecutive DRAM banks (lamps L1, L6); a batch below the footprint is
// also the compute step (streaming).
constexpr int64_t kReadBatchTiles = 8;
// cb_in_tiles depth, in read batches: the ring of landed and in-flight batches.
constexpr int64_t kInBatchesInFlight = 2;
// Read batches issued but not landed (one transaction id each, at most kInBatchesInFlight). 1 (measured, Refinement
// 3): batch k + 1 is issued as batch k lands, so the first batch lands about half-way through the read.
constexpr int64_t kReadBatchesOnWire = 1;
// cb_out_tiles (and cb_out_idx_tiles) depth, in tiles: P3 packs tile t + 1 while tile t drains.
constexpr int64_t kOutTilesInFlight = 2;
// avg (Refinement 6): taps gathered into DEST slots per SFPU sum pass, clamped to [2, kDestSlots32Bit]; a 32-bit tap's
// unpack waits for the SFPU to go idle, so per-tap passes serialize it.
constexpr int64_t kAvgTapsPerPass = 4;
// Tiles in one half of a 32-bit DEST (half-sync): avg's fold and the packed-index P2 pass read at most this many slots.
constexpr int64_t kDestSlots32Bit = 4;
// global_window (Refinement 8): face rows of a plane slot at least (the slot is the smallest of 4, 8, 16 rows >= H).
constexpr int64_t kGwMinSlotRows = 4;
// global_window: cb_gw_plane_slots depth, in packed tiles (blocks).
constexpr int64_t kGwInTilesInFlight = 4;
// global_window: blocks whose reads are issued and not landed (one transaction id each, at most the depth above).
constexpr int64_t kGwReadTilesOnWire = 2;
// global_window: zeroed output tiles the writer stages, a ring flushed per lap; capped at a core's plane count.
constexpr int64_t kGwOutSlots = 32;
constexpr int64_t kL1CbBudget = int64_t{1} << 20;        // bytes of CB L1 a block may use (Work Distribution step B)
constexpr int64_t kGatherPitchLimit = int64_t{1} << 20;  // the unpacker's 16-bit tilize row pitch, in 16-B units
constexpr int64_t kReadsPerTransactionId = 255;          // NOC_MAX_TRANSACTION_ID_COUNT
constexpr int64_t kPackedIndexLimit = int64_t{1} << 16;

int64_t floordiv(int64_t a, int64_t b) {
    const int64_t q = a / b;
    return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

int64_t largest_divisor_le(int64_t n, int64_t cap) {
    for (int64_t d = std::min(n, cap); d >= 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

struct Variant {
    bool value_32bit = false;
    bool int_values = false;
    bool with_indices = false;
    bool avg = false;
    bool packed_index = false;
    bool idx_tiles() const { return with_indices && !packed_index; }
    bool dest_32bit() const { return value_32bit || with_indices || avg; }
    DataType in_format() const { return value_32bit ? DataType::INT32 : DataType::BFLOAT16; }
    DataType cols_format() const { return in_format(); }
    DataType wpool_format() const { return dest_32bit() ? DataType::INT32 : DataType::BFLOAT16; }
    DataType out_format() const { return value_32bit ? DataType::INT32 : DataType::BFLOAT16; }
};

struct AxisGeom {
    int64_t n, o, k, s, p, d;
    bool ragged = false;
};

struct Footprint {
    int64_t block_in_tiles;
    int64_t pre_tile_rows;
    int64_t post_tile_rows;
    bool uniform = true;
    int64_t restride_tile_rows = 0;
};

int64_t adaptive_start(int64_t i, int64_t n, int64_t o) { return floordiv(i * n, o); }
int64_t adaptive_end(int64_t i, int64_t n, int64_t o) { return tt::div_up((i + 1) * n, o); }

int64_t out_size(int64_t n, int64_t k, int64_t s, int64_t p, int64_t d, bool ceil_mode) {
    int64_t o = floordiv(n + 2 * p - d * (k - 1) - 1 + (ceil_mode ? s - 1 : 0), s) + 1;
    if (ceil_mode && (o - 1) * s >= n + p) {
        o -= 1;
    }
    return o;
}

bool is_adaptive(PoolMode mode) { return mode == PoolMode::ADAPTIVE_AVG || mode == PoolMode::ADAPTIVE_MAX; }

// Python output_shape: x's leading dims, then one size per pooled dim (as int64; may be < 1 on a bad geometry).
std::vector<int64_t> output_shape_i64(
    const std::vector<uint32_t>& x_shape,
    PoolMode mode,
    const std::vector<uint32_t>& kernel,
    const std::vector<uint32_t>& stride,
    const std::vector<uint32_t>& padding,
    const std::vector<uint32_t>& dilation,
    const std::vector<uint32_t>& output_size,
    bool ceil_mode) {
    std::vector<int64_t> pooled;
    if (is_adaptive(mode)) {
        pooled.assign(output_size.begin(), output_size.end());
    } else {
        const size_t nd = kernel.size();
        TT_FATAL(x_shape.size() >= nd, "aten_pool: x of rank {} for a {}-D pool", x_shape.size(), nd);
        for (size_t i = 0; i < nd; ++i) {
            pooled.push_back(
                out_size(x_shape[x_shape.size() - nd + i], kernel[i], stride[i], padding[i], dilation[i], ceil_mode));
        }
    }
    TT_FATAL(x_shape.size() >= pooled.size(), "aten_pool: x of rank {} for a {}-D pool", x_shape.size(), pooled.size());
    std::vector<int64_t> out(x_shape.begin(), x_shape.end() - static_cast<std::ptrdiff_t>(pooled.size()));
    out.insert(out.end(), pooled.begin(), pooled.end());
    return out;
}

// Python adaptive_axis.
AxisGeom adaptive_axis(int64_t n, int64_t o) {
    if (o == 1) {
        return {n, 1, n, 1, 0, 1, false};
    }
    const int64_t k = adaptive_end(0, n, o);
    const int64_t s = adaptive_start(1, n, o);
    bool uniform = s >= 1;
    for (int64_t i = 0; uniform && i < o; ++i) {
        uniform = adaptive_start(i, n, o) == i * s && adaptive_end(i, n, o) == std::min(i * s + k, n);
    }
    if (uniform) {
        return {n, o, k, s, 0, 1, false};
    }
    int64_t largest = 0;
    for (int64_t i = 0; i < o; ++i) {
        largest = std::max(largest, adaptive_end(i, n, o) - adaptive_start(i, n, o));
    }
    return {n, o, largest, 1, 0, 1, true};
}

// Python axis_geometries: (D,) H, W.
std::vector<AxisGeom> axis_geometries(const PlanKey& key) {
    std::vector<AxisGeom> axes;
    const size_t rank = key.x_shape.size();
    if (is_adaptive(key.mode)) {
        const size_t nd = key.output_size.size();
        for (size_t i = 0; i < nd; ++i) {
            axes.push_back(adaptive_axis(key.x_shape[rank - nd + i], key.output_size[i]));
        }
        return axes;
    }
    const size_t nd = key.kernel.size();
    for (size_t i = 0; i < nd; ++i) {
        const int64_t n = key.x_shape[rank - nd + i];
        const int64_t k = key.kernel[i];
        const int64_t s = key.stride[i];
        const int64_t p = key.padding[i];
        const int64_t d = key.dilation[i];
        axes.push_back({n, out_size(n, k, s, p, d, key.ceil_mode), k, s, p, d, false});
    }
    return axes;
}

bool reads_identity_rows(const AxisGeom& g) { return g.p > 0 || (g.o - 1) * g.s - g.p + (g.k - 1) * g.d > g.n - 1; }

bool axis_reads_identity(const AxisGeom& g) { return g.ragged || reads_identity_rows(g); }

Footprint ragged_footprint(int64_t n, int64_t o, int64_t k, int64_t block_out_tiles) {
    const int64_t out_tiles = tt::div_up(o, kTile);
    int64_t max_in = 1;
    std::optional<int64_t> min_in;
    int64_t max_rows = 0;
    for (int64_t blk = 0; blk < tt::div_up(out_tiles, block_out_tiles); ++blk) {
        const int64_t i0 = kTile * blk * block_out_tiles;
        const int64_t i1 = std::min(i0 + kTile * block_out_tiles, o);
        const int64_t first = floordiv(adaptive_start(i0, n, o), kTile);
        const int64_t last = floordiv(adaptive_end(i1 - 1, n, o) - 1, kTile);
        max_in = std::max(max_in, last - first + 1);
        min_in = min_in.has_value() ? std::min(*min_in, last - first + 1) : last - first + 1;
        const int64_t tiles_valid = tt::div_up(i1 - i0, kTile);
        const int64_t m_last = i1 - i0 - kTile * (tiles_valid - 1);
        max_rows = std::max(max_rows, (tiles_valid - 1) * kTile * k + (k - 1) * m_last + kTile);
    }
    return {max_in, 0, 1, min_in == max_in, tt::div_up(max_rows, kTile)};
}

Footprint axis_footprint(const AxisGeom& g, int64_t block_out_tiles) {
    const int64_t out_tiles = tt::div_up(g.o, kTile);
    const int64_t pre = tt::div_up(g.p, kTile);
    int64_t max_in = 1;
    std::optional<int64_t> min_in;
    int64_t max_rows = 0;
    for (int64_t blk = 0; blk < tt::div_up(out_tiles, block_out_tiles); ++blk) {
        const int64_t i0 = kTile * blk * block_out_tiles;
        const int64_t i1 = std::min(i0 + kTile * block_out_tiles, g.o);
        const int64_t lo = std::max(i0 * g.s - g.p, int64_t{0});
        const int64_t hi = std::min((i1 - 1) * g.s - g.p + (g.k - 1) * g.d, g.n - 1);
        const int64_t first = floordiv(lo, kTile);
        const int64_t last = std::max(floordiv(hi, kTile), first);
        max_in = std::max(max_in, last - first + 1);
        min_in = min_in.has_value() ? std::min(*min_in, last - first + 1) : last - first + 1;
        const int64_t tiles_valid = tt::div_up(i1 - i0, kTile);
        const int64_t r_max =
            pre * kTile + (i0 + kTile * tiles_valid - 1) * g.s - g.p + (g.k - 1) * g.d - kTile * first;
        max_rows = std::max(max_rows, r_max + 1);
    }
    const int64_t post = std::max(int64_t{0}, tt::div_up(max_rows, kTile) - pre - max_in);
    return {max_in, pre, post, min_in == max_in, 0};
}

Footprint footprint(const AxisGeom& g, int64_t block_out_tiles) {
    if (g.ragged) {
        return ragged_footprint(g.n, g.o, g.k, block_out_tiles);
    }
    return axis_footprint(g, block_out_tiles);
}

// Python _axis_blocks: the footprint input tiles of every block along one axis.
std::vector<int64_t> axis_block_in_tiles(const AxisGeom& g, int64_t block_out_tiles) {
    std::vector<int64_t> out;
    for (int64_t blk = 0; blk < tt::div_up(tt::div_up(g.o, kTile), block_out_tiles); ++blk) {
        const int64_t i0 = kTile * blk * block_out_tiles;
        const int64_t i1 = std::min(i0 + kTile * block_out_tiles, g.o);
        int64_t first = 0;
        int64_t last = 0;
        if (g.ragged) {
            first = floordiv(adaptive_start(i0, g.n, g.o), kTile);
            last = floordiv(adaptive_end(i1 - 1, g.n, g.o) - 1, kTile);
        } else {
            first = floordiv(std::max(i0 * g.s - g.p, int64_t{0}), kTile);
            last = std::max(floordiv(std::min((i1 - 1) * g.s - g.p + (g.k - 1) * g.d, g.n - 1), kTile), first);
        }
        out.push_back(last - first + 1);
    }
    return out;
}

bool free_cut(const AxisGeom& g, int64_t block_out_tiles) {
    if (axis_reads_identity(g)) {
        return false;
    }
    const int64_t whole = axis_block_in_tiles(g, tt::div_up(g.o, kTile))[0];
    int64_t sum = 0;
    for (const int64_t t : axis_block_in_tiles(g, block_out_tiles)) {
        sum += t;
    }
    return sum == whole;
}

struct DepthFold {
    int64_t D = 1, OD = 1, k = 1, s = 1, p = 0, d = 1;
    bool ragged = false;
};

// Python BlockPlan, its cb_pages / cb_bytes dicts as fields (0 pages: the CB is not in the dict).
struct BlockPlan {
    int64_t block_out_h_tiles = 0;
    int64_t block_out_w_tiles = 0;
    Footprint h{};
    Footprint w{};
    int64_t planes = 0;
    int64_t num_units = 0;
    int64_t alias_pages = 0;
    int64_t alias_pages_wpool = 0;
    int64_t alias_bytes = 0;  // alias group A (when not identity_rows_once)
    int64_t wpool_rm_pages = 0;
    int64_t in_rows_per_batch = 0;
    int64_t in_rows_in_flight = 0;
    int64_t sections = 1;
    bool identity_rows_once = false;
    int64_t in_tiles_pages = 0;
    int64_t cols_rm_pages = 0;  // identity_rows_once
    int64_t wpool_rm_own_pages = 0;
    int64_t wpool_tiles_pages = 0;
    int64_t out_tiles_pages = 0;
    int64_t cols_rs_pages = 0;
    int64_t wpool_rs_pages = 0;
    int64_t wpool_idx_rs_pages = 0;
    int64_t out_idx_tiles_pages = 0;
    int64_t wpool_idx_tiles_pages = 0;
    int64_t wpool_idx_rm_pages = 0;
    int64_t total_bytes = 0;  // sum(cb_bytes.values())
};

BlockPlan make_plan(
    int64_t planes,
    int64_t out_ht,
    int64_t out_wt,
    int64_t bh,
    int64_t bw,
    const AxisGeom& geom_h,
    const AxisGeom& geom_w,
    const Variant& variant,
    const std::optional<DepthFold>& depth,
    bool identity_rows_once) {
    BlockPlan plan;
    plan.block_out_h_tiles = bh;
    plan.block_out_w_tiles = bw;
    plan.planes = planes;
    plan.identity_rows_once = identity_rows_once;
    const int64_t sections = depth.has_value() ? depth->k : kBlockPlanes;
    const int64_t block_out_planes = depth.has_value() ? 1 : kBlockPlanes;
    plan.sections = sections;
    const Footprint fh = footprint(geom_h, bh);
    const Footprint fw = footprint(geom_w, bw);
    plan.h = fh;
    plan.w = fw;
    const int64_t block_cols_rm_tile_rows = fw.pre_tile_rows + fw.block_in_tiles + fw.post_tile_rows;
    const int64_t block_wpool_rm_tile_rows = fh.pre_tile_rows + fh.block_in_tiles + fh.post_tile_rows;
    const int64_t cols_rm_pages = sections * block_cols_rm_tile_rows * fh.block_in_tiles;
    const int64_t wpool_rm_pages = sections * block_wpool_rm_tile_rows * bw;
    const int64_t tb_cols = tile_size(variant.cols_format());
    const int64_t tb_wpool = tile_size(variant.wpool_format());
    const int64_t tb_idx = tile_size(DataType::INT32);
    int64_t total = 0;
    if (identity_rows_once) {
        plan.alias_pages = cols_rm_pages;
        plan.alias_pages_wpool = wpool_rm_pages;
        plan.cols_rm_pages = cols_rm_pages;
        plan.wpool_rm_own_pages = wpool_rm_pages;
        total += cols_rm_pages * tb_cols + wpool_rm_pages * tb_wpool;
    } else {
        const int64_t alias_unit = std::max(tb_cols, tb_wpool);
        const int64_t alias_bytes =
            tt::round_up(std::max(cols_rm_pages * tb_cols, wpool_rm_pages * tb_wpool), alias_unit);
        plan.alias_pages = alias_bytes / tb_cols;
        plan.alias_pages_wpool = alias_bytes / tb_wpool;
        plan.alias_bytes = alias_bytes;
        total += alias_bytes;
    }
    plan.wpool_rm_pages = wpool_rm_pages;
    const int64_t rows_target = std::max(
        int64_t{1},
        std::min(tt::div_up(kReadBatchTiles, fw.block_in_tiles), kReadsPerTransactionId / (fw.block_in_tiles + 1)));
    plan.in_rows_per_batch = largest_divisor_le(fh.block_in_tiles, rows_target);
    plan.in_rows_in_flight = kInBatchesInFlight * plan.in_rows_per_batch;
    plan.in_tiles_pages = plan.in_rows_in_flight * fw.block_in_tiles;
    plan.wpool_tiles_pages = sections * bw * fh.block_in_tiles;
    plan.out_tiles_pages = kOutTilesInFlight;
    total += plan.in_tiles_pages * tile_size(variant.in_format());
    total += plan.wpool_tiles_pages * tb_wpool;
    total += kOutTilesInFlight * tile_size(variant.out_format());
    if (geom_w.ragged) {
        plan.cols_rs_pages = sections * fw.restride_tile_rows * fh.block_in_tiles;
        total += plan.cols_rs_pages * tb_cols;
    }
    if (geom_h.ragged) {
        plan.wpool_rs_pages = sections * fh.restride_tile_rows * bw;
        total += plan.wpool_rs_pages * tb_wpool;
        if (variant.with_indices) {
            plan.wpool_idx_rs_pages = plan.wpool_rs_pages;
            total += plan.wpool_rs_pages * tb_idx;
        }
    }
    if (variant.with_indices) {
        plan.out_idx_tiles_pages = kOutTilesInFlight;
        total += kOutTilesInFlight * tb_idx;
        if (variant.idx_tiles()) {
            plan.wpool_idx_tiles_pages = plan.wpool_tiles_pages;
            plan.wpool_idx_rm_pages = wpool_rm_pages;
            total += (plan.wpool_idx_tiles_pages + plan.wpool_idx_rm_pages) * tb_idx;
        }
    }
    plan.total_bytes = total;
    plan.num_units = tt::div_up(planes, block_out_planes) * tt::div_up(out_ht, bh) * tt::div_up(out_wt, bw);
    return plan;
}

bool fits(const BlockPlan& plan, const Variant& variant, int64_t s_h, int64_t s_w) {
    const int64_t p2_pitch = s_w * plan.h.block_in_tiles * kTile * (tile_size(variant.cols_format()) / kTileHw);
    const int64_t p3_pitch = s_h * plan.block_out_w_tiles * kTile * (tile_size(variant.wpool_format()) / kTileHw);
    return plan.total_bytes <= kL1CbBudget && p2_pitch < kGatherPitchLimit && p3_pitch < kGatherPitchLimit &&
           plan.in_rows_per_batch * (plan.w.block_in_tiles + 1) <= kReadsPerTransactionId;
}

bool packed_index_applies(const Variant& variant, const std::vector<AxisGeom>& axes) {
    if (!(variant.with_indices && !variant.value_32bit && !variant.avg)) {
        return false;
    }
    if (std::any_of(axes.begin(), axes.end(), [](const AxisGeom& a) { return a.ragged; })) {
        return false;
    }
    const AxisGeom& geom_w = axes.back();
    if (geom_w.k > kDestSlots32Bit) {
        return false;
    }
    const int64_t depth = axes.size() == 3 ? axes[0].n : 1;
    const int64_t h = axes[axes.size() - 2].n;
    return (depth * h + kTile) * geom_w.n + geom_w.k * geom_w.d < kPackedIndexLimit;
}

bool global_window_axes(const Variant& variant, const std::vector<AxisGeom>& axes) {
    if (!variant.avg || variant.with_indices) {
        return false;
    }
    return axes.size() == 2 && std::all_of(axes.begin(), axes.end(), [](const AxisGeom& g) {
               return g.o == 1 && g.k == g.n && g.p == 0 && g.d == 1 && !g.ragged && g.n <= kGwFace;
           });
}

// GW_READER_BODY_STRIDE = {2048: 8, 4096: 3}, per output page size; 0 elsewhere.
int64_t gw_reader_body_stride(int64_t out_page_bytes) {
    if (out_page_bytes == 2048) {
        return 8;
    }
    if (out_page_bytes == 4096) {
        return 3;
    }
    return 0;
}

// The values joined by ", " (fmt::join needs <fmt/ranges.h>, whose vector formatter clashes with tt_stl's).
template <typename Values>
std::string join_values(const Values& values) {
    std::string text;
    for (const auto& v : values) {
        text += text.empty() ? fmt::format("{}", v) : fmt::format(", {}", v);
    }
    return text;
}

std::string geometry_text(const PlanKey& key) {
    if (is_adaptive(key.mode)) {
        return fmt::format("(({}),)", join_values(key.output_size));
    }
    return fmt::format(
        "(({}), ({}), ({}), ({}), {})",
        join_values(key.kernel),
        join_values(key.stride),
        join_values(key.padding),
        join_values(key.dilation),
        key.ceil_mode ? "True" : "False");
}

AtenPoolPlan solve(const PlanKey& key) {
    namespace ct = ::aten_pool::shared_ct;
    namespace cb = ::aten_pool::cb;
    const int64_t num_grid_cores = int64_t{key.grid_x} * key.grid_y;
    const bool avg = key.mode == PoolMode::AVG || key.mode == PoolMode::ADAPTIVE_AVG;
    const bool adaptive = is_adaptive(key.mode);
    Variant variant{
        .value_32bit = key.dtype == DataType::FLOAT32 || key.dtype == DataType::INT32,
        .int_values = key.dtype == DataType::INT32,
        .with_indices = key.return_indices,
        .avg = avg,
    };
    const std::vector<AxisGeom> axes = axis_geometries(key);
    TT_FATAL(axes.size() == 2 || axes.size() == 3, "aten_pool: a pool has 2 or 3 pooled dims, got {}", axes.size());
    if (packed_index_applies(variant, axes)) {
        variant.packed_index = true;
    }

    // ---- solve_blocks ----
    const std::vector<int64_t> out_shape = output_shape_i64(
        key.x_shape, key.mode, key.kernel, key.stride, key.padding, key.dilation, key.output_size, key.ceil_mode);
    const int64_t H = key.x_shape[key.x_shape.size() - 2];
    const int64_t W = key.x_shape.back();
    const int64_t OH = out_shape[out_shape.size() - 2];
    const int64_t OW = out_shape.back();
    const int64_t out_ht = tt::div_up(OH, kTile);
    const int64_t out_wt = tt::div_up(OW, kTile);
    const AxisGeom& geom_h = axes[axes.size() - 2];
    const AxisGeom& geom_w = axes.back();
    std::optional<DepthFold> depth;
    if (axes.size() == 3) {
        const AxisGeom& g = axes[0];
        depth = DepthFold{g.n, g.o, g.k, g.s, g.p, g.d, g.ragged};
    }
    int64_t planes = 1;
    for (size_t i = 0; i + 2 < out_shape.size(); ++i) {
        planes *= out_shape[i];
    }
    auto plan = [&](int64_t bh, int64_t bw, bool identity_rows_once = false) {
        return make_plan(planes, out_ht, out_wt, bh, bw, geom_h, geom_w, variant, depth, identity_rows_once);
    };
    // A: whole planes. B: cut bands, then chunks, until the block fits.
    int64_t bh = out_ht;
    int64_t bw = out_wt;
    while (!fits(plan(bh, bw), variant, geom_h.s, geom_w.s)) {
        if (bh > 1) {
            --bh;
        } else if (bw > 1) {
            --bw;
        } else {
            throw FootprintDoesNotFit(fmt::format(
                "aten_pool: one output tile's input footprint does not fit L1 for x ({}), geometry {}",
                join_values(key.x_shape),
                geometry_text(key)));
        }
    }
    // C: occupancy, else balance (BALANCED_SPLIT).
    const int64_t units = plan(bh, bw).num_units;
    if (2 * units < num_grid_cores) {
        while (bh > 1 && plan(bh - 1, bw).num_units <= num_grid_cores) {
            --bh;
        }
        if (bh == 1) {
            while (bw > 1 && plan(bh, bw - 1).num_units <= num_grid_cores) {
                --bw;
            }
        }
    } else if (units >= num_grid_cores) {
        const int64_t eh = free_cut(geom_h, 1) ? 1 : bh;
        const int64_t ew = (eh == 1 && free_cut(geom_w, 1)) ? 1 : bw;
        if ((eh != bh || ew != bw) && fits(plan(eh, ew), variant, geom_h.s, geom_w.s)) {
            bh = eh;
            bw = ew;
        }
    }
    BlockPlan chosen = plan(bh, bw);
    if ((axis_reads_identity(geom_h) || axis_reads_identity(geom_w)) && chosen.num_units > num_grid_cores &&
        chosen.h.uniform && chosen.w.uniform) {
        BlockPlan unaliased = plan(bh, bw, true);
        if (fits(unaliased, variant, geom_h.s, geom_w.s)) {
            chosen = unaliased;
        }
    }
    const DepthFold depth_args = depth.value_or(DepthFold{});

    // ---- global_window ----
    const bool gw_applies = global_window_axes(variant, axes);
    int64_t gw_units = 1;
    for (size_t i = 0; i + 2 < key.x_shape.size(); ++i) {
        gw_units *= key.x_shape[i];
    }
    const int64_t num_units = gw_applies ? gw_units : chosen.num_units;
    const int64_t tb_in = tile_size(variant.in_format());
    const int64_t tb_out = tile_size(variant.out_format());
    const int64_t tb_cols = tile_size(variant.cols_format());
    const int64_t tb_wpool = tile_size(variant.wpool_format());
    const int64_t tb_idx = tile_size(DataType::INT32);
    int64_t gw_slot_rows = 0;
    int64_t gw_out_slots = 0;
    int64_t gw_staged = 0;
    bool gw_zero_body = false;
    if (gw_applies) {
        int64_t first_fit = kGwFace;
        for (const int64_t r : {int64_t{4}, int64_t{8}, kGwFace}) {
            if (r >= H) {
                first_fit = r;
                break;
            }
        }
        gw_slot_rows = std::max(kGwMinSlotRows, first_fit);
        TT_FATAL(gw_slot_rows == 4 || gw_slot_rows == 8 || gw_slot_rows == kGwFace, "{}", gw_slot_rows);
        // The most planes a core owns under split_work_to_cores (group 1's count).
        const int64_t per_core_max = tt::div_up(num_units, std::min(num_units, num_grid_cores));
        gw_out_slots = std::max(int64_t{1}, std::min(kGwOutSlots, per_core_max));
        // An output tile's head: its first face row rounded up to the kernels' write quantum (gw_head_bytes).
        const int64_t head_bytes = tt::round_up(
            int64_t{tt::constants::FACE_WIDTH} * tb_out / kTileHw, int64_t{::aten_pool::GW_HEAD_QUANTUM_BYTES});
        gw_staged = 1 + tt::div_up(gw_out_slots * head_bytes, tb_out);  // GW_ZERO_FIRST
        gw_zero_body = gw_reader_body_stride(tb_out) > 0;
    }

    AtenPoolPlan result;
    result.out_shape.assign(out_shape.begin(), out_shape.end());
    result.num_units = static_cast<uint32_t>(num_units);
    result.global_window = gw_applies;
    result.dest_32bit = variant.dest_32bit();

    auto cb1 = [&](uint32_t id, int64_t pages, int64_t page_bytes, DataType fmt) {
        result.cbs.push_back(CbPlan{
            .total_bytes = static_cast<uint32_t>(pages * page_bytes),
            .formats = {CbFormat{.id = id, .format = fmt, .page_bytes = static_cast<uint32_t>(page_bytes)}}});
    };
    if (gw_applies) {
        cb1(cb::GW_PLANE_SLOTS, kGwInTilesInFlight, tb_in, variant.in_format());
        cb1(cb::GW_VALUES, 2, tb_out, variant.out_format());
        cb1(cb::GW_OUT_STAGING, gw_staged, tb_out, variant.out_format());
        if (gw_zero_body) {
            cb1(cb::GW_ZERO_BODY, 1, tb_out, variant.out_format());
        }
    } else {
        cb1(cb::IN_TILES, chosen.in_tiles_pages, tb_in, variant.in_format());
        cb1(cb::WPOOL_TILES, chosen.wpool_tiles_pages, tb_wpool, variant.wpool_format());
        cb1(cb::OUT_TILES, chosen.out_tiles_pages, tb_out, variant.out_format());
        if (chosen.identity_rows_once) {
            cb1(cb::COLS_RM, chosen.cols_rm_pages, tb_cols, variant.cols_format());
            cb1(cb::WPOOL_RM, chosen.wpool_rm_own_pages, tb_wpool, variant.wpool_format());
        } else {
            result.cbs.push_back(CbPlan{
                .total_bytes = static_cast<uint32_t>(chosen.alias_bytes),
                .formats = {
                    CbFormat{
                        .id = cb::COLS_RM,
                        .format = variant.cols_format(),
                        .page_bytes = static_cast<uint32_t>(tb_cols)},
                    CbFormat{
                        .id = cb::WPOOL_RM,
                        .format = variant.wpool_format(),
                        .page_bytes = static_cast<uint32_t>(tb_wpool)}}});
        }
    }
    if (variant.with_indices) {
        cb1(cb::OUT_IDX_TILES, chosen.out_idx_tiles_pages, tb_idx, DataType::INT32);
    }
    if (variant.idx_tiles()) {
        cb1(cb::WPOOL_IDX_TILES, chosen.wpool_idx_tiles_pages, tb_idx, DataType::INT32);
        cb1(cb::WPOOL_IDX_RM, chosen.wpool_idx_rm_pages, tb_idx, DataType::INT32);
    }
    if (geom_w.ragged) {
        cb1(cb::COLS_RS, chosen.cols_rs_pages, tb_cols, variant.cols_format());
    }
    if (geom_h.ragged) {
        cb1(cb::WPOOL_RS, chosen.wpool_rs_pages, tb_wpool, variant.wpool_format());
        if (variant.with_indices) {
            cb1(cb::WPOOL_IDX_RS, chosen.wpool_idx_rs_pages, tb_idx, DataType::INT32);
        }
    }

    if (variant.dest_32bit()) {
        std::vector<std::pair<uint32_t, DataType>> formats;
        if (gw_applies) {
            formats = {{cb::GW_PLANE_SLOTS, variant.in_format()}};
        } else {
            formats = {
                {cb::IN_TILES, variant.in_format()},
                {cb::COLS_RM, variant.cols_format()},
                {cb::WPOOL_TILES, variant.wpool_format()},
                {cb::WPOOL_RM, variant.wpool_format()}};
        }
        if (variant.idx_tiles()) {
            formats.emplace_back(cb::WPOOL_IDX_TILES, DataType::INT32);
            formats.emplace_back(cb::WPOOL_IDX_RM, DataType::INT32);
        }
        if (geom_w.ragged) {
            formats.emplace_back(cb::COLS_RS, variant.cols_format());
        }
        if (geom_h.ragged) {
            formats.emplace_back(cb::WPOOL_RS, variant.wpool_format());
            if (variant.with_indices) {
                formats.emplace_back(cb::WPOOL_IDX_RS, DataType::INT32);
            }
        }
        for (const auto& [id, fmt] : formats) {
            if (fmt == DataType::INT32) {
                result.unpack_to_dest_fp32_cbs.push_back(id);
            }
        }
    }

    const int64_t out_rot_banks = (key.out_in_dram && !gw_applies) ? key.dram_banks : 0;
    auto& a = result.shared_ct_args;
    auto set = [&a](uint32_t slot, int64_t v) { a[slot] = static_cast<uint32_t>(v); };
    set(ct::CB_IN_TILES, cb::IN_TILES);
    set(ct::CB_COLS_RM, cb::COLS_RM);
    set(ct::CB_WPOOL_TILES, cb::WPOOL_TILES);
    set(ct::CB_WPOOL_RM, cb::WPOOL_RM);
    set(ct::CB_OUT_TILES, cb::OUT_TILES);
    set(ct::H, H);
    set(ct::W, W);
    set(ct::OH, OH);
    set(ct::OW, OW);
    set(ct::KH, geom_h.k);
    set(ct::KW, geom_w.k);
    set(ct::SH, geom_h.s);
    set(ct::SW, geom_w.s);
    set(ct::PT, geom_h.p);
    set(ct::PL, geom_w.p);
    set(ct::DH, geom_h.d);
    set(ct::DW, geom_w.d);
    set(ct::PLANES, chosen.planes);
    set(ct::BLOCK_PLANES, chosen.sections);
    set(ct::BLOCK_OUT_H_TILES, chosen.block_out_h_tiles);
    set(ct::BLOCK_OUT_W_TILES, chosen.block_out_w_tiles);
    set(ct::BLOCK_IN_H_TILES, chosen.h.block_in_tiles);
    set(ct::BLOCK_IN_W_TILES, chosen.w.block_in_tiles);
    set(ct::PRE_TILE_ROWS_H, chosen.h.pre_tile_rows);
    set(ct::POST_TILE_ROWS_H, chosen.h.post_tile_rows);
    set(ct::PRE_TILE_ROWS_W, chosen.w.pre_tile_rows);
    set(ct::POST_TILE_ROWS_W, chosen.w.post_tile_rows);
    set(ct::ALIAS_PAGES, chosen.alias_pages);
    set(ct::IN_PAGE_BYTES, tb_in);
    set(ct::OUT_PAGE_BYTES, tb_out);
    set(ct::IN_ROWS_PER_BATCH, chosen.in_rows_per_batch);
    set(ct::IN_ROWS_IN_FLIGHT, chosen.in_rows_in_flight);
    set(ct::IN_W_VALID_ROWS, W % kTile);
    set(ct::IN_H_VALID_ROWS, H % kTile);
    set(ct::FILL_IDENTITY_W, axis_reads_identity(geom_w) ? 1 : 0);
    set(ct::FILL_IDENTITY_H, axis_reads_identity(geom_h) ? 1 : 0);
    set(ct::OUT_VALID_ROWS, OH % kTile);
    set(ct::OUT_VALID_COLS, OW % kTile);
    set(ct::VALUE_32BIT, variant.value_32bit ? 1 : 0);
    set(ct::INT_VALUES, variant.int_values ? 1 : 0);
    set(ct::WITH_INDICES, variant.with_indices ? 1 : 0);
    set(ct::CB_WPOOL_IDX_TILES, cb::WPOOL_IDX_TILES);
    set(ct::CB_WPOOL_IDX_RM, cb::WPOOL_IDX_RM);
    set(ct::CB_OUT_IDX_TILES, cb::OUT_IDX_TILES);
    set(ct::ALIAS_PAGES_WPOOL, chosen.alias_pages_wpool);
    set(ct::IDX_PAGE_BYTES, tb_idx);
    set(ct::TRIM_LAST_ROW, 0);  // TRIM_PADDED_READS is off
    set(ct::TRIM_LAST_COL, 0);
    set(ct::READ_BATCHES_ON_WIRE, std::min(kReadBatchesOnWire, kInBatchesInFlight));
    set(ct::DEPTH_FOLD, depth.has_value() ? 1 : 0);
    set(ct::D, depth_args.D);
    set(ct::OD, depth_args.OD);
    set(ct::KD, depth_args.k);
    set(ct::SD, depth_args.s);
    set(ct::PD, depth_args.p);
    set(ct::DD, depth_args.d);
    set(ct::AVG, variant.avg ? 1 : 0);
    set(ct::COUNT_INCLUDE_PAD, (variant.avg && key.count_include_pad && !adaptive) ? 1 : 0);
    set(ct::OVERRIDE_RECIP_BITS,
        (variant.avg && key.divisor_override.has_value()) ? recip_bits(*key.divisor_override) : 0);
    set(ct::AVG_TAPS_PER_PASS, variant.avg ? std::max(int64_t{2}, std::min(kAvgTapsPerPass, kDestSlots32Bit)) : 0);
    set(ct::IDENTITY_ROWS_ONCE, chosen.identity_rows_once ? 1 : 0);
    set(ct::RAGGED_H, geom_h.ragged ? 1 : 0);
    set(ct::RAGGED_W, geom_w.ragged ? 1 : 0);
    set(ct::RAGGED_D, depth_args.ragged ? 1 : 0);
    set(ct::ADAPTIVE, adaptive ? 1 : 0);
    set(ct::CB_COLS_RS, cb::COLS_RS);
    set(ct::CB_WPOOL_RS, cb::WPOOL_RS);
    set(ct::CB_WPOOL_IDX_RS, cb::WPOOL_IDX_RS);
    set(ct::RS_TILE_ROWS_W, chosen.w.restride_tile_rows);
    set(ct::RS_TILE_ROWS_H, chosen.h.restride_tile_rows);
    set(ct::GLOBAL_WINDOW, gw_applies ? 1 : 0);
    set(ct::GW_SLOT_ROWS, gw_slot_rows);
    set(ct::GW_PLANES_PER_TILE, gw_applies ? 4 * (kGwFace / gw_slot_rows) : 0);
    set(ct::CB_GW_PLANE_SLOTS, cb::GW_PLANE_SLOTS);
    set(ct::CB_GW_VALUES, cb::GW_VALUES);
    set(ct::CB_GW_OUT_STAGING, cb::GW_OUT_STAGING);
    set(ct::GW_IN_TILES_IN_FLIGHT, kGwInTilesInFlight);
    set(ct::GW_READ_TILES_ON_WIRE, std::min(kGwReadTilesOnWire, kGwInTilesInFlight));
    set(ct::GW_OUT_SLOTS, gw_out_slots);
    set(ct::GW_ZERO_FIRST, 1);
    set(ct::GW_READER_BODY_STRIDE, gw_applies ? gw_reader_body_stride(tb_out) : 0);
    set(ct::CB_GW_ZERO_BODY, cb::GW_ZERO_BODY);
    set(ct::PACKED_INDEX, variant.packed_index ? 1 : 0);
    set(ct::OUT_ROT_BANKS, out_rot_banks);
    return result;
}

}  // namespace planner_detail

int64_t pooled_size(int64_t n, int64_t k, int64_t s, int64_t p, int64_t d, bool ceil_mode) {
    return planner_detail::out_size(n, k, s, p, d, ceil_mode);
}

std::vector<uint32_t> pool_output_shape(const std::vector<uint32_t>& x_shape, const AtenPoolParams& attrs) {
    const std::vector<int64_t> shape = planner_detail::output_shape_i64(
        x_shape,
        attrs.mode,
        attrs.kernel,
        attrs.stride,
        attrs.padding,
        attrs.dilation,
        attrs.output_size,
        attrs.ceil_mode);
    std::vector<uint32_t> out;
    out.reserve(shape.size());
    for (const int64_t v : shape) {
        out.push_back(v < 1 ? 0u : static_cast<uint32_t>(v));  // a size < 1 reads as 0 (the entry refuses it)
    }
    return out;
}

uint32_t recip_bits(int64_t d) {
    TT_FATAL(d != 0, "aten_pool: recip_bits of 0");
    const uint32_t sign = d < 0 ? 0x80000000u : 0u;
    const uint64_t m = d < 0 ? (~static_cast<uint64_t>(d) + 1) : static_cast<uint64_t>(d);
    uint32_t e = 0;  // floor(log2 m)
    while ((m >> (e + 1)) != 0) {
        ++e;
    }
    if ((m & (m - 1)) == 0) {
        return sign | ((127u - e) << 23);
    }
    const unsigned __int128 num = static_cast<unsigned __int128>(1) << (e + 1 + 23);
    auto q = static_cast<uint64_t>(num / m);
    const auto r = static_cast<uint64_t>(num % m);
    if (2 * static_cast<unsigned __int128>(r) > m || (2 * static_cast<unsigned __int128>(r) == m && (q & 1) != 0)) {
        ++q;
    }
    if ((q >> 24) != 0) {
        return sign | ((127u - e) << 23);
    }
    return sign | ((127u - (e + 1)) << 23) | static_cast<uint32_t>(q & 0x7FFFFF);
}

const AtenPoolPlan& solve_plan(const PlanKey& key) {
    static ttsl::Indestructible<std::mutex> mutex;
    static ttsl::Indestructible<std::map<PlanKey, AtenPoolPlan>> memo;
    const std::lock_guard<std::mutex> lock(mutex.get());
    auto& plans = memo.get();
    if (const auto it = plans.find(key); it != plans.end()) {
        return it->second;
    }
    // A FootprintDoesNotFit leaves no entry: the next call refuses again.
    return plans.emplace(key, planner_detail::solve(key)).first->second;
}

}  // namespace ttnn::operations::aten_pool
