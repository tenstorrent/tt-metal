// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The planner of aten_strided_copy: the Python taggers, select_regime, pre_transpose_view and every planning step of
// aten_strided_copy_program_descriptor.py, solved from integers only (aten_strided_copy_planner.hpp).

#include "aten_strided_copy_planner.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt_stl/reflection.hpp>

#include "kernels/aten_strided_copy_args.hpp"

namespace ttnn::operations::aten_strided_copy {

using namespace tt::tt_metal;
namespace asc = ::aten_strided_copy;

namespace planner_impl {
namespace {

using I = int64_t;
using CtArg = std::variant<uint32_t, TensorRole>;

constexpr I TILE = tt::constants::TILE_HEIGHT;
constexpr I FACE = tt::constants::FACE_HEIGHT;
constexpr I NUM_FACES = tt::constants::TILE_HW / tt::constants::FACE_HW;

// ---- the Python module's knobs that genuinely vary per view (the ones it only ever set to one value collapse) ----
constexpr I BLOCK_TILES_CAP = 32;                // output tiles per CB handshake / read barrier
constexpr I TILE_CB_DEPTH = 2;                   // cb_tile_block depth in blocks
constexpr I SRC_TILES_CB_DEPTH = 2;              // cb_src_tiles depth in blocks (tile_transpose)
constexpr I MIN_TILES_PER_CORE = 4;              // row_gather grid sizing
constexpr I MIN_TILES_PER_CORE_COPY = 3;         // plain tile_copy views
constexpr I MIN_TILES_PER_CORE_SPREAD = 1;       // light / element gather / transpose views
constexpr I MIN_TILES_PER_CORE_REPEAT = 2;       // tile_copy_repeat views
constexpr I LIGHT_VIEW_MAX_ROWS = 1;             // output matrices of at most this many rows are light
constexpr I STREAM_PUSH_TILES_TRANSPOSE = 1;     // streaming push sub-block (transposes only)
constexpr I NOC_MAX_TRANSACTION_ID = 15;         // transaction ids 1..15
constexpr I GATHER_GROUP_EXTENT = TILE;          // row_gather gather-group cap
constexpr I GATHER_CHUNK_ROWS = 4;               // row_gather rows per transaction-id chunk
constexpr I GATHER_MERGE_ROWS = 2;               // bands of >= this many rows: one merged DRAM read
constexpr I GATHER_SPLIT_ROWS = 1;               // the writer stages / moves the odd rows
constexpr I GATHER_STAGING_BUDGET = 192 * 1024;  // bytes of row_gather staging per core
constexpr I GATHER_SHARE_STAGERS = 1;            // shared staging: the reader stages alone
constexpr I MAX_DRAM_READ_ALIGNMENT = 64;        // bytes, the largest NoC DRAM read alignment of the archs
constexpr I ELEMENT_STAGE_BUDGET = 64 * 1024;    // bytes of SEGMENT staging per gathering RISC
// chunks per row_shuffle reader push (one NoC transaction id each): the packer starts on the first chunks while the
// rest are on the wire (Perf 1, measured: 4 of 16)
constexpr I ROW_SHUFFLE_PUSH_CHUNKS = 4;
// units: views of at most this many split each unit by face column (q-split, twice the cores); measured 32-token Qwen3
// head split f32 4452 -> 3437 ns, while 32 units ran 3-5 % slower (Perf 2)
constexpr I ROW_SHUFFLE_QSPLIT_MAX_UNITS = 16;
constexpr I ROW_SHUFFLE_KF_BF16 = 8;  // faces per srcA unpack + math MOP batch, bfloat16 (Perf 3: 39 -> 12-14 ns/face)
// faces per unpack-to-DEST batch, 4-byte dtypes (Perf 2: 77 -> 17 ns per face): face-column-major or q-split reads
// deliver one face column at a time, chunk-major reads whole chunks
constexpr I ROW_SHUFFLE_KF_WIDE_FACE_COLUMN = 8;
constexpr I ROW_SHUFFLE_KF_WIDE_CHUNK = 16;
// transposed window (Perf 2): the writer assembles pre-transpose rows [SPLIT_ROW, TILE) beside the reader (two RISCs
// issuing reads), which needs the core's tiles in one block of at most SPLIT_CAP tiles (L1: two tile CBs + both RISCs'
// staging, < 700 KB at 64 4-byte tiles); a core with more runs the reader alone
constexpr I TRANSPOSE_WINDOW_SPLIT_ROW = FACE;  // rows: the split at the face boundary
constexpr I TRANSPOSE_WINDOW_SPLIT_CAP = 64;    // tiles

uint32_t u32(I v) { return static_cast<uint32_t>(v); }  // wraps mod 2^32, as the Python's `& _U32`

struct Dim {
    I extent = 1;
    I step = 0;
    I dst = 0;
};
using Walk = std::vector<Dim>;

void pad_walk(Walk& walk) {
    TT_FATAL(walk.size() <= asc::MAX_WALK_RANK, "aten_strided_copy: walk rank {} exceeds the walk slots", walk.size());
    walk.resize(asc::MAX_WALK_RANK, Dim{1, 0, 0});
}

I walk_volume(const Walk& walk) {
    I v = 1;
    for (const auto& d : walk) {
        v *= d.extent;
    }
    return v;
}

I live_rank(const Walk& walk) {
    I r = 1;
    for (size_t d = 0; d < walk.size(); ++d) {
        if (walk[d].extent > 1) {
            r = static_cast<I>(d) + 1;
        }
    }
    return r;
}

I out_tiles(const std::vector<I>& size) {
    const size_t n = size.size();
    I v = 1;
    for (size_t k = 0; k + 2 < n; ++k) {
        v *= size[k];
    }
    const I H_o = n >= 2 ? size[n - 2] : 1;
    return v * tt::div_up(H_o, TILE) * tt::div_up(size[n - 1], TILE);
}

std::array<I, 3> split_position(I e, I W, I H) { return {e / (W * H), (e % (W * H)) / W, e % W}; }

void append(std::vector<uint32_t>& v, const std::array<I, 3>& p) {
    for (I x : p) {
        v.push_back(u32(x));
    }
}

// ---------------- taggers ----------------

bool covers_storage_once(std::vector<std::pair<I, I>> dims, I offset, I numel) {
    if (offset != 0) {
        return false;
    }
    std::stable_sort(dims.begin(), dims.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    I expect = 1;
    for (const auto& [z, t] : dims) {
        if (t != expect) {
            return false;
        }
        expect *= z;
    }
    return expect == numel;
}

ViewKind tag_view_kind(const std::vector<I>& src, const std::vector<I>& size, const std::vector<I>& stride, I offset) {
    const size_t n = size.size();
    const I W_o = size[n - 1];
    const I t_w = stride[n - 1];
    const I H_o = n > 1 ? size[n - 2] : 1;
    const I t_h = n > 1 ? stride[n - 2] : 0;
    if (W_o > 1 && t_w != 1) {
        if (t_w > 1 && H_o > 1 && t_h == 1) {
            return ViewKind::TRANSPOSE;
        }
        return ViewKind::GENERAL;
    }
    std::vector<std::pair<I, I>> live;
    for (size_t k = 0; k < n; ++k) {
        if (size[k] > 1 && stride[k] != 0) {
            live.emplace_back(size[k], stride[k]);
        }
    }
    I numel = 1;
    for (I d : src) {
        numel *= d;
    }
    if (!covers_storage_once(live, offset, numel)) {
        return ViewKind::SLICE;
    }
    for (size_t k = 0; k < n; ++k) {
        if (size[k] > 1 && stride[k] == 0) {
            return ViewKind::EXPAND;
        }
    }
    return ViewKind::ROWS;
}

// tag_alignment / _runs_aligned_at at granule g, for runs of length L, M runs per output matrix, s apart
Alignment run_alignment(
    const std::vector<I>& src, const std::vector<I>& size, const std::vector<I>& stride, I offset, I L, I M, I s, I g) {
    const I W = src.back();
    const I H = src.size() > 1 ? src[src.size() - 2] : 1;
    std::vector<std::pair<I, I>> outer;
    for (size_t k = 0; k + 2 < size.size(); ++k) {
        if (size[k] > 1) {
            outer.emplace_back(size[k], stride[k]);
        }
    }
    auto steps = outer;
    if (M > 1) {
        steps.emplace_back(M, s);
    }
    bool w_ok = true;
    if (W % g == 0) {
        w_ok = offset % g == 0;
        for (const auto& st : steps) {
            w_ok = w_ok && st.second % g == 0;
        }
    } else {
        w_ok = offset % W % g == 0;
        I span = offset % W + L;
        for (const auto& [z, t] : steps) {
            w_ok = w_ok && t % W % g == 0;
            span += (z - 1) * (t % W);
        }
        w_ok = w_ok && span <= W;
    }
    if (!w_ok) {
        return Alignment::W_NON_ALIGNED;
    }
    if (M > 1 && s != W) {
        return Alignment::H_NON_ALIGNED;
    }
    if (H == 1) {
        return M == 1 ? Alignment::TILE_ALIGNED : Alignment::H_NON_ALIGNED;
    }
    I span = offset % W + L;
    for (const auto& [z, t] : outer) {
        span += (z - 1) * (t % W);
    }
    if (span > W) {
        return Alignment::H_NON_ALIGNED;
    }
    bool rows_ok = true;
    if (H % g == 0) {
        rows_ok = offset / W % g == 0;
        for (const auto& o : outer) {
            rows_ok = rows_ok && o.second / W % g == 0;
        }
    } else {
        rows_ok = offset / W % H % g == 0;
        I rows = offset / W % H + M;
        for (const auto& [z, t] : outer) {
            rows_ok = rows_ok && t / W % H % g == 0;
            rows += (z - 1) * (t / W % H);
        }
        rows_ok = rows_ok && rows <= H;
    }
    return rows_ok ? Alignment::TILE_ALIGNED : Alignment::H_NON_ALIGNED;
}

ViewAxes tag(const std::vector<I>& src, const std::vector<I>& size, const std::vector<I>& stride, I offset) {
    const ViewKind kind = tag_view_kind(src, size, stride, offset);
    if (kind == ViewKind::GENERAL) {
        return {kind, Alignment::W_NON_ALIGNED};
    }
    const size_t n = size.size();
    const I H_o = n > 1 ? size[n - 2] : 1;
    const I t_h = n > 1 ? stride[n - 2] : 0;
    const bool tr = kind == ViewKind::TRANSPOSE;
    const I L = tr ? H_o : size[n - 1];
    const I M = tr ? size[n - 1] : H_o;
    const I s = tr ? stride[n - 1] : t_h;
    return {kind, run_alignment(src, size, stride, offset, L, M, s, TILE)};
}

bool runs_aligned_at(
    const std::vector<I>& src, const std::vector<I>& size, const std::vector<I>& stride, I offset, I g) {
    const size_t n = size.size();
    const I H_o = n > 1 ? size[n - 2] : 1;
    const I t_h = n > 1 ? stride[n - 2] : 0;
    return run_alignment(src, size, stride, offset, size[n - 1], H_o, t_h, g) == Alignment::TILE_ALIGNED;
}

Regime regime_of(const ViewAxes& axes, const std::vector<I>& size, const std::vector<I>& stride) {
    bool repeat = false;
    for (size_t k = 0; k < size.size(); ++k) {
        repeat = repeat || (size[k] > 1 && stride[k] == 0);
    }
    if (axes.view_kind == ViewKind::GENERAL) {
        return Regime::ELEMENT_GATHER_GENERAL;
    }
    if (axes.alignment == Alignment::W_NON_ALIGNED) {
        return Regime::ELEMENT_GATHER_TILE;
    }
    if (axes.view_kind == ViewKind::TRANSPOSE) {
        return Regime::TILE_TRANSPOSE;
    }
    if (axes.alignment == Alignment::H_NON_ALIGNED) {
        return Regime::ROW_GATHER;
    }
    if (repeat) {
        return Regime::TILE_COPY_REPEAT;
    }
    return Regime::TILE_COPY;
}

// ---------------- walks ----------------

struct TileWalk {
    Walk walk;
    I src_base_tile = 0;
    I valid_rows = 0;
    I valid_cols = 0;
    I tensor_out_tiles = 0;
};

TileWalk derive_tile_walk(
    const std::vector<I>& src, const std::vector<I>& size, const std::vector<I>& stride, I offset) {
    const I W = src.back();
    const I H = src.size() >= 2 ? src[src.size() - 2] : 1;
    const I stc = tt::div_up(W, TILE);
    const I str = tt::div_up(H, TILE);
    auto tile_of = [&](I e) {
        const I m = e / (W * H);
        const I rem = e % (W * H);
        const I row = rem / W;
        const I col = rem % W;
        return std::array<I, 3>{((m * str) + row / TILE) * stc + col / TILE, row % TILE, col % TILE};
    };
    const size_t n = size.size();
    const I W_o = size[n - 1];
    const I H_o = n >= 2 ? size[n - 2] : 1;
    const I otc = tt::div_up(W_o, TILE);
    const I otr = tt::div_up(H_o, TILE);
    const auto base = tile_of(offset);
    TT_FATAL(base[1] == 0 && base[2] == 0, "tile_aligned view must start at in-tile position (0, 0)");
    const I tc_stride = otc > 1 ? tile_of(offset + TILE * stride[n - 1])[0] - base[0] : 0;
    const I tr_stride = otr > 1 ? tile_of(offset + TILE * stride[n - 2])[0] - base[0] : 0;
    TileWalk tw;
    tw.walk = {Dim{otc, tc_stride, 1}, Dim{otr, tr_stride, otc}};
    Walk outer;
    I dst_stride = otc * otr;
    for (I k = static_cast<I>(n) - 3; k >= 0; --k) {
        if (size[k] > 1) {
            const I s = tile_of(offset + stride[k])[0] - base[0];
            if (!outer.empty() && s == outer.back().extent * outer.back().step) {
                outer.back().extent *= size[k];
            } else {
                outer.push_back(Dim{size[k], s, dst_stride});
            }
        }
        dst_stride *= size[k];
    }
    tw.walk.insert(tw.walk.end(), outer.begin(), outer.end());
    pad_walk(tw.walk);
    tw.src_base_tile = base[0];
    tw.valid_rows = H_o - TILE * (otr - 1);
    tw.valid_cols = W_o - TILE * (otc - 1);
    tw.tensor_out_tiles = out_tiles(size);
    TT_FATAL(tw.tensor_out_tiles == walk_volume(tw.walk), "aten_strided_copy: tile walk does not cover the output");
    return tw;
}

struct RepeatWalk {
    Walk reader;
    Walk writer;
    I num_repeat_dims = 0;
    I repeat_extent = 1;
};

RepeatWalk derive_repeat_walk(const Walk& walk) {
    Walk repeat;
    Walk distinct(walk.begin(), walk.begin() + 2);
    for (size_t d = 2; d < walk.size(); ++d) {
        if (walk[d].extent > 1 && walk[d].step == 0) {
            repeat.push_back(walk[d]);
        } else if (walk[d].extent > 1) {
            distinct.push_back(walk[d]);
        }
    }
    RepeatWalk r;
    r.writer = repeat;
    r.writer.insert(r.writer.end(), distinct.begin(), distinct.end());
    r.num_repeat_dims = static_cast<I>(repeat.size());
    r.repeat_extent = walk_volume(repeat);
    r.reader = distinct;
    pad_walk(r.reader);
    pad_walk(r.writer);
    return r;
}

Walk transpose_dst_strides(Walk walk, size_t col_dim, size_t row_dim) {
    walk[col_dim].dst = walk[row_dim].extent;
    walk[row_dim].dst = 1;
    return walk;
}

std::vector<uint32_t> class_run_table(I cls, I valid_rows, I valid_cols, I face_row_bytes) {
    const I face_bytes = FACE * face_row_bytes;
    const I rows = (cls & asc::ROW_PARTIAL) != 0 ? valid_rows : TILE;
    const bool col_partial = (cls & asc::COL_PARTIAL) != 0;
    const bool right_faces_empty = col_partial && valid_cols <= FACE;
    struct Seg {
        bool data;
        I a;
        I b;
    };
    std::vector<Seg> segments;
    for (I f = 0; f < NUM_FACES; ++f) {
        const I p = f / 2;
        const I q = f % 2;
        const I n_p = std::min(std::max<I>(rows - FACE * p, 0), FACE);
        const I data = (right_faces_empty && q == 1) ? 0 : n_p * face_row_bytes;
        const I start = f * face_bytes;
        const Seg parts[2] = {{true, start, start + data}, {false, start + data, start + face_bytes}};
        for (const auto& sg : parts) {
            if (sg.b == sg.a) {
                continue;
            }
            if (!segments.empty() && segments.back().data == sg.data && segments.back().b == sg.a) {
                segments.back().b = sg.b;
            } else {
                segments.push_back(sg);
            }
        }
    }
    std::vector<uint32_t> data_runs;
    std::vector<uint32_t> zero_runs;
    for (const auto& sg : segments) {
        (sg.data ? data_runs : zero_runs).push_back(u32((sg.a << asc::RUN_START_SHIFT) | (sg.b - sg.a)));
    }
    TT_FATAL(
        data_runs.size() <= asc::MAX_DATA_RUNS && zero_runs.size() <= asc::MAX_ZERO_RUNS,
        "aten_strided_copy: class run table overflow");
    std::vector<uint32_t> t{u32(static_cast<I>(data_runs.size())), u32(static_cast<I>(zero_runs.size()))};
    t.insert(t.end(), data_runs.begin(), data_runs.end());
    t.resize(2 + asc::MAX_DATA_RUNS, 0u);
    t.insert(t.end(), zero_runs.begin(), zero_runs.end());
    t.resize(asc::CLASS_TABLE_WORDS, 0u);
    return t;
}

std::vector<uint32_t> class_tables(I valid_rows, I valid_cols, I face_row_bytes) {
    std::vector<uint32_t> t;
    for (I cls = 1; cls <= asc::NUM_PARTIAL_CLASSES; ++cls) {
        const auto one = class_run_table(cls, valid_rows, valid_cols, face_row_bytes);
        t.insert(t.end(), one.begin(), one.end());
    }
    return t;
}

struct RgWalk {
    Walk walk;
    size_t col_dim = 0;
    size_t row_dim = 1;
    I row_delta = 0;
    std::optional<I> row_tile_step;
    I W = 0;
    I H = 0;
    I src_tile_cols = 0;
    I src_tiles_per_matrix = 0;
    I valid_rows = 0;
    I valid_cols = 0;
    I tensor_out_tiles = 0;
    I gather_extent = 1;
};

RgWalk derive_row_gather_walk(
    const std::vector<I>& src, const std::vector<I>& size, const std::vector<I>& stride, I group_cap) {
    RgWalk rg;
    const I W = src.back();
    const I H = src.size() >= 2 ? src[src.size() - 2] : 1;
    const I stc = tt::div_up(W, TILE);
    const I str = tt::div_up(H, TILE);
    const size_t n = size.size();
    const I W_o = size[n - 1];
    const I H_o = n >= 2 ? size[n - 2] : 1;
    const I otc = tt::div_up(W_o, TILE);
    const I otr = tt::div_up(H_o, TILE);
    const I t_h = n >= 2 ? stride[n - 2] : 0;
    const Dim tc{otc, otc > 1 ? TILE * stride[n - 1] : 0, 1};
    const Dim tr{otr, otr > 1 ? TILE * t_h : 0, otc};
    Walk outer;
    I dst_stride = otc * otr;
    for (I k = static_cast<I>(n) - 3; k >= 0; --k) {
        if (size[k] > 1) {
            if (!outer.empty() && stride[k] == outer.back().extent * outer.back().step) {
                outer.back().extent *= size[k];
            } else {
                outer.push_back(Dim{size[k], stride[k], dst_stride});
            }
        }
        dst_stride *= size[k];
    }
    auto rows_per_step = [&](I delta) { return (delta % W == 0 && delta < W * H) ? delta / W : I{0}; };
    rg.walk = {tc, tr};
    rg.walk.insert(rg.walk.end(), outer.begin(), outer.end());
    std::optional<std::pair<I, size_t>> best;
    for (size_t i = 0; i < outer.size(); ++i) {
        const I d = rows_per_step(outer[i].step);
        if (d > 0 && d < TILE && (!best.has_value() || std::pair<I, size_t>{d, i} < *best)) {
            best = std::pair<I, size_t>{d, i};
        }
    }
    if (best.has_value()) {
        const auto [d, i] = *best;
        const Dim o = outer[i];
        const I cap = std::min({group_cap, TILE / d, o.extent});
        I group = 1;
        for (I g = 1; g <= cap; ++g) {
            if (o.extent % g == 0) {
                group = g;
            }
        }
        Walk rest(outer.begin(), outer.begin() + static_cast<std::ptrdiff_t>(i));
        if (group < o.extent) {
            rest.push_back(Dim{o.extent / group, group * o.step, group * o.dst});
        }
        rest.insert(rest.end(), outer.begin() + static_cast<std::ptrdiff_t>(i) + 1, outer.end());
        if (group > 1 && 3 + rest.size() <= asc::MAX_WALK_RANK) {
            rg.walk = {Dim{group, o.step, o.dst}, tc, tr};
            rg.walk.insert(rg.walk.end(), rest.begin(), rest.end());
            rg.col_dim = 1;
            rg.row_dim = 2;
            rg.gather_extent = group;
        }
    }
    pad_walk(rg.walk);
    rg.tensor_out_tiles = out_tiles(size);
    TT_FATAL(rg.tensor_out_tiles == walk_volume(rg.walk), "aten_strided_copy: row walk does not cover the output");
    rg.row_delta = H_o > 1 ? t_h : 0;
    if (rg.row_delta % (W * H) == 0) {
        rg.row_tile_step = rg.row_delta / (W * H) * str * stc;
    }
    rg.W = W;
    rg.H = H;
    rg.src_tile_cols = stc;
    rg.src_tiles_per_matrix = str * stc;
    rg.valid_rows = H_o - TILE * (otr - 1);
    rg.valid_cols = W_o - TILE * (otc - 1);
    return rg;
}

bool consecutive_rows(const RgWalk& rg) {
    return !rg.row_tile_step.has_value() && split_position(rg.row_delta, rg.W, rg.H) == std::array<I, 3>{0, 1, 0};
}

std::optional<std::pair<I, I>> share_group_shape(const RgWalk& rg, I tensor_out_tiles, I grid_cells) {
    const I G = rg.gather_extent;
    if (G < 2 || rg.col_dim != 1 || rg.row_tile_step.value_or(0) == 0) {
        return std::nullopt;
    }
    if (rg.row_delta == 0) {
        return std::nullopt;
    }
    for (I c = 1; c < G; ++c) {
        if (G % c == 0 && c >= MIN_TILES_PER_CORE && c <= BLOCK_TILES_CAP && tensor_out_tiles / c <= grid_cells) {
            TT_FATAL(tensor_out_tiles % c == 0, "aten_strided_copy: the walk is whole gather groups");
            return std::pair<I, I>{G / c, c};
        }
    }
    return std::nullopt;
}

struct StartState {
    std::vector<I> idx;
    std::vector<I> levels;  // 3 words per level
    I dst_page = 0;
    I src_tile = 0;
};

std::vector<I> digits(I start, const Walk& walk) {
    std::vector<I> idx;
    I rem = start;
    for (const auto& d : walk) {
        idx.push_back(rem % d.extent);
        rem /= d.extent;
    }
    return idx;
}

StartState element_start_state(I start, const Walk& walk, I W, I H, I offset) {
    StartState s;
    s.idx = digits(start, walk);
    for (size_t d = 0; d < walk.size(); ++d) {
        I e = offset;
        for (size_t k = d; k < walk.size(); ++k) {
            e += s.idx[k] * walk[k].step;
        }
        const auto p = split_position(e, W, H);
        s.levels.insert(s.levels.end(), p.begin(), p.end());
    }
    for (size_t k = 0; k < walk.size(); ++k) {
        s.dst_page += s.idx[k] * walk[k].dst;
    }
    return s;
}

StartState walk_start_state(I start, const Walk& walk, I src_base_tile) {
    StartState s;
    s.idx = digits(start, walk);
    s.src_tile = src_base_tile;
    for (size_t k = 0; k < walk.size(); ++k) {
        s.src_tile += s.idx[k] * walk[k].step;
        s.dst_page += s.idx[k] * walk[k].dst;
    }
    return s;
}

struct Assignment {
    CoreCoord core;
    I first = 0;
    I count = 0;
};

enum class StartKind : uint8_t { TILE_KIND, FACE_KIND, SEGMENT_KIND };

std::vector<uint32_t> reader_start_table(
    StartKind kind,
    const std::vector<Assignment>& assignments,
    I table_cores,
    I rect_w,
    I repeat_extent,
    const Walk& reader_walk,
    I src_base_tile,
    I W,
    I H,
    I offset) {
    const uint32_t words = kind == StartKind::TILE_KIND   ? asc::TILE_START_ENTRY
                           : kind == StartKind::FACE_KIND ? asc::FACE_START_ENTRY
                                                          : asc::SEGMENT_START_ENTRY;
    std::vector<uint32_t> table{u32(rect_w)};
    for (I k = 0; k < table_cores; ++k) {
        if (k >= static_cast<I>(assignments.size())) {
            table.resize(table.size() + words, 0u);
            continue;
        }
        const auto& a = assignments[k];
        const I slot0 = a.first / repeat_extent;
        const I slots = (a.first + a.count - 1) / repeat_extent - slot0 + 1;
        if (kind == StartKind::TILE_KIND) {
            const auto s = walk_start_state(slot0, reader_walk, src_base_tile);
            for (I v : {slots, s.src_tile, s.idx[0], s.idx[1], slot0}) {
                table.push_back(u32(v));
            }
        } else {
            const auto s = element_start_state(slot0, reader_walk, W, H, offset);
            table.push_back(u32(slots));
            if (kind == StartKind::SEGMENT_KIND) {
                table.push_back(u32(a.first));
            }
            for (I v : {s.idx[0], s.idx[1], s.levels[0], s.levels[1], s.levels[2], slot0}) {
                table.push_back(u32(v));
            }
        }
    }
    return table;
}

std::vector<uint32_t> segment_step_table(I step) {
    std::vector<uint32_t> words;
    for (I k = 0; k < FACE; k += 4) {
        I w = 0;
        for (I i = 0; i < 4; ++i) {
            const I x = k + i;
            const I v = step == 0 ? FACE : (FACE - 1 - x) / step + 1;
            w |= v << (8 * i);
        }
        words.push_back(u32(w));
    }
    return words;
}

struct Staging {
    I general_half_per_tile;
    I bytes_per_tile;
    I uniform_per_piece;
};

Staging row_gather_staging(I face_row_bytes) {
    const I face_bytes = FACE * face_row_bytes;
    const I align = MAX_DRAM_READ_ALIGNMENT;
    const I general_half_per_tile = TILE * std::max(align, face_row_bytes);
    const I general_per_tile = 2 * general_half_per_tile + TILE * 4;
    const I piece =
        std::max(2 * (face_row_bytes + align), face_row_bytes + tt::div_up(face_bytes + align, GATHER_MERGE_ROWS));
    const I uniform_per_tile = TILE * (piece + align);
    return {general_half_per_tile, std::max(general_per_tile, uniform_per_tile), piece + align};
}

std::vector<CtArg> ct_args(uint32_t count) { return std::vector<CtArg>(count, 0u); }

// The common-arg vectors are filled section by section in the layout aten_strided_copy_args.hpp names; each section
// must start where the header (and so the kernel reading it) puts it.
void at_section(const std::vector<uint32_t>& args, uint32_t offset, const char* section) {
    TT_FATAL(
        args.size() == offset,
        "aten_strided_copy: common-arg section {} starts at {}, aten_strided_copy_args.hpp puts it at {}",
        section,
        args.size(),
        offset);
}

CbPlan cb_plan(uint32_t index, I total, I page, CbFormat format, bool face_tile = false) {
    return CbPlan{
        .index = index, .total_size = u32(total), .page_size = u32(page), .format = format, .face_tile = face_tile};
}

CoreRangeSet rect_cores(I rect_w, I rect_h) {
    return CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(rect_w - 1, rect_h - 1)));
}

// ---------------- create_program_descriptor ----------------

Plan tile_family_plan(
    const PlanInputs& in,
    const std::vector<I>& src,
    const std::vector<I>& size,
    const std::vector<I>& stride,
    I offset,
    Regime regime,
    bool transpose) {
    const bool element = regime == Regime::ELEMENT_GATHER_TILE || regime == Regime::ELEMENT_GATHER_GENERAL;
    const bool tile_regime = regime == Regime::TILE_COPY || regime == Regime::TILE_COPY_REPEAT;
    const bool rg_regime = regime == Regime::ROW_GATHER;
    TT_FATAL(tile_regime || element || rg_regime, "aten_strided_copy: regime is not a data-movement regime");
    I repeat_extent = 1;
    I num_repeat_dims = 0;
    bool face_mode = false;
    Walk reader_walk;
    Walk writer_walk;
    I src_base_tile = 0;
    I valid_rows = 0;
    I valid_cols = 0;
    I tensor_out_tiles = 0;
    RgWalk eg;
    RgWalk rg;
    if (tile_regime) {
        const TileWalk tw = derive_tile_walk(src, size, stride, offset);
        const Walk walk = transpose ? transpose_dst_strides(tw.walk, 0, 1) : tw.walk;
        reader_walk = writer_walk = walk;
        if (regime == Regime::TILE_COPY_REPEAT) {
            const RepeatWalk r = derive_repeat_walk(walk);
            reader_walk = r.reader;
            writer_walk = r.writer;
            num_repeat_dims = r.num_repeat_dims;
            repeat_extent = r.repeat_extent;
            TT_FATAL(repeat_extent > 1, "tile_copy_repeat needs a repeat dim");
        }
        src_base_tile = tw.src_base_tile;
        valid_rows = tw.valid_rows;
        valid_cols = tw.valid_cols;
        tensor_out_tiles = tw.tensor_out_tiles;
    } else if (element) {
        eg = derive_row_gather_walk(src, size, stride, 1);
        const Walk walk = transpose ? transpose_dst_strides(eg.walk, 0, 1) : eg.walk;
        reader_walk = writer_walk = walk;
        bool any_repeat = false;
        for (size_t d = 2; d < walk.size(); ++d) {
            any_repeat = any_repeat || (walk[d].extent > 1 && walk[d].step == 0);
        }
        if (any_repeat) {
            const RepeatWalk r = derive_repeat_walk(walk);
            reader_walk = r.reader;
            writer_walk = r.writer;
            num_repeat_dims = r.num_repeat_dims;
            repeat_extent = r.repeat_extent;
        }
        valid_rows = eg.valid_rows;
        valid_cols = eg.valid_cols;
        tensor_out_tiles = eg.tensor_out_tiles;
        face_mode = regime == Regime::ELEMENT_GATHER_TILE && runs_aligned_at(src, size, stride, offset, FACE);
    } else {
        rg = derive_row_gather_walk(src, size, stride, GATHER_GROUP_EXTENT);
        if (transpose) {
            rg.walk = transpose_dst_strides(rg.walk, rg.col_dim, rg.row_dim);
        }
        valid_rows = rg.valid_rows;
        valid_cols = rg.valid_cols;
        tensor_out_tiles = rg.tensor_out_tiles;
    }
    const I tile_bytes = in.tile_bytes;

    // ---- work distribution ----
    const I gx = in.grid_x;
    const I gy = in.grid_y;
    const I grid_cells = gx * gy;
    const size_t n = size.size();
    const bool light = (n >= 2 ? size[n - 2] : 1) <= LIGHT_VIEW_MAX_ROWS;
    const bool segment_mode = element && !face_mode;
    const bool repeat_view = regime == Regime::TILE_COPY_REPEAT && !transpose;
    I min_tiles_per_core = MIN_TILES_PER_CORE;
    if (light || element || transpose) {
        min_tiles_per_core = MIN_TILES_PER_CORE_SPREAD;
    } else if (repeat_view) {
        min_tiles_per_core = MIN_TILES_PER_CORE_REPEAT;
    } else if (regime == Regime::TILE_COPY) {
        min_tiles_per_core = MIN_TILES_PER_CORE_COPY;
    }
    const bool spread = light || element || repeat_view || transpose;
    const bool from_index = spread;  // CORE_START_FROM_INDEX = "light"
    const bool zero_fill_in_writer = (valid_rows < TILE || valid_cols < TILE) && !transpose;
    const bool dst_walk = num_repeat_dims > 0 || transpose;
    const uint32_t cb_reader_out = transpose ? asc::cb::SRC_TILES : asc::cb::TILE_BLOCK;
    I num_cores_target = std::min(grid_cells, std::max<I>(1, tt::div_up(tensor_out_tiles, min_tiles_per_core)));
    std::optional<std::pair<I, I>> share;
    if (rg_regime && !transpose && !light) {
        share = share_group_shape(rg, tensor_out_tiles, grid_cells);
        if (share.has_value() && tensor_out_tiles / share->second < num_cores_target) {
            share.reset();
        }
    }
    if (share.has_value()) {
        num_cores_target = tensor_out_tiles / share->second;
    }
    const CoreCoord grid(gx, gy);
    const CoreRangeSet core_set = num_cores_to_corerangeset(u32(num_cores_target), grid, true);
    const I rect_w = std::min(num_cores_target, gx);
    const I split_unit = tensor_out_tiles / repeat_extent >= num_cores_target ? repeat_extent : 1;
    const auto [num_cores, all_cores, group_1, group_2, units_1, units_2] =
        split_work_to_cores(core_set, u32(tensor_out_tiles / split_unit), true);
    std::vector<Assignment> assignments;
    I start = 0;
    const std::pair<const CoreRangeSet*, uint32_t> groups[2] = {{&group_1, units_1}, {&group_2, units_2}};
    for (const auto& [group, units] : groups) {
        if (units == 0) {
            continue;
        }
        for (const CoreCoord& core : corerange_to_cores(*group, std::nullopt, true)) {
            assignments.push_back(Assignment{core, start, static_cast<I>(units) * split_unit});
            start += static_cast<I>(units) * split_unit;
        }
    }
    TT_FATAL(start == tensor_out_tiles, "aten_strided_copy: the split does not cover the output");
    const I u1 = units_1;
    const I u2 = units_2;
    const I n1 = u1 != 0 ? static_cast<I>(corerange_to_cores(group_1, std::nullopt, true).size()) : 0;
    const std::vector<I> split_args{rect_w, static_cast<I>(assignments.size()), n1, u1, u2, split_unit};
    const I table_cores = rect_w * tt::div_up(num_cores_target, rect_w);
    for (size_t k = 0; k < assignments.size(); ++k) {
        TT_FATAL(
            static_cast<I>(assignments[k].core.y) * rect_w + static_cast<I>(assignments[k].core.x) == static_cast<I>(k),
            "aten_strided_copy: core {} is not the {}th of the row-major core order",
            assignments[k].core,
            k);
    }
    CoreRangeSet kernel_cores;
    if (spread && from_index) {
        kernel_cores = rect_cores(rect_w, tt::div_up(num_cores_target, rect_w));
    } else {
        kernel_cores = all_cores;
        const I k = static_cast<I>(assignments.size()) - 1;
        const I units = k < n1 ? u1 : u2;
        const I first_unit = k < n1 ? k * u1 : n1 * u1 + (k - n1) * u2;
        TT_FATAL(
            assignments.back().first == first_unit * split_unit && assignments.back().count == units * split_unit,
            "aten_strided_copy: the split breaks the core-index contract");
    }
    auto core_slots = [&](I first, I count) { return (first + count - 1) / repeat_extent - first / repeat_extent + 1; };

    // ---- block knobs ----
    I core_slots_max = 0;
    for (const auto& a : assignments) {
        core_slots_max = std::max(core_slots_max, core_slots(a.first, a.count));
    }
    I block_tiles = std::min(core_slots_max, BLOCK_TILES_CAP);
    const I face_row_bytes = FACE * in.element_size;
    I plan_tiles = block_tiles;
    Staging stage{};
    if (rg_regime) {
        stage = row_gather_staging(face_row_bytes);
        block_tiles = std::max<I>(1, std::min(block_tiles, GATHER_STAGING_BUDGET / stage.bytes_per_tile));
        plan_tiles = block_tiles;
        if (share.has_value()) {
            bool all_c = true;
            for (const auto& a : assignments) {
                all_c = all_c && a.count == share->second;
            }
            TT_FATAL(
                all_c && block_tiles == share->second, "aten_strided_copy: shared staging needs one block per core");
            plan_tiles = share->first * share->second;
        }
    }
    const I num_blocks_max = tt::div_up(core_slots_max, block_tiles);
    const I cb_depth_blocks = std::min(TILE_CB_DEPTH, num_blocks_max);
    const bool reader_pads = (valid_rows < TILE || valid_cols < TILE) && !zero_fill_in_writer;
    const bool col_tails = valid_cols < TILE && valid_cols != FACE;
    I push_tiles = block_tiles;
    const I stream_knob = transpose ? STREAM_PUSH_TILES_TRANSPOSE : 0;
    if (stream_knob != 0 && tile_regime && !(reader_pads || col_tails)) {
        for (I d = std::min(stream_knob, block_tiles); d <= block_tiles; ++d) {
            if (block_tiles % d == 0 && block_tiles / d <= NOC_MAX_TRANSACTION_ID) {
                push_tiles = d;
                break;
            }
        }
    }

    Plan plan;
    plan.kind = ProgramKind::TILE_FAMILY;
    plan.tensor_out_tiles = u32(tensor_out_tiles);
    plan.kernel_cores = kernel_cores;

    // ---- circular buffers ----
    const CbFormat tile_format = transpose ? CbFormat::TRANSPOSE_FORMAT : CbFormat::SRC_DTYPE;
    const bool wide_dtype = in.dtype != DataType::BFLOAT16;
    plan.cbs.push_back(
        cb_plan(asc::cb::TILE_BLOCK, cb_depth_blocks * block_tiles * tile_bytes, tile_bytes, tile_format));
    if (transpose) {
        plan.cbs.push_back(cb_plan(
            asc::cb::SRC_TILES,
            std::min(SRC_TILES_CB_DEPTH, num_blocks_max) * block_tiles * tile_bytes,
            tile_bytes,
            tile_format));
    }
    const bool segment_split = segment_mode && !dst_walk && from_index && push_tiles == block_tiles;
    I stage_tiles = 0;
    if (segment_mode) {
        stage_tiles = ELEMENT_STAGE_BUDGET / tile_bytes;
        TT_FATAL(stage_tiles >= FACE, "an output face row can need one staged tile per element");
        plan.cbs.push_back(cb_plan(
            asc::cb::SRC_STAGING, (segment_split ? 2 : 1) * stage_tiles * tile_bytes, tile_bytes, CbFormat::SRC_DTYPE));
    }
    I stage_half_bytes = 0;
    I stage_bytes = 0;
    I plan_page_bytes = 0;
    if (rg_regime) {
        stage_half_bytes = block_tiles * stage.general_half_per_tile;
        stage_bytes = block_tiles * stage.bytes_per_tile;
        if (share.has_value()) {
            const I share_set_bytes = plan_tiles * stage.uniform_per_piece + MAX_DRAM_READ_ALIGNMENT;
            stage_bytes = std::max(stage_bytes, tt::div_up(TILE, share->first) * share_set_bytes);
        }
        plan_page_bytes = 4 * (asc::PLAN_HEADER_WORDS + asc::PLAN_BAND_WORDS * plan_tiles);
        plan.cbs.push_back(cb_plan(asc::cb::SRC_STAGING, stage_bytes, stage_bytes, CbFormat::SRC_DTYPE));
        plan.cbs.push_back(cb_plan(asc::cb::GATHER_PLAN, plan_page_bytes, plan_page_bytes, CbFormat::SRC_DTYPE));
    }

    // ---- runtime args ----
    const auto tables = class_tables(valid_rows, valid_cols, face_row_bytes);
    std::vector<uint32_t> reader_common;
    std::vector<uint32_t> writer_common;
    std::vector<std::pair<uint32_t, TensorRole>> reader_addr;
    std::vector<std::pair<uint32_t, TensorRole>> writer_addr;
    auto push_split = [&](std::vector<uint32_t>& v) {
        for (I x : split_args) {
            v.push_back(u32(x));
        }
    };
    if (element) {
        namespace ec = asc::element_reader_common;
        const I W = eg.W;
        const I H = eg.H;
        const I t_w = size[n - 1] > 1 ? stride[n - 1] : 0;
        const auto col_step = split_position(t_w, W, H);
        reader_common.assign(ec::STEPS, 0u);  // SRC_ADDR: an address slot
        reader_common[ec::VALID_ROWS] = u32(valid_rows);
        reader_common[ec::VALID_COLS] = u32(valid_cols);
        reader_common[ec::W] = u32(W);
        reader_common[ec::H] = u32(H);
        reader_common[ec::SRC_TILE_COLS] = u32(eg.src_tile_cols);
        reader_common[ec::SRC_TILES_PER_MATRIX] = u32(eg.src_tiles_per_matrix);
        reader_addr.emplace_back(ec::SRC_ADDR, TensorRole::SRC);
        append(reader_common, split_position(eg.row_delta, W, H));
        append(reader_common, col_step);
        append(reader_common, split_position(FACE * eg.row_delta, W, H));
        append(reader_common, split_position(FACE * t_w, W, H));
        at_section(reader_common, ec::SEGMENT_TABLES, "element SEGMENT_TABLES");
        for (uint32_t w : segment_step_table(col_step[2])) {
            reader_common.push_back(w);
        }
        for (uint32_t w : segment_step_table(col_step[1])) {
            reader_common.push_back(w);
        }
        at_section(reader_common, ec::WALK_EXTENT, "element WALK_EXTENT");
        for (const auto& d : reader_walk) {
            reader_common.push_back(u32(d.extent));
        }
        at_section(reader_common, ec::WALK_DELTA, "element WALK_DELTA");
        for (const auto& d : reader_walk) {
            append(reader_common, split_position(d.step, W, H));
        }
        at_section(reader_common, ec::CLASS_TABLES, "element CLASS_TABLES");
        reader_common.insert(reader_common.end(), tables.begin(), tables.end());
        at_section(reader_common, ec::START, "element START");
        if (from_index) {
            reader_common.push_back(u32(offset));
            reader_common.push_back(u32(repeat_extent));
            at_section(reader_common, ec::SPLIT, "element SPLIT");
            push_split(reader_common);
            reader_common.push_back(u32(live_rank(reader_walk)));
            at_section(reader_common, ec::START_TABLE, "element START_TABLE");
            const auto table = reader_start_table(
                face_mode ? StartKind::FACE_KIND : StartKind::SEGMENT_KIND,
                assignments,
                table_cores,
                rect_w,
                repeat_extent,
                reader_walk,
                0,
                W,
                H,
                offset);
            reader_common.insert(reader_common.end(), table.begin(), table.end());
        }
    } else if (!rg_regime) {
        namespace tc = asc::tile_reader_common;
        reader_common.assign(tc::WALK_EXTENT, 0u);  // SRC_ADDR: an address slot
        reader_common[tc::VALID_ROWS] = u32(valid_rows);
        reader_common[tc::VALID_COLS] = u32(valid_cols);
        reader_addr.emplace_back(tc::SRC_ADDR, TensorRole::SRC);
        for (const auto& d : reader_walk) {
            reader_common.push_back(u32(d.extent));
        }
        at_section(reader_common, tc::WALK_STRIDE, "tile WALK_STRIDE");
        for (const auto& d : reader_walk) {
            reader_common.push_back(u32(d.step));
        }
        at_section(reader_common, tc::CLASS_TABLES, "tile CLASS_TABLES");
        reader_common.insert(reader_common.end(), tables.begin(), tables.end());
        at_section(reader_common, tc::START, "tile START");
        if (from_index) {
            reader_common.push_back(u32(src_base_tile));
            reader_common.push_back(u32(repeat_extent));
            at_section(reader_common, tc::SPLIT, "tile SPLIT");
            push_split(reader_common);
            reader_common.push_back(u32(live_rank(reader_walk)));
            at_section(reader_common, tc::START_TABLE, "tile START_TABLE");
            const auto table = reader_start_table(
                StartKind::TILE_KIND,
                assignments,
                table_cores,
                rect_w,
                repeat_extent,
                reader_walk,
                src_base_tile,
                1,
                1,
                0);
            reader_common.insert(reader_common.end(), table.begin(), table.end());
        }
    }
    if (!rg_regime) {
        namespace wc = asc::tile_writer_common;
        writer_common.assign(wc::DST_ADDR + 1, 0u);  // DST_ADDR: an address slot
        writer_addr.emplace_back(wc::DST_ADDR, TensorRole::DST);
        if (dst_walk) {
            at_section(writer_common, wc::NUM_REPEAT_DIMS, "writer NUM_REPEAT_DIMS");
            writer_common.push_back(u32(num_repeat_dims));
            at_section(writer_common, wc::WALK_EXTENT, "writer WALK_EXTENT");
            for (const auto& d : writer_walk) {
                writer_common.push_back(u32(d.extent));
            }
            at_section(writer_common, wc::WALK_STRIDE, "writer WALK_STRIDE");
            for (const auto& d : writer_walk) {
                writer_common.push_back(u32(d.dst));
            }
        }
        at_section(writer_common, wc::fill_offset(dst_walk), "writer fill block");
        if (zero_fill_in_writer) {
            for (I v : {valid_rows, valid_cols, reader_walk[0].extent, reader_walk[1].extent}) {
                writer_common.push_back(u32(v));
            }
            at_section(writer_common, wc::fill_offset(dst_walk) + wc::FILL_CLASS_TABLES, "writer fill class tables");
            writer_common.insert(writer_common.end(), tables.begin(), tables.end());
        }
        at_section(writer_common, wc::start_offset(dst_walk, zero_fill_in_writer), "writer start args");
        if (from_index) {
            push_split(writer_common);
            writer_common.push_back(u32(dst_walk ? live_rank(writer_walk) : 1));
            writer_common.push_back(u32(repeat_extent));
        }
    } else {
        namespace rr = asc::row_gather_reader_common;
        namespace rw = asc::row_gather_writer_common;
        const I W = rg.W;
        const I H = rg.H;
        reader_common.assign(rr::ROW_DELTA, 0u);  // SRC_ADDR: an address slot
        reader_common[rr::VALID_ROWS] = u32(valid_rows);
        reader_common[rr::VALID_COLS] = u32(valid_cols);
        reader_common[rr::W] = u32(W);
        reader_common[rr::H] = u32(H);
        reader_common[rr::SRC_TILE_COLS] = u32(rg.src_tile_cols);
        reader_common[rr::SRC_TILES_PER_MATRIX] = u32(rg.src_tiles_per_matrix);
        reader_common[rr::COL_DIM] = u32(static_cast<I>(rg.col_dim));
        reader_common[rr::ROW_DIM] = u32(static_cast<I>(rg.row_dim));
        reader_addr.emplace_back(rr::SRC_ADDR, TensorRole::SRC);
        append(reader_common, split_position(rg.row_delta, W, H));
        at_section(reader_common, rr::UNIFORM_ROWS, "row_gather UNIFORM_ROWS");
        reader_common.push_back(rg.row_tile_step.has_value() ? 1u : 0u);
        reader_common.push_back(u32(rg.row_tile_step.value_or(0)));
        at_section(reader_common, rr::WALK_EXTENT, "row_gather WALK_EXTENT");
        for (const auto& d : rg.walk) {
            reader_common.push_back(u32(d.extent));
        }
        at_section(reader_common, rr::WALK_DELTA, "row_gather WALK_DELTA");
        for (const auto& d : rg.walk) {
            append(reader_common, split_position(d.step, W, H));
        }
        at_section(reader_common, rr::CLASS_TABLES, "row_gather CLASS_TABLES");
        reader_common.insert(reader_common.end(), tables.begin(), tables.end());
        at_section(reader_common, rr::START, "row_gather START");
        writer_common.assign(rw::WALK_EXTENT, 0u);  // DST_ADDR, SRC_ADDR: address slots
        writer_common[rw::VALID_COLS] = u32(valid_cols);
        writer_addr.emplace_back(rw::DST_ADDR, TensorRole::DST);
        writer_addr.emplace_back(rw::SRC_ADDR, TensorRole::SRC);
        for (const auto& d : rg.walk) {
            writer_common.push_back(u32(d.extent));
        }
        at_section(writer_common, rw::WALK_STRIDE, "row_gather writer WALK_STRIDE");
        for (const auto& d : rg.walk) {
            writer_common.push_back(u32(d.dst));
        }
        at_section(writer_common, rw::FILL, "row_gather writer fill block");
        if (zero_fill_in_writer) {
            writer_common.push_back(u32(valid_rows));
            writer_common.push_back(u32(static_cast<I>(rg.col_dim)));
            at_section(writer_common, rw::FILL + rw::FILL_CLASS_TABLES, "row_gather writer fill class tables");
            writer_common.insert(writer_common.end(), tables.begin(), tables.end());
        }
        at_section(writer_common, rw::split_offset(zero_fill_in_writer), "row_gather writer split args");
        if (from_index) {
            reader_common.push_back(u32(offset));
            at_section(reader_common, rr::SPLIT, "row_gather SPLIT");
            push_split(reader_common);
            reader_common.push_back(u32(live_rank(rg.walk)));
            push_split(writer_common);
            writer_common.push_back(u32(live_rank(rg.walk)));
        }
        if (share.has_value()) {
            at_section(reader_common, rr::share_offset(from_index), "row_gather share args");
            at_section(
                writer_common, rw::share_offset(zero_fill_in_writer, from_index), "row_gather writer share args");
            // [n, c, core-set row width]; the factory appends the busy cores' NoC xy (share_cores)
            for (auto* v : {&reader_common, &writer_common}) {
                v->push_back(u32(share->first));
                v->push_back(u32(share->second));
                v->push_back(u32(rect_w));
            }
        }
    }

    std::vector<std::pair<CoreCoord, std::vector<uint32_t>>> reader_rt;
    std::vector<std::pair<CoreCoord, std::vector<uint32_t>>> writer_rt;
    if (!from_index) {
        for (const auto& a : assignments) {
            std::vector<uint32_t> r;
            std::vector<uint32_t> w;
            if (rg_regime) {
                const auto s = element_start_state(a.first, rg.walk, rg.W, rg.H, offset);
                r.push_back(u32(a.count));
                w = {u32(a.count), u32(s.dst_page)};
                for (I v : s.idx) {
                    r.push_back(u32(v));
                    w.push_back(u32(v));
                }
                for (I v : s.levels) {
                    r.push_back(u32(v));
                }
                reader_rt.emplace_back(a.core, std::move(r));
                writer_rt.emplace_back(a.core, std::move(w));
                continue;
            }
            const I slots = core_slots(a.first, a.count);
            std::vector<I> idx;
            if (element) {
                const auto s = element_start_state(a.first / repeat_extent, reader_walk, eg.W, eg.H, offset);
                idx = s.idx;
                r.push_back(u32(slots));
                for (I v : s.idx) {
                    r.push_back(u32(v));
                }
                for (I v : s.levels) {
                    r.push_back(u32(v));
                }
            } else {
                const auto s = walk_start_state(a.first / repeat_extent, reader_walk, src_base_tile);
                idx = s.idx;
                r = {u32(slots), u32(s.src_tile)};
                for (I v : s.idx) {
                    r.push_back(u32(v));
                }
            }
            if (!dst_walk) {
                w = {u32(a.count), u32(a.first)};
            } else {
                const auto ws = walk_start_state(a.first, writer_walk, 0);
                w = {u32(slots), u32(a.count), u32(ws.dst_page)};
                for (I v : ws.idx) {
                    w.push_back(u32(v));
                }
            }
            if (zero_fill_in_writer) {
                w.push_back(u32(idx[0]));
                w.push_back(u32(idx[1]));
            }
            reader_rt.emplace_back(a.core, std::move(r));
            writer_rt.emplace_back(a.core, std::move(w));
        }
    }

    // ---- kernels ----
    const uint32_t zfw = zero_fill_in_writer ? 1u : 0u;
    const uint32_t start_ct = from_index ? 1u : 0u;
    KernelPlan reader;
    KernelPlan writer;
    reader.role = KernelRole::READER;
    writer.role = KernelRole::WRITER;
    if (!rg_regime) {
        if (element) {
            namespace e = asc::element_reader_ct;
            reader.source = face_mode ? "aten_strided_copy_element_gather_reader.cpp"
                                      : "aten_strided_copy_element_segment_reader.cpp";
            reader.compile_time_args = ct_args(e::COUNT);
            auto& c = reader.compile_time_args;
            c[e::CB_OUT] = cb_reader_out;
            c[e::BLOCK_TILES] = u32(block_tiles);
            c[e::TILE_BYTES] = u32(tile_bytes);
            c[e::FACE_MODE] = face_mode ? 1u : 0u;
            c[e::CB_STAGING] = asc::cb::SRC_STAGING;
            c[e::STAGE_TILES] = u32(segment_mode ? stage_tiles : 0);
            c[e::MAX_WALK_RANK] = asc::MAX_WALK_RANK;
            c[e::MAX_DATA_RUNS] = asc::MAX_DATA_RUNS;
            c[e::MAX_ZERO_RUNS] = asc::MAX_ZERO_RUNS;
            c[e::ROW_PARTIAL] = asc::ROW_PARTIAL;
            c[e::COL_PARTIAL] = asc::COL_PARTIAL;
            c[e::ZERO_FILL_IN_WRITER] = zfw;
            c[e::START_FROM_INDEX] = start_ct;
        } else {
            namespace t = asc::tile_reader_ct;
            reader.source = "aten_strided_copy_reader.cpp";
            reader.compile_time_args = ct_args(t::COUNT);
            auto& c = reader.compile_time_args;
            c[t::CB_OUT] = cb_reader_out;
            c[t::BLOCK_TILES] = u32(block_tiles);
            c[t::TILE_BYTES] = u32(tile_bytes);
            c[t::MAX_WALK_RANK] = asc::MAX_WALK_RANK;
            c[t::MAX_DATA_RUNS] = asc::MAX_DATA_RUNS;
            c[t::MAX_ZERO_RUNS] = asc::MAX_ZERO_RUNS;
            c[t::ROW_PARTIAL] = asc::ROW_PARTIAL;
            c[t::COL_PARTIAL] = asc::COL_PARTIAL;
            c[t::ZERO_FILL_IN_WRITER] = zfw;
            c[t::START_FROM_INDEX] = start_ct;
            c[t::STAGGER_WIDTH] = 0u;  // BANK_STAGGER off
            c[t::PUSH_TILES] = u32(push_tiles);
        }
        namespace w = asc::tile_writer_ct;
        writer.source = "aten_strided_copy_writer.cpp";
        writer.compile_time_args = ct_args(w::COUNT);
        auto& c = writer.compile_time_args;
        c[w::CB_IN] = asc::cb::TILE_BLOCK;
        c[w::BLOCK_TILES] = u32(block_tiles);
        c[w::TILE_BYTES] = u32(tile_bytes);
        c[w::REPEAT_WALK] = dst_walk ? 1u : 0u;
        c[w::MAX_WALK_RANK] = asc::MAX_WALK_RANK;
        c[w::ZERO_FILL_IN_WRITER] = zfw;
        c[w::MAX_DATA_RUNS] = asc::MAX_DATA_RUNS;
        c[w::MAX_ZERO_RUNS] = asc::MAX_ZERO_RUNS;
        c[w::ROW_PARTIAL] = asc::ROW_PARTIAL;
        c[w::COL_PARTIAL] = asc::COL_PARTIAL;
        c[w::START_FROM_INDEX] = start_ct;
        c[w::STAGGER_WIDTH] = 0u;
        c[w::PUSH_TILES] = u32(push_tiles);
        c.emplace_back(TensorRole::DST);
    } else {
        namespace r = asc::row_gather_reader_ct;
        reader.source = "aten_strided_copy_row_gather_reader.cpp";
        reader.compile_time_args = ct_args(r::COUNT);
        auto& c = reader.compile_time_args;
        c[r::CB_OUT] = cb_reader_out;
        c[r::BLOCK_TILES] = u32(block_tiles);
        c[r::TILE_BYTES] = u32(tile_bytes);
        c[r::CB_STAGING] = asc::cb::SRC_STAGING;
        c[r::STAGE_HALF_BYTES] = u32(stage_half_bytes);
        c[r::STAGE_BYTES] = u32(stage_bytes);
        c[r::GATHER_CHUNK_ROWS] = u32(GATHER_CHUNK_ROWS);
        c[r::CB_PLAN] = asc::cb::GATHER_PLAN;
        c[r::PLAN_PAGE_BYTES] = u32(plan_page_bytes);
        c[r::GATHER_MERGE_ROWS] = u32(GATHER_MERGE_ROWS);
        c[r::SPLIT_ROWS] = transpose ? 0u : u32(GATHER_SPLIT_ROWS);
        c[r::MAX_WALK_RANK] = asc::MAX_WALK_RANK;
        c[r::MAX_DATA_RUNS] = asc::MAX_DATA_RUNS;
        c[r::MAX_ZERO_RUNS] = asc::MAX_ZERO_RUNS;
        c[r::ROW_PARTIAL] = asc::ROW_PARTIAL;
        c[r::COL_PARTIAL] = asc::COL_PARTIAL;
        c[r::ZERO_FILL_IN_WRITER] = zfw;
        c[r::START_FROM_INDEX] = start_ct;
        c[r::SHARE_STAGING] = share.has_value() ? 1u : 0u;
        c[r::PLAN_TILES] = u32(plan_tiles);
        c[r::SHARE_STAGERS] = u32(GATHER_SHARE_STAGERS);
        namespace w = asc::row_gather_writer_ct;
        writer.source = "aten_strided_copy_row_gather_writer.cpp";
        writer.compile_time_args = ct_args(w::COUNT);
        auto& d = writer.compile_time_args;
        d[w::CB_IN] = asc::cb::TILE_BLOCK;
        d[w::BLOCK_TILES] = u32(block_tiles);
        d[w::TILE_BYTES] = u32(tile_bytes);
        d[w::CB_STAGING] = asc::cb::SRC_STAGING;
        d[w::CB_PLAN] = asc::cb::GATHER_PLAN;
        d[w::GATHER_CHUNK_ROWS] = u32(GATHER_CHUNK_ROWS);
        d[w::MAX_WALK_RANK] = asc::MAX_WALK_RANK;
        d[w::ZERO_FILL_IN_WRITER] = zfw;
        d[w::MAX_DATA_RUNS] = asc::MAX_DATA_RUNS;
        d[w::MAX_ZERO_RUNS] = asc::MAX_ZERO_RUNS;
        d[w::ROW_PARTIAL] = asc::ROW_PARTIAL;
        d[w::COL_PARTIAL] = asc::COL_PARTIAL;
        d[w::START_FROM_INDEX] = start_ct;
        d[w::SHARE_STAGING] = share.has_value() ? 1u : 0u;
        d[w::PLAN_TILES] = u32(plan_tiles);
        d[w::SHARE_STAGERS] = u32(GATHER_SHARE_STAGERS);
        d.emplace_back(TensorRole::DST);
        d.emplace_back(TensorRole::SRC);
        if (share.has_value()) {
            reader.share_sem_ct_slot = r::SHARE_SEM_ID;
            writer.share_sem_ct_slot = w::SHARE_SEM_ID;
            reader.append_share_coords = true;
            writer.append_share_coords = true;
        }
    }
    reader.compile_time_args.emplace_back(TensorRole::SRC);
    if (rg_regime) {
        reader.compile_time_args.emplace_back(consecutive_rows(rg) ? 1u : 0u);  // general_runs
    }
    if (segment_mode) {
        reader.compile_time_args.emplace_back(segment_split ? 2u : 1u);  // halves
    }
    if (segment_split) {
        namespace s = asc::segment_writer_tail_ct;
        writer.source = "aten_strided_copy_element_segment_writer.cpp";
        const auto reader_arg0 = static_cast<uint32_t>(writer_common.size());
        std::vector<CtArg> tail(s::COUNT, 0u);
        tail[s::READER_ARG0] = reader_arg0;
        tail[s::CB_STAGING] = asc::cb::SRC_STAGING;
        tail[s::STAGE_TILES] = u32(stage_tiles);
        writer.compile_time_args.insert(writer.compile_time_args.end(), tail.begin(), tail.end());
        writer.compile_time_args.emplace_back(TensorRole::SRC);
        writer_common.insert(writer_common.end(), reader_common.begin(), reader_common.end());
        writer_addr.emplace_back(reader_arg0 + asc::element_reader_common::SRC_ADDR, TensorRole::SRC);
    }
    reader.common_args = std::move(reader_common);
    reader.address_slots = std::move(reader_addr);
    reader.core_args = std::move(reader_rt);
    writer.common_args = std::move(writer_common);
    writer.address_slots = std::move(writer_addr);
    writer.core_args = std::move(writer_rt);
    plan.kernels.push_back(std::move(reader));
    plan.kernels.push_back(std::move(writer));
    if (transpose) {
        namespace t = asc::transpose_compute_ct;
        KernelPlan compute;
        compute.source = "aten_strided_copy_transpose_compute.cpp";
        compute.role = KernelRole::COMPUTE;
        compute.compile_time_args = ct_args(t::COUNT);
        auto& c = compute.compile_time_args;
        c[t::CB_IN] = asc::cb::SRC_TILES;
        c[t::CB_OUT] = asc::cb::TILE_BLOCK;
        c[t::BLOCK_TILES] = u32(block_tiles);
        c[t::PUSH_TILES] = u32(push_tiles);
        c[t::CB_SYNC] = asc::cb::NO_CB;
        for (I x : split_args) {
            compute.common_args.push_back(u32(x));
        }
        compute.common_args.push_back(1u);  // the live-rank slot, unused by the compute kernel
        at_section(compute.common_args, asc::transpose_compute_common::REPEAT_EXTENT, "transpose REPEAT_EXTENT");
        compute.common_args.push_back(u32(repeat_extent));
        at_section(compute.common_args, asc::transpose_compute_common::COUNT, "transpose compute args end");
        compute.fp32_dest_acc_en = wide_dtype;
        compute.unpack_to_dest_on_src_tiles = wide_dtype;
        plan.kernels.push_back(std::move(compute));
    }
    if (share.has_value()) {
        plan.share_semaphore = true;
        for (const auto& a : assignments) {
            plan.share_cores.push_back(a.core);
        }
    }
    return plan;
}

// ---------------- row_shuffle ----------------

struct Shuffle {
    I units, a16, b16, ct_n, src_mat_pages, dst_mat_pages, src_batch_pages, dst_batch_pages, zero_last, a_last, b_last;
};

std::optional<Shuffle> row_shuffle_plan(
    const std::vector<I>& src, const std::vector<I>& size, const std::vector<I>& stride, I offset) {
    if (offset != 0 || src.size() < 3 || size.size() != src.size()) {
        return std::nullopt;
    }
    const size_t r = src.size();
    const I a = src[r - 3];
    const I b = src[r - 2];
    const I d = src[r - 1];
    if (d % TILE != 0 || a == 0 || b == 0 || d == 0) {
        return std::nullopt;
    }
    std::vector<I> expected(src.begin(), src.end() - 3);
    expected.insert(expected.end(), {b, a, d});
    if (size != expected) {
        return std::nullopt;
    }
    std::vector<I> contiguous(r, 1);
    for (I k = static_cast<I>(r) - 2; k >= 0; --k) {
        contiguous[k] = contiguous[k + 1] * src[k + 1];
    }
    std::vector<I> want(contiguous.begin(), contiguous.end() - 3);
    want.insert(want.end(), {contiguous[r - 2], contiguous[r - 3], 1});
    for (size_t k = 0; k < r; ++k) {
        if (size[k] != 1 && stride[k] != want[k]) {
            return std::nullopt;
        }
    }
    I n_batch = 1;
    for (size_t k = 0; k + 3 < r; ++k) {
        n_batch *= src[k];
    }
    const I ct_n = d / TILE;
    const I br = tt::div_up(b, TILE);
    const I ar = tt::div_up(a, TILE);
    const I a16 = tt::div_up(a, FACE);
    const I b16 = tt::div_up(b, FACE);
    return Shuffle{
        .units = n_batch * b16 * a16 * ct_n,
        .a16 = a16,
        .b16 = b16,
        .ct_n = ct_n,
        .src_mat_pages = br * ct_n,
        .dst_mat_pages = ar * ct_n,
        .src_batch_pages = a * br * ct_n,
        .dst_batch_pages = b * ar * ct_n,
        .zero_last = (a % TILE >= 1 && a % TILE <= FACE) ? 1 : 0,
        .a_last = a - FACE * (a16 - 1),
        .b_last = b - FACE * (b16 - 1)};
}

Plan row_shuffle_descriptor_plan(const PlanInputs& in, const std::vector<I>& size, const Shuffle& sh) {
    const I gx = in.grid_x;
    const I gy = in.grid_y;
    const bool wide = in.dtype != DataType::BFLOAT16;
    const I tile_bytes = in.tile_bytes;
    const I face_bytes = tile_bytes / NUM_FACES;
    const I chunk_bytes = 2 * face_bytes;
    const bool four_byte = in.element_size == sizeof(uint32_t);  // 1-KiB faces: face reads / two-piece writes pay off
    const I nq = sh.units <= ROW_SHUFFLE_QSPLIT_MAX_UNITS ? 1 : 2;
    const I units = sh.units * (2 / nq);
    I n_cores = std::min(gx * gy, units);
    const I per_core = tt::div_up(units, n_cores);
    n_cores = tt::div_up(units, per_core);
    const I depth = per_core > 1 ? 2 : 1;
    const bool split_push = per_core == 1;
    const bool face_major = nq == 2 && per_core == 1 && four_byte;
    const I ws = (four_byte && (nq == 1 || face_major)) ? 2 : 1;
    const I halves = (split_push && nq == 2) ? 2 : 1;
    const I kf = four_byte ? ((face_major || nq == 1) ? ROW_SHUFFLE_KF_WIDE_FACE_COLUMN : ROW_SHUFFLE_KF_WIDE_CHUNK)
                           : ROW_SHUFFLE_KF_BF16;
    constexpr I PAGE_FACES = NUM_FACES;  // src pages are whole tiles
    const I push_pages = 2 * ROW_SHUFFLE_PUSH_CHUNKS;
    const I unit_bytes = FACE * nq * face_bytes;
    const bool has_zero = sh.zero_last != 0;

    Plan plan;
    plan.kind = ProgramKind::ROW_SHUFFLE;
    plan.tensor_out_tiles = u32(out_tiles(size));
    // the first n_cores of the grid, row by row (the kernels' row-major core index)
    plan.kernel_cores = num_cores_to_corerangeset(u32(n_cores), CoreCoord(gx, gy), true);
    plan.cbs.push_back(cb_plan(asc::cb::SRC_TILES, depth * unit_bytes, tile_bytes, CbFormat::TRANSPOSE_FORMAT));
    plan.cbs.push_back(cb_plan(asc::cb::TILE_BLOCK, depth * unit_bytes, face_bytes, CbFormat::TRANSPOSE_FORMAT, true));
    if (has_zero) {
        plan.cbs.push_back(cb_plan(asc::cb::ZERO_HALF, chunk_bytes, chunk_bytes, CbFormat::TRANSPOSE_FORMAT));
    }
    std::vector<uint32_t> geometry;
    for (I v :
         {units,
          n_cores,
          gx,
          sh.a16,
          sh.b16,
          sh.ct_n,
          sh.src_mat_pages,
          sh.dst_mat_pages,
          sh.src_batch_pages,
          sh.dst_batch_pages,
          sh.zero_last,
          sh.a_last,
          sh.b_last}) {
        geometry.push_back(u32(v));
    }
    TT_FATAL(geometry.size() == asc::ROW_SHUFFLE_GEOMETRY_ARGS, "aten_strided_copy: row_shuffle geometry size");
    const uint32_t order = face_major ? 1u : 0u;

    KernelPlan reader;
    reader.source = "aten_strided_copy_row_shuffle_reader.cpp";
    reader.role = KernelRole::READER;
    {
        namespace r = asc::shuffle_reader_ct;
        reader.compile_time_args = ct_args(r::COUNT);
        auto& c = reader.compile_time_args;
        c[r::CB_IN] = asc::cb::SRC_TILES;
        c[r::FACE_BYTES] = u32(face_bytes);
        c[r::PUSH_PAGES] = u32(push_pages);
        c[r::TILE_BYTES] = u32(tile_bytes);
        c[r::ORDER] = order;
        c[r::NQ] = u32(nq);
        c[r::PAGE_FACES] = u32(PAGE_FACES);
        c[r::PARTIAL_A] = sh.a_last < FACE ? 1u : 0u;
        c.emplace_back(TensorRole::SRC);
    }
    reader.common_args = {0u};
    at_section(reader.common_args, asc::shuffle_common::GEOMETRY, "shuffle reader GEOMETRY");
    reader.common_args.insert(reader.common_args.end(), geometry.begin(), geometry.end());
    reader.address_slots = {{asc::shuffle_common::ADDR, TensorRole::SRC}};

    KernelPlan writer;
    writer.source = "aten_strided_copy_row_shuffle_writer.cpp";
    writer.role = KernelRole::WRITER;
    {
        namespace w = asc::shuffle_writer_ct;
        writer.compile_time_args = ct_args(w::COUNT);
        auto& c = writer.compile_time_args;
        c[w::CB_OUT] = asc::cb::TILE_BLOCK;
        c[w::CB_ZERO] = asc::cb::ZERO_HALF;
        c[w::FACE_BYTES] = u32(face_bytes);
        c[w::HALVES] = u32(halves);
        c[w::TILE_BYTES] = u32(tile_bytes);
        c[w::HAS_ZERO] = has_zero ? 1u : 0u;
        c[w::NQ] = u32(nq);
        c[w::WS] = u32(ws);
        c.emplace_back(TensorRole::DST);
    }
    writer.common_args = {0u};
    at_section(writer.common_args, asc::shuffle_common::GEOMETRY, "shuffle writer GEOMETRY");
    writer.common_args.insert(writer.common_args.end(), geometry.begin(), geometry.end());
    writer.address_slots = {{asc::shuffle_common::ADDR, TensorRole::DST}};

    KernelPlan compute;
    compute.source = "aten_strided_copy_row_shuffle_compute.cpp";
    compute.role = KernelRole::COMPUTE;
    {
        namespace k = asc::shuffle_compute_ct;
        compute.compile_time_args = ct_args(k::COUNT);
        auto& c = compute.compile_time_args;
        c[k::CB_IN] = asc::cb::SRC_TILES;
        c[k::CB_OUT] = asc::cb::TILE_BLOCK;
        c[k::KF] = u32(kf);
        c[k::PUSH_PAGES] = u32(push_pages);
        c[k::SPLIT_PUSH] = split_push ? 1u : 0u;
        c[k::ORDER] = order;
        c[k::NQ] = u32(nq);
        c[k::WS] = u32(ws);
        c[k::WIDE] = four_byte ? 1u : 0u;
    }
    static_assert(asc::shuffle_common::COMPUTE_GEOMETRY == 0, "the compute's common args are the geometry alone");
    compute.common_args = geometry;
    compute.fp32_dest_acc_en = wide;
    compute.unpack_to_dest_on_src_tiles = wide;
    plan.kernels.push_back(std::move(reader));
    plan.kernels.push_back(std::move(writer));
    plan.kernels.push_back(std::move(compute));
    return plan;
}

// ---------------- the light row path ----------------

struct Spread {
    I rect_w, rect_h, busy, n1, u1, u2, live;
};

Spread spread_split(const PlanInputs& in, I tiles, const Walk& walk) {
    const CoreCoord grid(in.grid_x, in.grid_y);
    const I target = std::min<I>(in.grid_x * in.grid_y, std::max<I>(1, tt::div_up(tiles, MIN_TILES_PER_CORE_SPREAD)));
    const CoreRangeSet core_set = num_cores_to_corerangeset(u32(target), grid, true);
    Spread s{};
    s.rect_w = std::min<I>(target, in.grid_x);
    s.rect_h = tt::div_up(target, s.rect_w);
    const auto [num_cores, all_cores, g1, g2, units_1, units_2] = split_work_to_cores(core_set, u32(tiles), true);
    s.u1 = units_1;
    s.u2 = units_2;
    s.n1 = s.u1 != 0 ? static_cast<I>(corerange_to_cores(g1, std::nullopt, true).size()) : 0;
    s.busy = s.n1 + (s.u2 != 0 ? static_cast<I>(corerange_to_cores(g2, std::nullopt, true).size()) : 0);
    s.live = live_rank(walk);
    return s;
}

std::vector<I> carry_deltas(const Walk& walk) {
    std::vector<I> carry;
    for (size_t d = 0; d < asc::MAX_WALK_RANK; ++d) {
        I c = walk[d].step;
        for (size_t k = 0; k < d; ++k) {
            c -= (walk[k].extent - 1) * walk[k].step;
        }
        carry.push_back(c);
    }
    return carry;
}

Plan row_light_plan(
    const PlanInputs& in,
    const std::vector<I>& src,
    const std::vector<I>& size,
    const std::vector<I>& stride,
    I offset) {
    const RgWalk rg = derive_row_gather_walk(src, size, stride, 1);
    TT_FATAL(rg.valid_rows == 1, "aten_strided_copy: the light row path needs one valid row per tile");
    const Walk& walk = rg.walk;
    const I W = rg.W;
    const I H = rg.H;
    const I tiles = rg.tensor_out_tiles;
    I lin = 1;
    for (const auto& d : walk) {
        TT_FATAL(d.extent == 1 || d.dst == lin, "aten_strided_copy: the light walk is not in output order");
        lin *= d.extent;
    }
    const I tile_bytes = in.tile_bytes;
    const I face_row_bytes = FACE * in.element_size;
    const Spread sp = spread_split(in, tiles, walk);
    const I block_tiles = std::min(std::max(sp.u1, sp.u2), BLOCK_TILES_CAP);

    std::vector<uint32_t> common{
        0u,
        0u,
        u32(rg.valid_cols),
        u32(W),
        u32(H),
        u32(rg.src_tile_cols),
        u32(rg.src_tiles_per_matrix),
        u32(walk[0].extent)};
    for (const auto& d : walk) {
        common.push_back(u32(d.extent));
    }
    for (I c : carry_deltas(walk)) {
        common.push_back(u32(c));
    }
    append(common, split_position(walk[0].step, W, H));
    for (I v : {sp.rect_w, sp.busy, sp.n1, sp.u1, sp.u2, I{1}, sp.live}) {
        common.push_back(u32(v));
    }
    const auto tables = class_tables(rg.valid_rows, rg.valid_cols, face_row_bytes);
    common.insert(common.end(), tables.begin(), tables.end());
    I first = 0;
    for (I k = 0; k < sp.rect_w * sp.rect_h; ++k) {
        if (k >= sp.busy) {
            common.resize(common.size() + asc::LIGHT_START_ENTRY, 0u);
            continue;
        }
        const auto idx = digits(first, walk);
        I e = offset;
        for (size_t d = 0; d < walk.size(); ++d) {
            e += idx[d] * walk[d].step;
        }
        append(common, split_position(e, W, H));
        common.push_back(u32(idx[0]));
        first += k < sp.n1 ? sp.u1 : sp.u2;
    }
    TT_FATAL(first == tiles, "aten_strided_copy: the light split does not cover the output");

    const I pitch = tile_bytes + MAX_DRAM_READ_ALIGNMENT;
    Plan plan;
    plan.kind = ProgramKind::ROW_LIGHT;
    plan.tensor_out_tiles = u32(tiles);
    plan.kernel_cores = rect_cores(sp.rect_w, sp.rect_h);
    plan.cbs.push_back(cb_plan(asc::cb::TILE_BLOCK, block_tiles * pitch, pitch, CbFormat::SRC_DTYPE));
    KernelPlan kernel;
    kernel.source = "aten_strided_copy_row_light.cpp";
    kernel.role = KernelRole::WRITER;
    namespace l = asc::light_ct;
    kernel.compile_time_args = ct_args(l::COUNT);
    auto& c = kernel.compile_time_args;
    c[l::TILE_BYTES] = u32(tile_bytes);
    c[l::MAX_WALK_RANK] = asc::MAX_WALK_RANK;
    c[l::CB_SLOTS] = asc::cb::TILE_BLOCK;
    c[l::BLOCK_TILES] = u32(block_tiles);
    c[l::PITCH] = u32(pitch);
    c[l::ROW_PARTIAL] = asc::ROW_PARTIAL;
    c[l::COL_PARTIAL] = asc::COL_PARTIAL;
    c[l::MAX_DATA_RUNS] = asc::MAX_DATA_RUNS;
    c[l::MAX_ZERO_RUNS] = asc::MAX_ZERO_RUNS;
    c.emplace_back(TensorRole::SRC);
    c.emplace_back(TensorRole::DST);
    kernel.common_args = std::move(common);
    kernel.address_slots = {
        {asc::light_common::SRC_ADDR, TensorRole::SRC}, {asc::light_common::DST_ADDR, TensorRole::DST}};
    plan.kernels.push_back(std::move(kernel));
    return plan;
}

// ---------------- the transposed-window path ----------------

Plan transpose_window_plan(
    const PlanInputs& in,
    const std::vector<I>& src,
    const std::vector<I>& size,
    const std::vector<I>& stride,
    I offset) {
    const RgWalk rg = derive_row_gather_walk(src, size, stride, 1);
    TT_FATAL(consecutive_rows(rg), "aten_strided_copy: the transposed-window path needs consecutive source rows");
    TT_FATAL(rg.col_dim == 0 && rg.row_dim == 1, "aten_strided_copy: the transposed-window walk has a gather dim");
    const Walk walk = transpose_dst_strides(rg.walk, 0, 1);
    const I W = rg.W;
    const I H = rg.H;
    const I tiles = rg.tensor_out_tiles;
    const I tile_bytes = in.tile_bytes;
    const I face_row_bytes = FACE * in.element_size;
    const bool wide = in.dtype != DataType::BFLOAT16;

    const Spread sp = spread_split(in, tiles, walk);
    const I core_max = std::max(sp.u1, sp.u2);
    const bool split = core_max <= TRANSPOSE_WINDOW_SPLIT_CAP;
    const I split_row = split ? TRANSPOSE_WINDOW_SPLIT_ROW : 0;
    const I block_tiles = std::min(core_max, split ? TRANSPOSE_WINDOW_SPLIT_CAP : BLOCK_TILES_CAP);
    const I num_blocks_max = tt::div_up(core_max, block_tiles);
    TT_FATAL(!split || num_blocks_max == 1, "aten_strided_copy: the window writer half needs one-block cores");

    const I valid_rows = rg.valid_rows;
    const I valid_cols = rg.valid_cols;
    std::vector<uint32_t> split_args;
    for (I v : {sp.rect_w, sp.busy, sp.n1, sp.u1, sp.u2, I{1}, sp.live}) {
        split_args.push_back(u32(v));
    }
    std::vector<uint32_t> common{
        0u, 0u, u32(W), u32(H), u32(rg.src_tile_cols), u32(rg.src_tiles_per_matrix), u32(valid_rows), u32(valid_cols)};
    for (const auto& d : walk) {
        common.push_back(u32(d.extent));
    }
    for (I c : carry_deltas(walk)) {
        common.push_back(u32(c));
    }
    append(common, split_position(walk[0].step, W, H));
    for (const auto& d : walk) {
        common.push_back(u32(d.dst));
    }
    common.insert(common.end(), split_args.begin(), split_args.end());
    const auto tables = class_tables(valid_rows, valid_cols, face_row_bytes);
    common.insert(common.end(), tables.begin(), tables.end());
    I first = 0;
    for (I k = 0; k < sp.rect_w * sp.rect_h; ++k) {
        if (k >= sp.busy) {
            common.resize(common.size() + asc::WINDOW_START_ENTRY, 0u);
            continue;
        }
        const I count = k < sp.n1 ? sp.u1 : sp.u2;
        const auto idx = digits(first, walk);
        I e = offset;
        I dst_page = 0;
        for (size_t d = 0; d < walk.size(); ++d) {
            e += idx[d] * walk[d].step;
            dst_page += idx[d] * walk[d].dst;
        }
        const I cls = ((idx[0] == walk[0].extent - 1 && valid_cols < TILE) ? asc::COL_PARTIAL : 0) |
                      ((idx[1] == walk[1].extent - 1 && valid_rows < TILE) ? asc::ROW_PARTIAL : 0);
        common.push_back(u32(count));
        append(common, split_position(e, W, H));
        for (I v : {cls, dst_page, first}) {
            common.push_back(u32(v));
        }
        first += count;
    }
    TT_FATAL(first == tiles, "aten_strided_copy: the window split does not cover the output");

    const I depth = std::min<I>(2, num_blocks_max);
    const I stage_half = block_tiles * (TILE * face_row_bytes + 6 * MAX_DRAM_READ_ALIGNMENT);
    const I stage_bytes = (split ? 2 : 1) * 2 * stage_half;

    Plan plan;
    plan.kind = ProgramKind::TRANSPOSE_WINDOW;
    plan.tensor_out_tiles = u32(tiles);
    plan.kernel_cores = rect_cores(sp.rect_w, sp.rect_h);
    plan.cbs.push_back(
        cb_plan(asc::cb::SRC_TILES, depth * block_tiles * tile_bytes, tile_bytes, CbFormat::TRANSPOSE_FORMAT));
    plan.cbs.push_back(
        cb_plan(asc::cb::TILE_BLOCK, depth * block_tiles * tile_bytes, tile_bytes, CbFormat::TRANSPOSE_FORMAT));
    plan.cbs.push_back(cb_plan(asc::cb::SRC_STAGING, stage_bytes, stage_bytes, CbFormat::SRC_DTYPE));
    if (split) {
        // a data-less signal page of the smallest CB page (the L1 alignment), two deep: the Python's (32, 16)
        const I sync_page = hal::get_l1_alignment();
        plan.cbs.push_back(cb_plan(asc::cb::WINDOW_SYNC, 2 * sync_page, sync_page, CbFormat::TRANSPOSE_FORMAT));
    }

    KernelPlan reader;
    reader.source = "aten_strided_copy_transpose_window_reader.cpp";
    reader.role = KernelRole::READER;
    {
        namespace r = asc::window_reader_ct;
        reader.compile_time_args = ct_args(r::COUNT);
        auto& c = reader.compile_time_args;
        c[r::CB_SRC] = asc::cb::SRC_TILES;
        c[r::BLOCK_TILES] = u32(block_tiles);
        c[r::TILE_BYTES] = u32(tile_bytes);
        c[r::CB_STAGE] = asc::cb::SRC_STAGING;
        c[r::STAGE_HALF] = u32(stage_half);
        c[r::MAX_WALK_RANK] = asc::MAX_WALK_RANK;
        c[r::ROW_PARTIAL] = asc::ROW_PARTIAL;
        c[r::COL_PARTIAL] = asc::COL_PARTIAL;
        c[r::MAX_DATA_RUNS] = asc::MAX_DATA_RUNS;
        c[r::MAX_ZERO_RUNS] = asc::MAX_ZERO_RUNS;
        c[r::SPLIT_ROW] = u32(split_row);
        c.emplace_back(TensorRole::SRC);
    }
    reader.common_args = common;
    reader.address_slots = {
        {asc::window_common::SRC_ADDR, TensorRole::SRC}, {asc::window_common::DST_ADDR, TensorRole::DST}};

    KernelPlan writer;
    writer.source = "aten_strided_copy_transpose_window_writer.cpp";
    writer.role = KernelRole::WRITER;
    {
        namespace w = asc::window_writer_ct;
        writer.compile_time_args = ct_args(w::COUNT);
        auto& c = writer.compile_time_args;
        c[w::CB_OUT] = asc::cb::TILE_BLOCK;
        c[w::BLOCK_TILES] = u32(block_tiles);
        c[w::TILE_BYTES] = u32(tile_bytes);
        c[w::MAX_WALK_RANK] = asc::MAX_WALK_RANK;
        c[w::ROW_PARTIAL] = asc::ROW_PARTIAL;
        c[w::COL_PARTIAL] = asc::COL_PARTIAL;
        c[w::MAX_DATA_RUNS] = asc::MAX_DATA_RUNS;
        c[w::MAX_ZERO_RUNS] = asc::MAX_ZERO_RUNS;
        c[w::CB_SRC] = asc::cb::SRC_TILES;
        c[w::SPLIT_ROW] = u32(split_row);
        c[w::CB_STAGE] = asc::cb::SRC_STAGING;
        c[w::STAGE_HALF] = u32(stage_half);
        c[w::CB_SYNC] = asc::cb::WINDOW_SYNC;
        c.emplace_back(TensorRole::DST);
        c.emplace_back(TensorRole::SRC);
    }
    writer.common_args = std::move(common);
    writer.address_slots = reader.address_slots;

    KernelPlan compute;
    compute.source = "aten_strided_copy_transpose_compute.cpp";
    compute.role = KernelRole::COMPUTE;
    {
        namespace t = asc::transpose_compute_ct;
        compute.compile_time_args = ct_args(t::COUNT);
        auto& c = compute.compile_time_args;
        c[t::CB_IN] = asc::cb::SRC_TILES;
        c[t::CB_OUT] = asc::cb::TILE_BLOCK;
        c[t::BLOCK_TILES] = u32(block_tiles);
        c[t::PUSH_TILES] = u32(block_tiles);
        c[t::CB_SYNC] = split ? asc::cb::WINDOW_SYNC : asc::cb::NO_CB;
    }
    compute.common_args = split_args;
    at_section(compute.common_args, asc::transpose_compute_common::REPEAT_EXTENT, "transpose REPEAT_EXTENT");
    compute.common_args.push_back(1u);  // repeat extent
    at_section(compute.common_args, asc::transpose_compute_common::COUNT, "transpose compute args end");
    compute.fp32_dest_acc_en = wide;
    compute.unpack_to_dest_on_src_tiles = wide;
    plan.kernels.push_back(std::move(reader));
    plan.kernels.push_back(std::move(writer));
    plan.kernels.push_back(std::move(compute));
    return plan;
}

// ---------------- dispatch (the Python aten_strided_copy() after validate) ----------------

Plan build_plan(const PlanInputs& in) {
    const std::vector<I> src(in.src_shape.begin(), in.src_shape.end());
    const std::vector<I> size(in.size.begin(), in.size.end());
    const std::vector<I> stride(in.stride.begin(), in.stride.end());
    const I offset = in.storage_offset;
    const ViewAxes axes = tag(src, size, stride, offset);
    const Regime regime = regime_of(axes, size, stride);
    if (axes.view_kind == ViewKind::TRANSPOSE) {
        const size_t n = size.size();
        std::vector<I> pre_size(size.begin(), size.end() - 2);
        pre_size.insert(pre_size.end(), {size[n - 1], size[n - 2]});
        std::vector<I> pre_stride(stride.begin(), stride.end() - 2);
        pre_stride.insert(pre_stride.end(), {stride[n - 1], stride[n - 2]});
        const ViewAxes pre_axes = tag(src, pre_size, pre_stride, offset);
        TT_FATAL(
            pre_axes.view_kind != ViewKind::TRANSPOSE && pre_axes.view_kind != ViewKind::GENERAL,
            "aten_strided_copy: the pre-transpose view is itself transposed or general");
        TT_FATAL(pre_axes.alignment == axes.alignment, "aten_strided_copy: the pre-transpose view changes alignment");
        const Regime inner = regime_of(pre_axes, pre_size, pre_stride);
        if (inner == Regime::ROW_GATHER && consecutive_rows(derive_row_gather_walk(src, pre_size, pre_stride, 1))) {
            return transpose_window_plan(in, src, pre_size, pre_stride, offset);
        }
        return tile_family_plan(in, src, pre_size, pre_stride, offset, inner, true);
    }
    const size_t n = size.size();
    const bool light = (n >= 2 ? size[n - 2] : 1) <= 1;  // row_light_applies
    if (regime == Regime::ROW_GATHER && !light) {
        if (const auto shuffle = row_shuffle_plan(src, size, stride, offset); shuffle.has_value()) {
            return row_shuffle_descriptor_plan(in, size, *shuffle);
        }
    }
    if ((regime == Regime::ROW_GATHER || regime == Regime::TILE_COPY || regime == Regime::TILE_COPY_REPEAT) && light) {
        return row_light_plan(in, src, size, stride, offset);
    }
    return tile_family_plan(in, src, size, stride, offset, regime, false);
}

// Plan::structure_hash: what generic_op's descriptor hash covered (kernel sources, core sets, compile-time args,
// configs, CBs, the semaphore) plus every common-arg count, address slot and per-core arg list's core and length.
// The runtime-arg values are left out: override_runtime_arguments writes them on every hit.
uint64_t structure_hash(const Plan& plan) {
    uint64_t hash = ttsl::hash::hash_objects_with_default_seed(
        plan.kind,
        plan.tensor_out_tiles,
        plan.kernel_cores,
        plan.cbs.size(),
        plan.kernels.size(),
        plan.share_semaphore,
        plan.share_cores.size());
    for (const CbPlan& cb : plan.cbs) {
        hash = ttsl::hash::hash_objects(hash, cb.index, cb.total_size, cb.page_size, cb.format, cb.face_tile);
    }
    for (const KernelPlan& kp : plan.kernels) {
        hash = ttsl::hash::hash_objects(
            hash,
            kp.source,
            kp.role,
            kp.compile_time_args,
            kp.common_args.size(),
            kp.address_slots,
            kp.append_share_coords,
            kp.share_sem_ct_slot,
            kp.fp32_dest_acc_en,
            kp.unpack_to_dest_on_src_tiles,
            kp.core_args.size());
        for (const auto& [core, args] : kp.core_args) {
            hash = ttsl::hash::hash_objects(hash, core.x, core.y, args.size());
        }
    }
    // the share group's NoC coordinates are common-arg values create_descriptor appends: kept by the key, not rewritten
    for (const CoreCoord& core : plan.share_cores) {
        hash = ttsl::hash::hash_objects(hash, core.x, core.y);
    }
    return hash;
}

std::vector<int64_t> memo_key(const PlanInputs& in) {
    std::vector<int64_t> key{static_cast<int64_t>(in.src_shape.size())};
    key.insert(key.end(), in.src_shape.begin(), in.src_shape.end());
    key.push_back(in.tile_bytes);
    key.push_back(in.element_size);
    key.push_back(static_cast<int64_t>(in.dtype));
    key.push_back(static_cast<int64_t>(in.size.size()));
    key.insert(key.end(), in.size.begin(), in.size.end());
    key.insert(key.end(), in.stride.begin(), in.stride.end());
    key.push_back(in.storage_offset);
    key.push_back(in.grid_x);
    key.push_back(in.grid_y);
    return key;
}

}  // namespace
}  // namespace planner_impl

PlanInputs plan_inputs(const AtenStridedCopyParams& params, const Tensor& src) {
    PlanInputs in;
    const auto& shape = src.logical_shape();
    for (size_t i = 0; i < shape.rank(); ++i) {
        in.src_shape.push_back(shape[static_cast<int32_t>(i)]);
    }
    in.tile_bytes = src.tensor_spec().tile().get_tile_size(datatype_to_dataformat_converter(src.dtype()));
    in.element_size = in.tile_bytes / tt::constants::TILE_HW;
    in.dtype = src.dtype();
    in.size = params.size;
    in.stride = params.stride;
    in.storage_offset = params.storage_offset;
    const CoreCoord grid = src.device()->compute_with_storage_grid_size();
    in.grid_x = static_cast<uint32_t>(grid.x);
    in.grid_y = static_cast<uint32_t>(grid.y);
    return in;
}

std::shared_ptr<const Plan> solve_plan(const PlanInputs& inputs) {
    // Bounded, the least recently used plan out: a loop whose view moves its storage_offset on every call adds one
    // plan per offset, and only the views in use stay. The memo shares ownership, so a plan a caller holds outlives
    // its eviction.
    constexpr size_t kMemoEntries = 64;
    struct Entry {
        std::shared_ptr<const Plan> plan;
        uint64_t last_use = 0;
    };
    static std::mutex mutex;
    static std::map<std::vector<int64_t>, Entry> memo;
    static uint64_t use_counter = 0;
    auto key = planner_impl::memo_key(inputs);
    {
        const std::lock_guard<std::mutex> lock(mutex);
        const auto it = memo.find(key);
        if (it != memo.end()) {
            it->second.last_use = ++use_counter;
            return it->second.plan;
        }
    }
    auto plan = std::make_shared<Plan>(planner_impl::build_plan(inputs));
    plan->structure_hash = planner_impl::structure_hash(*plan);
    const std::lock_guard<std::mutex> lock(mutex);
    if (memo.size() >= kMemoEntries && !memo.contains(key)) {
        const auto by_use = [](const auto& a, const auto& b) { return a.second.last_use < b.second.last_use; };
        memo.erase(std::min_element(memo.begin(), memo.end(), by_use));
    }
    // another thread may have solved the same inputs meanwhile: keep the plan already handed out
    auto& entry = memo[std::move(key)];
    if (entry.plan == nullptr) {
        entry.plan = std::move(plan);
    }
    entry.last_use = ++use_counter;
    return entry.plan;
}

}  // namespace ttnn::operations::aten_strided_copy
