// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The host planner of aten_conv2d (aten_conv2d_planner.hpp): the C++ translation of the Python planner
// (conv2d_nhwc.conv_geometry, aten_conv2d_device.weight_geometry / _prepare_plan and the solve of
// conv2d_nhwc_program_descriptor) for the two forms the native ops build, both TILE in and out, interleaved (never
// sharded), zeros padding:
//   - the NCHW entry (aten_conv2d, ConvGeometry.nchw): the core on the NHWC TILE scratch, always the window regime;
//   - the NHWC entry (aten_conv2d_nhwc): the core on the caller's NHWC TILE tensors, the window regime or, for a
//     pointwise conv on whole input tiles, the tile-direct regime ("tiles").
// Every branch reachable there is kept, with the Python's arithmetic and its tie-breaks; the knobs the Python only
// ever ran at one value are those values. The Python's RM / sharded / block-float paths (the "direct" regime, the
// window staging, the bank-run gather, the block2d program) are not reachable from either entry.

#include "aten_conv2d_planner.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>

#include <fmt/format.h>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt_stl/indestructible.hpp>

#include "kernels/aten_conv2d_args.hpp"

namespace ttnn::operations::aten_conv2d::planner {

namespace impl {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::DataType;

constexpr uint32_t TILE = tt::constants::TILE_WIDTH;
namespace cbid = ::aten_conv2d::cb;

// ---- knobs of the Python descriptor builder (their values; see conv2d_nhwc_program_descriptor.py) ----------------
constexpr uint32_t IM2COL_ROWS_DEPTH = 2;
constexpr uint32_t WEIGHT_DEPTH = 2;
constexpr std::array<uint32_t, 2> WEIGHT_MCAST_DEPTHS{2, 3};
constexpr uint32_t OUTPUT_ROWS_DEPTH = 2;
constexpr uint32_t WINDOW_CACHE_DEPTH = 1;
constexpr uint32_t FILL_BATCH_TILES = 16;
constexpr uint32_t FILL_RING_BATCHES = 2;
constexpr uint32_t FILL_TILES_RING_MAX_BYTES = 256 * 1024;
constexpr uint32_t NGROUP_FILL_RING_MAX_BYTES = 0;
constexpr uint32_t SFPU_FILL_RING_MAX_BYTES = 0;
constexpr uint64_t MCAST_PARTIAL_MAX_STREAM_BYTES = 8ull * 1024 * 1024;
constexpr uint64_t MCAST_MIN_RESIDENT_WEIGHT_BYTES = 64 * 1024;
constexpr uint32_t WEIGHT_MCAST_N_GROUP_STAGGER = 2;
constexpr uint32_t NGROUP_MAX_WHOLE_N_BM = 1;
constexpr uint32_t TFW_WINDOW_DEPTH = 2;
constexpr uint32_t UIW_ORIGIN = 31;  // untilize_into_window: a partial tile-column spills up to TILE - 1 slots
constexpr uint32_t NCHW_WHOLE_TILE_MIN_UNITS_PER_CORE = 4;
// NCHW_IN_PAGES, NCHW_RING_TILES, NCHW_RM_PAGES, NCHW_G_TILES, TOKEN_PAGE_BYTES, WL_TOKEN_PAGES, WINDOW_STAGE_PAGES,
// SFPU_MAX_Q and L1_BUDGET_FRACTION: aten_conv2d_planner.hpp (the factory reads them too).
constexpr uint32_t NCHW_POLL_BYTES = 64;
constexpr uint32_t NCHW_TOKEN_PAGES = 8;
constexpr uint32_t NCHW_BIAS_ROW_BYTES = 128;  // one caller bias tile's row 0: faces 0 and 1 at the DRAM congruence
// The cost model (relative units: one LoFi 32x32x32 tile-matmul).
constexpr double TILIZE_COST = 2.0;
constexpr double SPILL_COST = 1.0;
constexpr double FP32_SPILL_FACTOR = 2.0;
constexpr double UNTILIZE_COST = 1.0;
constexpr double DRAM_BYTES_PER_UNIT = 4096.0;
constexpr double UNIT_OVERHEAD_COST = 200.0;
constexpr double MCAST_STEP_COST = 50.0;
constexpr double MCAST_STEP_LATENCY = 160.0;
constexpr double MCAST_BYTES_PER_UNIT = 280.0;
constexpr double MCAST_SHALLOW_STALL = 100.0;
constexpr double NGROUP_MCAST_SHALLOW_STALL = 0.0;
constexpr double OUT_TAIL_BYTES_PER_UNIT = 2048.0;
constexpr double CHUNK_FILL_COST = 0.0;
constexpr uint32_t PLAN_FIDELITY_PHASES = 4;  // the solve prices the matmul at HiFi4 (PLAN_MATH_FIDELITY)
constexpr uint32_t SFPU_MAC_COST = 256;
constexpr std::array<double, SFPU_MAX_Q + 1> SFPU_Q_COST{0.0, 2.25, 1.31, 1.17, 1.0};
constexpr uint32_t WP_TARGET_STEPS = 4;
constexpr uint64_t WP_MIN_CHUNKED_BYTES = 256 * 1024;
constexpr uint32_t WP_MIN_N_CHUNK = 8;
constexpr uint32_t PREP_STAGE_BYTES = 384 * 1024;
constexpr uint32_t PREP_OUT_BYTES = 128 * 1024;
constexpr uint32_t PREP_COMPACT_MAX = 16;   // a 4-D plane whose kh x kw corner sits in face 0
constexpr uint32_t PREP_CORNER_ALIGN = 64;  // the DRAM-read congruence of a staged corner
constexpr uint32_t FP32_BYTES = 4;
constexpr uint32_t BF16_BYTES = 2;

constexpr std::array<uint32_t, 4> PHASE_ARENA_CBS{cbid::PHASE_IN, cbid::PHASE_OUT, cbid::PHASE_RM, cbid::PHASE_G};
constexpr std::array<uint32_t, 4> ALIAS_RING_PAGES{NCHW_IN_PAGES, NCHW_RING_TILES, NCHW_RM_PAGES, NCHW_G_TILES};

uint32_t cdiv(uint64_t a, uint64_t b) { return static_cast<uint32_t>(tt::div_up(a, b)); }

uint32_t elem_bytes(DataType dtype, std::string_view what) {
    if (dtype == DataType::FLOAT32) {
        return FP32_BYTES;
    }
    if (dtype == DataType::BFLOAT16) {
        return BF16_BYTES;
    }
    throw UnsupportedAxisValue(fmt::format("conv2d_nhwc: {} dtype {} not supported", what, dtype));
}

uint32_t l1_budget() {
    return static_cast<uint32_t>(
        static_cast<double>(tt::tt_metal::hal::get_max_worker_l1_unreserved_size()) * L1_BUDGET_FRACTION);
}

// Plan.regime: "window" (R1, the window cache; every NCHW-entry plan) or "tiles" (Refinement 7 tile-direct: the NHWC
// entry's pointwise convs on whole input tiles). The Python's "direct" regime (RM gather) is unreachable here.
enum class Regime : uint8_t { WINDOW, TILES };

// Formats: the per-call tile sizes and the plan's L1 profile every CB size depends on.
struct Fmt {
    uint32_t t_act, t_w, t_p, t_out, t_in;
    bool fp32_dest;
    uint32_t in_ct_block;
    uint32_t nchw_k = 2;
    std::optional<uint32_t> fill_ring_cap;
    bool sfpu = false;
    bool win_sparse = false;
    uint32_t win_chunk = 0;
};

struct Pl {
    Regime regime = Regime::WINDOW;
    uint32_t bh = 0, bw = 0, bm = 0, bn = 0, taps = 0, chunk = 0, bk = 0, rows = 0, cols = 0;
    uint64_t l1 = 0;
    bool mcast = false;
    uint32_t depth = WEIGHT_DEPTH;
    bool n_grouped = false;
    uint32_t nchw_k = 2;
    std::optional<uint32_t> fill_ring_cap;
    bool win_sparse = false;
    uint32_t win_chunk = 0;
    double cost = 0.0;
};

using Layout = std::map<uint32_t, std::pair<uint32_t, uint32_t>>;  // CB id -> (page size, pages)

uint64_t layout_bytes(const Layout& layout) {
    uint64_t sum = 0;
    for (const auto& [id, pn] : layout) {
        sum += static_cast<uint64_t>(pn.first) * pn.second;
    }
    return sum;
}

Fmt plan_formats(const Fmt& fm, const Pl& p) {
    Fmt f = fm;
    f.nchw_k = p.nchw_k;
    f.fill_ring_cap = p.fill_ring_cap;
    f.win_sparse = p.win_sparse;
    f.win_chunk = p.win_chunk;
    f.in_ct_block = p.win_chunk != 0 ? p.win_chunk : fm.in_ct_block;
    return f;
}

uint32_t win_d_h(const ConvGeometry& g, uint32_t bh, bool sparse) {
    return sparse ? std::min(g.d_h, ((bh - 1) * g.s_h) + 1) : g.d_h;
}

uint32_t win_slot(const ConvGeometry& g, const Fmt& fm) {
    return fm.win_chunk != 0 ? fm.win_chunk * TILE : g.tap_stride;
}

uint32_t block_m(uint32_t bh, uint32_t bw) { return bh * cdiv(bw, TILE); }  // TILE output: the row-pitch map

uint32_t in_ct_block_of(const ConvGeometry& g) {
    uint32_t best = 1;
    for (uint32_t b = 0; b < g.num_bands; ++b) {
        const uint32_t c_lo = b * g.band_cin;
        const uint32_t vcin = std::min(g.band_cin, g.C_in - c_lo);
        best = std::max(best, ((c_lo + vcin - 1) / TILE) - (c_lo / TILE) + 1);
    }
    return best;
}

std::pair<uint32_t, uint32_t> k_split(const ConvGeometry& g, uint32_t block_k, uint32_t win_chunk = 0) {
    if (win_chunk != 0) {
        return {std::min(g.num_taps, std::max(1u, block_k / win_chunk)), win_chunk};
    }
    if (g.tap_tiles <= block_k) {
        return {std::min(g.num_taps, block_k / g.tap_tiles), g.tap_tiles};
    }
    return {1, block_k};
}

std::pair<uint32_t, uint32_t> cache_extent(const ConvGeometry& g, uint32_t bh, uint32_t bw, bool sparse) {
    const uint32_t rows = ((bh - 1) * g.s_h) + ((g.kH - 1) * win_d_h(g, bh, sparse)) + 1;
    const uint32_t cols = ((bw - 1) * g.s_w) + ((g.kW - 1) * g.d_w) + 1;
    return {rows, cols};
}

// _spatial_shape: the spatial block for a target block_m.
std::pair<uint32_t, uint32_t> spatial_shape(const ConvGeometry& g, Regime regime, uint32_t target_m, bool sparse) {
    const uint32_t px = TILE * target_m;
    if (regime == Regime::TILES) {  // whole input tile-rows: bw is a multiple of 32 (W_out % 32 == 0)
        const uint32_t bw = std::min(g.W_out, px);
        return {std::max(1u, std::min(g.H_out, px / bw)), bw};
    }
    std::vector<uint32_t> cands;
    if (g.W_out <= px) {
        cands.push_back(g.W_out);
    }
    for (uint32_t c = 1; TILE * c < g.W_out && c <= target_m; ++c) {
        cands.push_back(TILE * c);
    }
    if (cands.empty()) {
        cands.push_back(std::min(g.W_out, TILE));
    }
    bool have = false;
    double best_ratio = 0.0;
    int64_t best_neg = 0;
    uint32_t best_bh = 0, best_bw = 0;
    for (const uint32_t bw : cands) {
        const uint32_t bh = std::max(1u, std::min(g.H_out, px / bw));
        const auto [rows, cols] = cache_extent(g, bh, bw, sparse);
        const uint64_t npx = static_cast<uint64_t>(bh) * bw;
        const double ratio = static_cast<double>(static_cast<uint64_t>(rows) * cols) / static_cast<double>(npx);
        const int64_t neg = -static_cast<int64_t>(npx);
        if (!have || ratio < best_ratio || (ratio == best_ratio && neg < best_neg)) {
            have = true;
            best_ratio = ratio;
            best_neg = neg;
            best_bh = bh;
            best_bw = bw;
        }
    }
    return {best_bh, best_bw};
}

uint32_t fill_batch(const Fmt& fm) { return std::max(1u, FILL_BATCH_TILES / fm.in_ct_block); }
uint32_t fill_rows_ring(const Fmt& fm) { return FILL_RING_BATCHES * fill_batch(fm); }

uint32_t fill_tiles_ring(const Fmt& fm, uint32_t cache_rows, uint32_t cache_cols) {
    const uint32_t whole = cache_rows * (cdiv(cache_cols - 1, TILE) + 1);
    // DEBUG (local only): ATEN_CONV_RING_CAP_KB overrides the ring cap.
    static const uint32_t cap_env = std::getenv("ATEN_CONV_RING_CAP_KB") != nullptr
                                        ? static_cast<uint32_t>(std::atol(std::getenv("ATEN_CONV_RING_CAP_KB"))) * 1024
                                        : FILL_TILES_RING_MAX_BYTES;
    const uint32_t ring_cap = fm.fill_ring_cap.has_value() ? *fm.fill_ring_cap : cap_env;
    const uint32_t cap = std::max(1u, ring_cap / (fm.in_ct_block * fm.t_in));
    return std::max(fill_batch(fm), std::min(whole, cap));
}

std::pair<uint32_t, uint32_t> subblock(uint32_t bm, uint32_t bn, bool fp32_dest) {
    const uint32_t limit = fp32_dest ? 4 : 8;
    uint32_t bh = 1, bw = 1;
    for (uint32_t h = 1; h <= limit; ++h) {
        for (uint32_t w = 1; w <= limit; ++w) {
            if (h * w > limit || bm % h != 0 || bn % w != 0) {
                continue;
            }
            if (h * w > bh * bw || (h * w == bh * bw && w > bw)) {
                bh = h;
                bw = w;
            }
        }
    }
    return {bh, bw};
}

// tilize_from_window: window regime, tile-multiple slots, TILE output (TILE output on both entries).
bool tfw_applies(const ConvGeometry& g, Regime regime) { return regime == Regime::WINDOW && g.tap_stride % TILE == 0; }

std::pair<uint32_t, uint32_t> nchw_ks(const ConvGeometry& g, uint32_t num_cores) {
    auto halves = [&](uint64_t whole_units) -> uint32_t {
        return whole_units >= static_cast<uint64_t>(NCHW_WHOLE_TILE_MIN_UNITS_PER_CORE) * num_cores ? 2 : 1;
    };
    const uint64_t in_units = static_cast<uint64_t>(g.N) * cdiv(g.H, TILE) * cdiv(g.W, TILE) * cdiv(g.C_in, TILE);
    const uint64_t out_units =
        static_cast<uint64_t>(g.N) * cdiv(g.H_out, TILE) * cdiv(g.W_out, TILE) * cdiv(g.C_out, TILE);
    return {halves(in_units), halves(out_units)};
}

std::pair<uint32_t, uint32_t> nchw_spill(const ConvGeometry& g, uint32_t bw) {
    int64_t left = 0, right = 0;
    const int64_t tile = TILE;
    for (uint32_t w_blk = 0; w_blk < cdiv(g.W_out, bw); ++w_blk) {
        const int64_t w0 = static_cast<int64_t>(w_blk) * bw;
        const int64_t valid_w = std::min<int64_t>(g.W_out - w0, bw);
        const int64_t iw_base = (w0 * g.s_w) - g.pl;
        const int64_t need = ((valid_w - 1) * g.s_w) + (static_cast<int64_t>(g.kW - 1) * g.d_w) + 1;
        const int64_t c_a = std::max<int64_t>(0, -iw_base);
        const int64_t c_b = std::min<int64_t>(need, std::max<int64_t>(0, static_cast<int64_t>(g.W) - iw_base));
        if (c_a >= c_b) {
            continue;
        }
        const int64_t wt_lo = (iw_base + c_a) / tile;
        const int64_t wt_hi = (iw_base + c_b - 1) / tile;
        left = std::max(left, iw_base - (tile * wt_lo));
        right = std::max(right, (tile * (wt_hi + 1)) - iw_base - need);
    }
    return {static_cast<uint32_t>(left), static_cast<uint32_t>(right)};
}

std::pair<uint32_t, uint32_t> nchw_window_geom(const ConvGeometry& g, uint32_t bw, uint32_t cache_cols) {
    const auto [left, right] = nchw_spill(g, bw);
    return {cache_cols + std::max(left, right), left};
}

uint32_t nchw_bias_bytes(const ConvGeometry& g, uint32_t has_bias) {
    return has_bias * ((cdiv(g.C_out, TILE) * NCHW_BIAS_ROW_BYTES) + (g.num_bands * g.N_band_tiles * TILE * g.e_act));
}

void alias_phase(Layout& layout) {
    const auto [w_page, w_pages] = layout.at(cbid::WEIGHT_TILES);
    const uint64_t arena = static_cast<uint64_t>(w_page) * w_pages;
    uint64_t used = 0;
    bool any_alias = false;
    for (const uint32_t id : PHASE_ARENA_CBS) {
        const auto [page, n] = layout.at(id);
        const uint64_t bytes = static_cast<uint64_t>(page) * n;
        if (n != 0 && used + bytes <= arena) {
            layout[id] = {page, 0};
            used += bytes;
            any_alias = true;
        }
    }
    if (any_alias) {
        layout[cbid::PHASE_GO] = {TOKEN_PAGE_BYTES, 1};
    }
}

std::array<uint32_t, 4> alias_offsets(const Layout& layout) {
    std::array<uint32_t, 4> out{
        ::aten_conv2d::ALIAS_NONE, ::aten_conv2d::ALIAS_NONE, ::aten_conv2d::ALIAS_NONE, ::aten_conv2d::ALIAS_NONE};
    uint32_t off = 0;
    for (size_t i = 0; i < PHASE_ARENA_CBS.size(); ++i) {
        const auto [page, n] = layout.at(PHASE_ARENA_CBS[i]);
        if (n == 0) {
            out[i] = off;
            off += page * ALIAS_RING_PAGES[i];
        }
    }
    return out;
}

// _cb_layout. NCHW entry: the window path on the NHWC scratch in its final form, the bias tail, the phases. NHWC
// entry: the tile-direct A ring, or the window regime's generic layout (the im2col row ring, the window at slot
// granularity, the TILE-input fill rings), which the descriptor reshapes for tilize_from_window after the solve.
Layout cb_layout(
    const ConvGeometry& g,
    Regime regime,
    uint32_t bh,
    uint32_t bw,
    uint32_t block_n,
    uint32_t block_k,
    uint32_t has_bias,
    const Fmt& fm,
    uint32_t weight_depth) {
    const auto [taps, chunk] = k_split(g, block_k, fm.win_chunk);
    const uint32_t bk = taps * chunk;
    const uint32_t bm = block_m(bh, bw);
    const uint32_t slot = win_slot(g, fm) * g.e_act;
    const uint32_t out_group = subblock(bm, block_n, fm.fp32_dest).first;
    if (!g.nchw) {
        Layout layout;
        if (regime == Regime::TILES) {
            // Tile-direct: the reader delivers the A tiles (input format) double-buffered per K-block.
            layout[cbid::FILL_CONSTANTS] = {slot, 1};
            layout[cbid::IM2COL_TILES] = {fm.t_in, IM2COL_ROWS_DEPTH * bm * bk};
            layout[cbid::WEIGHT_TILES] = {fm.t_w, weight_depth * bk * block_n};
            layout[cbid::MATMUL_PARTIALS] = {fm.t_p, bm * block_n};
            layout[cbid::OUTPUT_ROWS] = {fm.t_out, OUTPUT_ROWS_DEPTH * out_group * block_n};
            return layout;
        }
        const auto [rows, cols] = cache_extent(g, bh, bw, fm.win_sparse);
        layout[cbid::FILL_CONSTANTS] = {slot + (has_bias * chunk * fm.t_act), 1};  // zero row + bias ones-panel
        layout[cbid::IM2COL_ROWS] = {fm.t_act, IM2COL_ROWS_DEPTH * bm * bk};
        layout[cbid::IM2COL_TILES] = {fm.t_act, bm * bk};
        layout[cbid::WEIGHT_TILES] = {fm.t_w, weight_depth * bk * block_n};
        layout[cbid::MATMUL_PARTIALS] = {fm.t_p, bm * block_n};
        layout[cbid::OUTPUT_ROWS] = {fm.t_out, OUTPUT_ROWS_DEPTH * out_group * block_n};
        layout[cbid::WINDOW_CACHE] = {slot, WINDOW_CACHE_DEPTH * rows * cols};
        layout[cbid::INPUT_TILES] = {fm.t_in, fill_tiles_ring(fm, rows, cols) * fm.in_ct_block};
        layout[cbid::INPUT_ROWS] = {fm.t_act, fill_rows_ring(fm) * fm.in_ct_block};
        if ((fm.win_sparse || fm.win_chunk != 0) && tfw_applies(g, regime)) {
            // Refinement 7 fallback plans on the NHWC entry: the layout tfw_window_cbs gives the program (no
            // IM2COL_ROWS; untilize_into_window: a window of rows x (cols + UIW_ORIGIN) + UIW_ORIGIN slots and one
            // INPUT_ROWS page), so that the solve's L1 check is the program's (other plans keep their estimate)
            const bool uiw = g.num_bands == 1 && fm.in_ct_block * TILE == win_slot(g, fm);
            const uint32_t pitch = uiw ? cols + UIW_ORIGIN : cols;
            const uint32_t origin = uiw ? UIW_ORIGIN : 0;
            layout.erase(cbid::IM2COL_ROWS);
            layout[cbid::WINDOW_CACHE] = {((rows * pitch) + origin) * slot, 1};
            if (uiw) {
                layout[cbid::INPUT_ROWS] = {fm.t_act, 1};
            }
        }
        return layout;
    }
    const auto [rows, cols] = cache_extent(g, bh, bw, fm.win_sparse);
    const bool uiw = g.num_bands == 1 && fm.in_ct_block * TILE == win_slot(g, fm);
    const auto [pitch, origin] = uiw ? nchw_window_geom(g, bw, cols) : std::pair<uint32_t, uint32_t>{cols, 0};
    Layout layout;
    layout[cbid::FILL_CONSTANTS] = {slot + (has_bias * chunk * fm.t_act) + nchw_bias_bytes(g, has_bias), 1};
    layout[cbid::IM2COL_TILES] = {fm.t_act, fm.sfpu ? 1 : bm * bk};
    layout[cbid::WEIGHT_TILES] = {fm.t_w, weight_depth * bk * block_n};
    layout[cbid::MATMUL_PARTIALS] = {fm.t_p, bm * block_n};
    layout[cbid::OUTPUT_ROWS] = {fm.t_out, OUTPUT_ROWS_DEPTH * out_group * block_n};
    layout[cbid::WINDOW_CACHE] = {((rows * pitch) + origin) * slot, WINDOW_CACHE_DEPTH};
    layout[cbid::INPUT_TILES] = {fm.t_in, fill_tiles_ring(fm, rows, cols) * fm.in_ct_block};
    layout[cbid::INPUT_ROWS] = {fm.t_act, uiw ? 1 : fill_rows_ring(fm) * fm.in_ct_block};
    layout[cbid::PHASE_SCRATCH] = {NCHW_POLL_BYTES, 1};
    layout[cbid::PHASE_IN] = {fm.t_in, NCHW_IN_PAGES};
    layout[cbid::PHASE_OUT] = {fm.t_in, NCHW_RING_TILES};
    layout[cbid::PHASE_RM] = {fm.t_in, NCHW_RM_PAGES};
    layout[cbid::PHASE_G] = {fm.t_in, NCHW_G_TILES};
    layout[cbid::PHASE_TOK_C] = {TOKEN_PAGE_BYTES, NCHW_TOKEN_PAGES};
    layout[cbid::PHASE_TOK_W] = {TOKEN_PAGE_BYTES, NCHW_TOKEN_PAGES};
    alias_phase(layout);  // PHASE_ALIAS and ALIAS_IN_SOLVE
    return layout;
}

uint64_t l1_total(
    const ConvGeometry& g,
    Regime regime,
    uint32_t bh,
    uint32_t bw,
    uint32_t block_n,
    uint32_t block_k,
    uint32_t has_bias,
    const Fmt& fm,
    uint32_t weight_depth) {
    return layout_bytes(cb_layout(g, regime, bh, bw, block_n, block_k, has_bias, fm, weight_depth));
}

bool uiw_applies(const ConvGeometry& g, const Pl& plan) {
    const uint32_t icb = plan.win_chunk != 0 ? plan.win_chunk : in_ct_block_of(g);
    const uint32_t slot = plan.win_chunk != 0 ? plan.win_chunk * TILE : g.tap_stride;
    return g.num_bands == 1 && icb * TILE == slot;  // zeros padding
}

struct TfwWindow {
    uint32_t depth;
    bool uiw;
    uint32_t pitch, origin;
};

TfwWindow tfw_window_cbs(
    const ConvGeometry& g,
    const Pl& plan,
    Layout& layout,
    uint32_t budget,
    std::optional<uint32_t> depth = std::nullopt) {
    layout.erase(cbid::IM2COL_ROWS);
    const bool uiw = uiw_applies(g, plan);
    uint32_t pitch = uiw ? plan.cols + UIW_ORIGIN : plan.cols;
    uint32_t origin = uiw ? UIW_ORIGIN : 0;
    if (uiw && g.nchw) {
        std::tie(pitch, origin) = nchw_window_geom(g, plan.bw, plan.cols);
    }
    const uint32_t slot = plan.win_chunk != 0 ? plan.win_chunk * TILE : g.tap_stride;
    const uint32_t window_bytes = ((plan.rows * pitch) + origin) * slot * g.e_act;
    if (uiw) {
        layout[cbid::INPUT_ROWS] = {layout.at(cbid::INPUT_ROWS).first, 1};
    }
    uint64_t rest = 0;
    for (const auto& [id, pn] : layout) {
        if (id != cbid::WINDOW_CACHE) {
            rest += static_cast<uint64_t>(pn.first) * pn.second;
        }
    }
    const uint32_t d =
        depth.has_value()
            ? *depth
            : (rest + (static_cast<uint64_t>(TFW_WINDOW_DEPTH) * window_bytes) <= budget ? TFW_WINDOW_DEPTH : 1);
    layout[cbid::WINDOW_CACHE] = {window_bytes, d};
    return {d, uiw, pitch, origin};
}

uint32_t plan_nkb(const ConvGeometry& g, const Pl& plan, uint32_t has_bias) {
    return (cdiv(g.num_taps, plan.taps) * cdiv(g.tap_tiles, plan.chunk)) + has_bias;
}

bool weight_resident(
    const ConvGeometry& g, uint32_t num_n_blocks, uint32_t num_k_blocks, uint32_t weight_depth, bool weight_mcast) {
    return !weight_mcast && g.num_bands == 1 && num_n_blocks == 1 && weight_depth % num_k_blocks == 0;
}

bool weight_mcast_applies(
    const ConvGeometry& g, uint64_t num_units, uint32_t num_n_blocks, uint32_t num_cores, uint64_t stream_bytes) {
    if (!(g.num_bands == 1 && num_n_blocks == 1)) {
        return false;
    }
    if (num_units >= num_cores) {
        return true;
    }
    return num_units >= 2 && stream_bytes <= MCAST_PARTIAL_MAX_STREAM_BYTES;
}

uint32_t n_group_rows(const ConvGeometry& g, uint32_t num_n_blocks, uint32_t num_cores, uint32_t grid_x) {
    if (grid_x == 0 || num_n_blocks < 2 || g.num_bands != 1) {
        return 0;
    }
    return (num_cores / grid_x) / num_n_blocks;
}

// _act_bytes: one window fill per (m_block, band); tile-direct: the input tiles of every unit (re-read per n-block).
uint64_t act_bytes(
    const ConvGeometry& g,
    Regime regime,
    uint32_t bh,
    uint32_t bw,
    uint32_t bm,
    uint64_t m_blocks,
    uint64_t units,
    uint32_t t_in,
    bool sparse) {
    if (regime == Regime::TILES) {
        return units * bm * g.K_band_tiles * t_in;
    }
    const auto [rows, cols] = cache_extent(g, bh, bw, sparse);
    return m_blocks * g.num_bands * rows * cols * g.band_cin * g.e_act;
}

double sfpu_n_cost(uint32_t block_n) {
    const uint32_t full = block_n / SFPU_MAX_Q;
    const uint32_t rest = block_n % SFPU_MAX_Q;
    return (static_cast<double>(full * SFPU_MAX_Q) * SFPU_Q_COST[SFPU_MAX_Q]) +
           (rest != 0 ? static_cast<double>(rest) * SFPU_Q_COST[rest] : 0.0);
}

std::vector<uint32_t> candidates_m(uint32_t m_cap) {
    std::vector<uint32_t> out;
    uint32_t v = 1;
    while (v <= m_cap) {
        out.push_back(v);
        v = v < 16 ? v + 1 : static_cast<uint32_t>(static_cast<double>(v) * 1.15) + 1;
    }
    if (std::find(out.begin(), out.end(), m_cap) == out.end()) {
        out.push_back(m_cap);
    }
    return out;
}

std::vector<uint32_t> candidates_k(const ConvGeometry& g, uint32_t win_chunk) {
    if (win_chunk != 0) {
        std::vector<uint32_t> out;
        for (uint32_t t = 1; t <= g.num_taps; ++t) {
            out.push_back(t * win_chunk);
        }
        return out;
    }
    std::set<uint32_t> ks{g.K_band_tiles};
    for (uint32_t t = 1; t <= g.num_taps; ++t) {
        ks.insert(t * g.tap_tiles);
    }
    for (uint32_t c = g.tap_tiles; c > 1;) {
        c = cdiv(c, 2);
        ks.insert(c);
    }
    std::vector<uint32_t> out;
    for (const uint32_t k : ks) {
        if (k >= 1 && k <= g.K_band_tiles) {
            out.push_back(k);
        }
    }
    return out;
}

struct SolveCtx {
    const ConvGeometry& g;
    uint32_t num_cores;
    uint32_t budget;
    uint32_t has_bias;
    uint32_t fidelity_phases;
};

// DEBUG (local only): ATEN_CONV_FORCE="bm=4,bn=8,bk=24,depth=2,mcast=1,fullk=0,rs=0" restricts the solve (plan sweeps).
struct DebugForce {
    uint32_t bm = 0, bn = 0, bk = 0, depth = 0;
    int mcast = -1, fullk = -1, rs = -1;
};
inline const DebugForce& debug_force() {
    static const DebugForce f = [] {
        DebugForce d;
        const char* e = std::getenv("ATEN_CONV_FORCE");
        if (e == nullptr) {
            return d;
        }
        std::string str(e);
        size_t pos = 0;
        while (pos < str.size()) {
            size_t end = str.find(',', pos);
            if (end == std::string::npos) {
                end = str.size();
            }
            const std::string kv = str.substr(pos, end - pos);
            const size_t eq = kv.find('=');
            if (eq != std::string::npos) {
                const std::string k = kv.substr(0, eq);
                const long v = std::atol(kv.c_str() + eq + 1);
                if (k == "bm") d.bm = v;
                if (k == "bn") d.bn = v;
                if (k == "bk") d.bk = v;
                if (k == "depth") d.depth = v;
                if (k == "mcast") d.mcast = static_cast<int>(v);
                if (k == "fullk") d.fullk = static_cast<int>(v);
                if (k == "rs") d.rs = static_cast<int>(v);
            }
            pos = end + 1;
        }
        return d;
    }();
    return f;
}

// _solve: the coarsest L1-feasible (block_m, block_n, block_k) by modelled cost. grid_x 0 = None.
std::optional<Pl> solve_extents(const SolveCtx& c, Regime regime, const Fmt& fm, bool mcast, uint32_t grid_x) {
    const ConvGeometry& g = c.g;
    const bool fp32_dest = fm.fp32_dest;
    const uint64_t m_tiles_total = static_cast<uint64_t>(g.N) * cdiv(static_cast<uint64_t>(g.H_out) * g.W_out, TILE);
    const uint32_t m_cap = std::max(1u, cdiv(m_tiles_total * g.num_bands, c.num_cores));
    const auto base_v = candidates_m(m_cap);
    const std::set<uint32_t> base_m(base_v.begin(), base_v.end());
    std::set<uint32_t> all_m = base_m;
    if (mcast && grid_x != 0) {
        for (const uint32_t v : candidates_m(cdiv(m_tiles_total, grid_x))) {
            all_m.insert(v);
        }
    }
    const uint32_t k_real = g.K_band_tiles + c.has_bias;
    std::set<uint32_t> bn_set;
    for (uint32_t d = 1; d <= g.N_band_tiles; ++d) {
        bn_set.insert(cdiv(g.N_band_tiles, d));
    }
    const uint32_t nwc = fm.win_chunk != 0 ? cdiv(g.tap_tiles, fm.win_chunk) : 1;
    const auto k_cands = candidates_k(g, fm.win_chunk);

    struct Best {
        double cost;
        int64_t neg;
        uint32_t depth;
        uint32_t bh, bw, bn, bk;
        bool grouped;
        Fmt fm_c;
    };
    using Shapes = std::vector<std::pair<uint32_t, std::pair<uint32_t, uint32_t>>>;

    auto search = [&](const Shapes& shapes) -> std::optional<Best> {
        std::optional<Best> best;
        for (const auto& [bm_target, shape] : shapes) {
            const auto [bh, bw] = shape;
            const uint32_t bm = block_m(bh, bw);
            if (debug_force().bm != 0 && bm != debug_force().bm) {  // DEBUG (local only)
                continue;
            }
            const uint64_t m_blocks = static_cast<uint64_t>(g.N) * cdiv(g.H_out, bh) * cdiv(g.W_out, bw);
            for (const uint32_t bn : bn_set) {
                if (debug_force().bn != 0 && bn != debug_force().bn) {  // DEBUG (local only)
                    continue;
                }
                const uint32_t nnb = cdiv(g.N_band_tiles, bn);
                const uint64_t units = m_blocks * g.num_bands * nnb;
                uint64_t upc = tt::div_up(units, c.num_cores);
                const uint32_t group_rows = mcast ? n_group_rows(g, nnb, c.num_cores, grid_x) : 0;
                const uint32_t group_cores = group_rows * grid_x;
                Fmt fm_c = fm;
                if (group_rows != 0) {
                    upc = tt::div_up(m_blocks, group_cores);
                    const auto [k_in, k_out] = nchw_ks(g, nnb * group_cores);
                    fm_c.nchw_k = g.nchw ? std::max(k_in, k_out) : 2;
                    fm_c.fill_ring_cap = NGROUP_FILL_RING_MAX_BYTES;
                } else if (!base_m.contains(bm_target)) {
                    continue;
                }
                const auto [sb_h, sb_w] = subblock(bm, bn, fp32_dest);
                for (const uint32_t bk : k_cands) {
                    if (debug_force().bk != 0 && bk != debug_force().bk) {  // DEBUG (local only)
                        continue;
                    }
                    const std::vector<uint32_t> depths =
                        mcast ? std::vector<uint32_t>(WEIGHT_MCAST_DEPTHS.begin(), WEIGHT_MCAST_DEPTHS.end())
                              : std::vector<uint32_t>{WEIGHT_DEPTH};
                    for (const uint32_t depth : depths) {
                        if (debug_force().depth != 0 && depth != debug_force().depth) {  // DEBUG (local only)
                            continue;
                        }
                        const uint64_t l1 = l1_total(g, regime, bh, bw, bn, bk, c.has_bias, fm_c, depth);
                        if (l1 > c.budget) {
                            continue;
                        }
                        const auto [taps, chunk] = k_split(g, bk, fm.win_chunk);
                        const uint32_t bk_eff = taps * chunk;
                        const uint32_t nkb = (cdiv(g.num_taps, taps) * cdiv(g.tap_tiles, chunk)) + c.has_bias;
                        double mm = 0.0;
                        if (fm.sfpu) {
                            mm = static_cast<double>(bm) * sfpu_n_cost(bn) * static_cast<double>(k_real) *
                                 static_cast<double>(c.fidelity_phases);
                        } else {
                            mm = static_cast<double>(static_cast<uint64_t>(bm) * bn * k_real * c.fidelity_phases) *
                                 (1.0 + (1.0 / static_cast<double>(sb_h * sb_w)));
                        }
                        const double tz =
                            regime == Regime::TILES
                                ? 0.0
                                : static_cast<double>(static_cast<uint64_t>(nkb) * bm * bk_eff) * TILIZE_COST;
                        const double spill = static_cast<double>(static_cast<uint64_t>(nkb - 1) * bm * bn) *
                                             SPILL_COST * (fp32_dest ? FP32_SPILL_FACTOR : 1.0);
                        const double unt = (static_cast<double>(static_cast<uint64_t>(bm) * bn) * UNTILIZE_COST) +
                                           (static_cast<double>(nwc - 1) * CHUNK_FILL_COST);
                        double compute = 0.0, dram = 0.0, tail = 0.0;
                        const uint64_t step_bytes = static_cast<uint64_t>(bk_eff) * bn * fm.t_w;
                        if (mcast) {
                            if (group_rows == 0 &&
                                !weight_mcast_applies(g, units, nnb, c.num_cores, upc * nkb * step_bytes)) {
                                continue;
                            }
                            const uint64_t groups = group_rows != 0 ? nnb : 1;
                            double step_compute = ((mm + tz + spill) / static_cast<double>(nkb)) + MCAST_STEP_COST;
                            const double shallow = group_rows != 0 ? NGROUP_MCAST_SHALLOW_STALL : MCAST_SHALLOW_STALL;
                            step_compute += depth <= WEIGHT_DEPTH ? shallow : 0.0;
                            const double step_delivery =
                                MCAST_STEP_LATENCY + (static_cast<double>(step_bytes) / MCAST_BYTES_PER_UNIT);
                            compute = static_cast<double>(upc) *
                                      ((static_cast<double>(nkb) * std::max(step_compute, step_delivery)) + unt +
                                       UNIT_OVERHEAD_COST);
                            uint64_t act = act_bytes(g, regime, bh, bw, bm, m_blocks, units, fm.t_in, fm.win_sparse);
                            act *= group_rows != 0 ? groups : (fm.win_chunk != 0 ? nnb : 1);
                            const uint64_t w_dram = groups * upc * nkb * step_bytes;
                            dram = static_cast<double>(act + w_dram) / DRAM_BYTES_PER_UNIT;
                            const uint64_t busy = group_rows != 0 ? groups * group_cores : c.num_cores;
                            tail = static_cast<double>(busy * bm * bn * fm.t_out) / OUT_TAIL_BYTES_PER_UNIT;
                        } else {
                            compute = static_cast<double>(upc) * (mm + tz + spill + unt);
                            const uint64_t w_blocks = units * nkb;
                            dram = static_cast<double>(w_blocks * step_bytes) / DRAM_BYTES_PER_UNIT;
                        }
                        const double cost = std::max(compute, dram) + (0.25 * std::min(compute, dram)) + tail;
                        const int64_t neg = -static_cast<int64_t>(static_cast<uint64_t>(bm) * bn * bk_eff);
                        const bool better =
                            !best.has_value() || cost < best->cost ||
                            (cost == best->cost && (neg < best->neg || (neg == best->neg && depth < best->depth)));
                        if (better) {
                            best = Best{cost, neg, depth, bh, bw, bn, bk_eff, group_rows != 0, fm_c};
                        }
                    }
                }
            }
        }
        return best;
    };

    Shapes shapes;
    for (const uint32_t bm : all_m) {
        shapes.emplace_back(bm, spatial_shape(g, regime, bm, fm.win_sparse));
    }
    auto best = search(shapes);
    const std::pair<uint32_t, uint32_t> smallest{1, std::min(g.W_out, TILE)};
    const bool has_smallest =
        std::any_of(shapes.begin(), shapes.end(), [&](const auto& s) { return s.second == smallest; });
    if (!best.has_value() && regime == Regime::WINDOW && !has_smallest) {
        best = search(Shapes{{1, smallest}});
    }
    if (!best.has_value()) {
        return std::nullopt;
    }
    const auto [taps, chunk] = k_split(g, best->bk, fm.win_chunk);
    const auto [rows, cols] = cache_extent(g, best->bh, best->bw, fm.win_sparse);
    Pl p;
    p.regime = regime;
    p.bh = best->bh;
    p.bw = best->bw;
    p.bm = block_m(best->bh, best->bw);
    p.bn = best->bn;
    p.taps = taps;
    p.chunk = chunk;
    p.bk = taps * chunk;
    p.rows = rows;
    p.cols = cols;
    p.l1 = l1_total(g, regime, best->bh, best->bw, best->bn, best->bk, c.has_bias, best->fm_c, best->depth);
    p.mcast = mcast;
    p.depth = best->depth;
    p.n_grouped = best->grouped;
    p.nchw_k = best->fm_c.nchw_k;
    p.fill_ring_cap = best->fm_c.fill_ring_cap;
    p.win_sparse = fm.win_sparse;
    p.win_chunk = fm.win_chunk;
    p.cost = best->cost;
    return p;
}

Pl with_resident_weights(const SolveCtx& c, const Pl& plan, const Fmt& fm) {
    const ConvGeometry& g = c.g;
    const uint32_t nkb = plan_nkb(g, plan, c.has_bias);
    const uint32_t nnb = cdiv(g.N_band_tiles, plan.bn);
    if (plan.mcast || g.num_bands != 1 || nnb != 1 || weight_resident(g, nnb, nkb, plan.depth, false)) {
        return plan;
    }
    const uint32_t depth = nkb;
    const uint64_t l1 = l1_total(g, plan.regime, plan.bh, plan.bw, plan.bn, plan.bk, c.has_bias, fm, depth);
    if (l1 > c.budget) {
        return plan;
    }
    Pl out = plan;
    out.depth = depth;
    out.l1 = l1;
    return out;
}

bool weight_dominated(const SolveCtx& c, const Pl& plan, const Fmt& fm) {
    const ConvGeometry& g = c.g;
    const uint64_t m_blocks = static_cast<uint64_t>(g.N) * cdiv(g.H_out, plan.bh) * cdiv(g.W_out, plan.bw);
    uint64_t units = m_blocks * g.num_bands * cdiv(g.N_band_tiles, plan.bn);
    const uint32_t nkb = plan_nkb(g, plan, c.has_bias);
    const uint64_t block_bytes = static_cast<uint64_t>(plan.bk) * plan.bn * fm.t_w;
    if (weight_resident(g, cdiv(g.N_band_tiles, plan.bn), nkb, plan.depth, false)) {
        if (nkb * block_bytes <= MCAST_MIN_RESIDENT_WEIGHT_BYTES) {
            return false;
        }
        units = std::min<uint64_t>(units, c.num_cores);
    }
    const uint64_t w_bytes = units * nkb * block_bytes;
    const uint64_t act = act_bytes(g, plan.regime, plan.bh, plan.bw, plan.bm, m_blocks, units, fm.t_in, fm.win_sparse);
    const uint64_t out_bytes =
        static_cast<uint64_t>(g.N) * g.H_out * g.W_out * g.num_bands * g.band_cout * fm.t_out / 1024;
    return w_bytes > act + out_bytes;
}

std::optional<Pl> solve_with_mcast(const SolveCtx& c, Regime regime, const Fmt& fm, uint32_t grid_x) {
    std::optional<Pl> plan = solve_extents(c, regime, fm, false, 0);
    if (plan.has_value()) {
        plan = with_resident_weights(c, *plan, fm);
    }
    if (debug_force().mcast == 0) {  // DEBUG (local only)
        return plan;
    }
    if (plan.has_value() && !fm.sfpu && (debug_force().mcast == 1 || weight_dominated(c, *plan, fm))) {
        std::optional<Pl> mplan = solve_extents(c, regime, fm, true, 0);
        if (grid_x != 0 && mplan.has_value() && mplan->bm <= NGROUP_MAX_WHOLE_N_BM) {
            mplan = solve_extents(c, regime, fm, true, grid_x);
        }
        if (!mplan.has_value() && grid_x != 0) {
            mplan = solve_extents(c, regime, fm, true, grid_x);
        }
        if (mplan.has_value()) {
            return mplan;
        }
    }
    return plan;
}

// (sparse_only, chunk) of the forced window fallback (TT_CONV2D_NHWC_WIN_FALLBACK); chunk 0 = the best one.
using Forced = std::optional<std::pair<bool, uint32_t>>;

std::optional<Pl> solve_dilated_fallback(const SolveCtx& c, const Fmt& fm, uint32_t grid_x, const Forced& forced) {
    const ConvGeometry& g = c.g;
    // _win_fallback_applies: a one-band window (either entry: the NHWC entry's TILE input fills the window through
    // the same untilize_into_window walk as the NCHW entry's NHWC scratch)
    if (!(g.num_bands == 1 && !fm.sfpu)) {
        return std::nullopt;
    }
    auto solve = [&](Fmt f) {
        auto p = solve_with_mcast(c, Regime::WINDOW, f, grid_x);
        if (!p.has_value() && f.fill_ring_cap != std::optional<uint32_t>(NGROUP_FILL_RING_MAX_BYTES)) {
            f.fill_ring_cap = NGROUP_FILL_RING_MAX_BYTES;
            p = solve_with_mcast(c, Regime::WINDOW, f, grid_x);
        }
        return p;
    };
    const bool sparse_only = forced.has_value() && forced->first;
    const uint32_t forced_chunk = forced.has_value() ? forced->second : 0;
    std::optional<Pl> best;
    if (!forced.has_value() || sparse_only) {
        Fmt f = fm;
        f.win_sparse = true;
        auto plan = solve(f);
        // The NCHW entry takes the whole-channel sparse window where one fits; the NHWC entry weighs it against the
        // channel-chunked windows below (a whole-channel window of a wide input fits only small blocks that every
        // n-block refills: 2048 -> 256 d6 at 32x64, 640 us against 238 chunked)
        if (plan.has_value() && !g.nchw && !sparse_only) {
            best = plan;
        } else if (plan.has_value() || sparse_only) {
            return plan;
        }
    }
    for (uint32_t ch = g.tap_tiles - 1; ch >= 1; --ch) {
        if (g.tap_tiles % ch != 0 || (forced_chunk != 0 && ch != forced_chunk)) {
            continue;
        }
        Fmt f = fm;
        f.win_sparse = true;
        f.win_chunk = ch;
        f.in_ct_block = ch;
        auto p = solve(f);
        if (p.has_value() && (!best.has_value() || p->cost < best->cost)) {
            best = p;
        }
    }
    return best;
}

// _tile_direct_applies: the NHWC entry's 1x1 / stride-1 / unpadded conv on TILE input with TILE output, 32-aligned
// W and C_in, one band, no bias: every output tile-row's A tiles are input tiles.
bool tile_direct_applies(const ConvGeometry& g, uint32_t has_bias) {
    return !g.nchw && g.kH == 1 && g.kW == 1 && g.s_h == 1 && g.s_w == 1 && g.pt == 0 && g.pb == 0 && g.pl == 0 &&
           g.pr == 0 && g.num_bands == 1 && has_bias == 0 && g.C_in % TILE == 0 && g.W % TILE == 0;
}

Pl select_plan(const SolveCtx& c, const Fmt& fm, uint32_t grid_x, const Forced& forced) {
    const ConvGeometry& g = c.g;
    if (tile_direct_applies(g, c.has_bias)) {
        auto plan = solve_with_mcast(c, Regime::TILES, fm, grid_x);
        if (plan.has_value()) {
            return *plan;
        }
    }
    if (forced.has_value() && g.nchw && g.num_bands == 1 && !fm.sfpu) {
        auto plan = solve_dilated_fallback(c, fm, grid_x, forced);
        if (plan.has_value()) {
            return *plan;
        }
    }
    auto plan = solve_with_mcast(c, Regime::WINDOW, fm, grid_x);
    if (!plan.has_value() && fm.fill_ring_cap != std::optional<uint32_t>(NGROUP_FILL_RING_MAX_BYTES)) {
        Fmt lean = fm;
        lean.fill_ring_cap = NGROUP_FILL_RING_MAX_BYTES;
        plan = solve_with_mcast(c, Regime::WINDOW, lean, grid_x);
    }
    if (!plan.has_value()) {
        plan = solve_dilated_fallback(c, fm, grid_x, std::nullopt);
    }
    if (!plan.has_value()) {
        throw SupportRefusal(fmt::format(
            "conv2d_nhwc: no window block extents fit the L1 budget (TILE input, C_in={}, {}-byte elements, kernel "
            "{}x{}): refinement candidate",
            g.C_in,
            g.e_act,
            g.kH,
            g.kW));
    }
    return *plan;
}

void fullk_layout_adjust(Layout& layout, uint32_t nkb) {
    if (nkb == 1) {  // TILE output: a single whole-K block never spills
        layout[cbid::MATMUL_PARTIALS] = {layout.at(cbid::MATMUL_PARTIALS).first, 1};
    }
}

Pl fullk_plan(const SolveCtx& c, const Pl& plan, const Fmt& fm) {
    const ConvGeometry& g = c.g;
    if (!tfw_applies(g, plan.regime) || plan.bk >= g.K_band_tiles) {
        return plan;
    }
    if (plan.win_sparse || plan.win_chunk != 0) {
        return plan;
    }
    if (!fm.fp32_dest) {
        return plan;
    }
    const auto [taps, chunk] = k_split(g, g.K_band_tiles);
    const uint32_t nkb = (cdiv(g.num_taps, taps) * cdiv(g.tap_tiles, chunk)) + c.has_bias;
    const uint32_t nnb = cdiv(g.N_band_tiles, plan.bn);
    uint32_t depth = plan.depth;
    if (!plan.mcast && g.num_bands == 1 && nnb == 1) {
        depth = nkb;
    } else if (!plan.mcast) {
        depth = WEIGHT_DEPTH;
    }
    const uint32_t bk = taps * chunk;
    Pl cand = plan;
    cand.taps = taps;
    cand.chunk = chunk;
    cand.bk = bk;
    cand.depth = depth;
    cand.l1 = l1_total(g, plan.regime, plan.bh, plan.bw, plan.bn, bk, c.has_bias, fm, depth);
    Layout base = cb_layout(g, plan.regime, plan.bh, plan.bw, plan.bn, plan.bk, c.has_bias, fm, plan.depth);
    const uint32_t win_depth = tfw_window_cbs(g, plan, base, c.budget).depth;
    Layout layout = cb_layout(g, plan.regime, plan.bh, plan.bw, plan.bn, bk, c.has_bias, fm, depth);
    tfw_window_cbs(g, plan, layout, c.budget, win_depth);
    fullk_layout_adjust(layout, nkb);
    if (layout_bytes(layout) > c.budget) {
        return plan;
    }
    return cand;
}

uint32_t rs_a_pages(const ConvGeometry& g, const Pl& plan, uint32_t has_bias) {
    return (plan.rows * cdiv(plan.bw, TILE) * g.kW * g.tap_tiles) + (has_bias * g.tap_tiles);
}

void rs_layout_adjust(const ConvGeometry& g, Layout& layout, uint32_t a_pages, uint32_t bn, uint32_t has_bias) {
    layout[cbid::IM2COL_TILES] = {layout.at(cbid::IM2COL_TILES).first, a_pages};
    layout[cbid::WEIGHT_TILES] = {layout.at(cbid::WEIGHT_TILES).first, (g.K_band_tiles + has_bias) * bn};
    layout[cbid::MATMUL_PARTIALS] = {layout.at(cbid::MATMUL_PARTIALS).first, 1};
}

bool rowstream_carved_out(const SolveCtx& c, const Pl& kblocked) {
    const ConvGeometry& g = c.g;
    const uint64_t units = static_cast<uint64_t>(g.N) * cdiv(g.H_out, kblocked.bh) * cdiv(g.W_out, kblocked.bw);
    const bool shares_panels = kblocked.bh > 1 && (g.kH - 1) * g.d_h >= g.s_h;
    if (!shares_panels && units <= c.num_cores) {
        return true;
    }
    const uint32_t nnb = cdiv(g.N_band_tiles, kblocked.bn);
    const uint32_t nkb = plan_nkb(g, kblocked, c.has_bias);
    const uint64_t upc = tt::div_up(units * g.num_bands * nnb, c.num_cores);
    return weight_resident(g, nnb, nkb, kblocked.depth, kblocked.mcast) && upc >= 3;
}

struct Rs {
    Pl plan;
    uint32_t a_pages;
};

std::optional<Rs> rowstream_plan(const SolveCtx& c, const Pl& plan, const Pl& kblocked, const Fmt& fm) {
    const ConvGeometry& g = c.g;
    if (fm.sfpu || !tfw_applies(g, plan.regime) || !fm.fp32_dest || g.num_bands != 1) {
        return std::nullopt;
    }
    if (plan.win_sparse || plan.win_chunk != 0) {
        return std::nullopt;
    }
    if (rowstream_carved_out(c, kblocked)) {
        return std::nullopt;
    }
    const uint32_t k = g.K_band_tiles;
    const uint32_t bn = g.N_band_tiles;
    Pl cand = plan;
    cand.bn = bn;
    cand.bm = block_m(plan.bh, plan.bw);
    cand.taps = g.num_taps;
    cand.chunk = g.tap_tiles;
    cand.bk = k;
    cand.mcast = false;
    cand.depth = 1;
    cand.n_grouped = false;
    cand.nchw_k = 2;
    cand.fill_ring_cap = std::nullopt;
    Layout layout = cb_layout(g, cand.regime, cand.bh, cand.bw, bn, k, c.has_bias, fm, 1);
    cand.l1 = layout_bytes(layout);
    const uint32_t a_pages = rs_a_pages(g, cand, c.has_bias);
    rs_layout_adjust(g, layout, a_pages, bn, c.has_bias);
    tfw_window_cbs(g, cand, layout, c.budget);
    if (layout_bytes(layout) > c.budget) {
        return std::nullopt;
    }
    return Rs{cand, a_pages};
}

struct Wp {
    uint32_t bn, bk, depth;
    bool wl;
};

std::optional<Wp> weight_pipeline(const SolveCtx& c, const Pl& plan, bool has_rs, const Fmt& fm) {
    const ConvGeometry& g = c.g;
    if (!plan.mcast || has_rs || plan.win_sparse || plan.win_chunk != 0) {
        return std::nullopt;
    }
    uint32_t bn = plan.bn, bk = plan.bk;
    const uint64_t m_blocks =
        static_cast<uint64_t>(g.N) * cdiv(g.H_out, plan.bh) * cdiv(g.W_out, plan.bw) * g.num_bands;
    const uint32_t nnb = cdiv(g.N_band_tiles, plan.bn);
    const uint32_t nkb = plan_nkb(g, plan, c.has_bias);
    if (nnb != 1 || m_blocks * nnb > c.num_cores || c.has_bias != 0) {
        return Wp{bn, bk, plan.depth, false};
    }
    if (nkb == 1 && static_cast<uint64_t>(bk) * bn * fm.t_w >= WP_MIN_CHUNKED_BYTES) {
        if (bn / WP_TARGET_STEPS >= WP_MIN_N_CHUNK) {
            bn = bn / WP_TARGET_STEPS;
        } else if (bn >= 2 * WP_MIN_N_CHUNK) {
            bn = WP_MIN_N_CHUNK;
        } else {
            bk = cdiv(g.K_band_tiles, WP_TARGET_STEPS);
        }
    }
    const auto [taps, chunk] = k_split(g, bk);
    const uint32_t steps = cdiv(g.N_band_tiles, bn) * cdiv(g.num_taps, taps) * cdiv(g.tap_tiles, chunk);
    const uint32_t depth = std::max(steps, plan.depth);
    const uint64_t l1 = l1_total(g, plan.regime, plan.bh, plan.bw, bn, taps * chunk, c.has_bias, fm, depth);
    if (l1 > c.budget) {
        return Wp{plan.bn, plan.bk, plan.depth, false};
    }
    return Wp{bn, taps * chunk, depth, true};
}

uint32_t ngroup_stagger(uint32_t grid_x) {
    uint32_t k = WEIGHT_MCAST_N_GROUP_STAGGER;
    while (k != 0 && std::gcd(k, grid_x) != 1) {
        ++k;
    }
    return k;
}

ConvPlan solve(const ConvPlanInputs& in) {
    const ConvGeometry g = conv_geometry(
        in.nchw ? std::array<uint32_t, 4>{in.x_shape[0], in.x_shape[2], in.x_shape[3], in.x_shape[1]} : in.x_shape,
        in.out_channels,
        in.kernel_size,
        in.stride,
        in.padding,
        in.dilation,
        in.groups,
        in.dtype,
        in.l1_alignment,
        in.nchw);
    const uint32_t has_bias = in.has_bias ? 1 : 0;
    // _sfpu_applies: the exact float32 SFPU matmul is the NCHW entry's mode only.
    const bool sfpu = in.nchw && in.fp32_sfpu && in.dtype == DataType::FLOAT32;
    Fmt fm{
        .t_act = in.t_act,
        .t_w = in.t_w,
        .t_p = in.t_p,
        .t_out = in.t_out,
        .t_in = in.t_in,
        .fp32_dest = in.fp32_dest_acc_en,
        .in_ct_block = in_ct_block_of(g),
        .fill_ring_cap = sfpu ? std::optional<uint32_t>(SFPU_FILL_RING_MAX_BYTES) : std::nullopt,
        .sfpu = sfpu,
    };
    const uint32_t grid_x = in.grid_x;
    const uint32_t num_cores = in.grid_x * in.grid_y;
    const SolveCtx ctx{g, num_cores, in.budget_bytes, has_bias, sfpu ? SFPU_MAC_COST : PLAN_FIDELITY_PHASES};
    Forced forced;
    if (in.nchw && in.win_fallback == WinFallback::SPARSE) {
        forced = std::pair<bool, uint32_t>{true, 0};
    } else if (in.nchw && in.win_fallback == WinFallback::CHUNK) {
        forced = std::pair<bool, uint32_t>{false, in.win_fallback_chunk};
    }

    struct Solved {
        Pl p, kb;
        std::optional<Rs> rs;
    };
    auto solve_grid = [&](uint32_t gx) {
        const Pl p = select_plan(ctx, fm, gx, forced);
        const Fmt pfm = plan_formats(fm, p);
        const Pl kb = debug_force().fullk == 0 ? p : fullk_plan(ctx, p, pfm);  // DEBUG (local only): fullk=0
        auto rs = debug_force().rs == 0 ? std::nullopt : rowstream_plan(ctx, p, kb, pfm);  // DEBUG (local only)
        return Solved{p, kb, rs};
    };
    Solved s = solve_grid(grid_x);
    if (s.rs.has_value() && s.p.n_grouped) {
        s = solve_grid(0);
    }
    Pl plan = s.rs.has_value() ? s.rs->plan : s.kb;
    const bool rs = s.rs.has_value();
    fm = plan_formats(fm, plan);
    const auto wp = weight_pipeline(ctx, plan, rs, fm);
    bool wp_wl = false;
    if (wp.has_value()) {
        wp_wl = wp->wl;
        const auto [taps, chunk] = k_split(g, wp->bk);
        plan.taps = taps;
        plan.chunk = chunk;
        plan.bk = taps * chunk;
        plan.bn = wp->bn;
        plan.depth = wp->depth;
        plan.l1 = l1_total(g, plan.regime, plan.bh, plan.bw, wp->bn, taps * chunk, has_bias, fm, wp->depth);
    }

    ConvPlan out{};
    out.g = g;
    out.block_h_out = plan.bh;
    out.block_w_out = plan.bw;
    out.block_m_tiles = plan.bm;
    out.block_n_tiles = plan.bn;
    out.block_k_tiles = plan.bk;
    out.k_block_taps = plan.taps;
    out.k_block_chunk_tiles = plan.chunk;
    out.cache_rows = plan.rows;
    out.cache_cols = plan.cols;
    out.weight_depth = plan.depth;
    out.weight_mcast = plan.mcast;
    out.rowstream = rs;
    out.sfpu = sfpu;
    out.win_chunk = plan.win_chunk;
    out.tile_direct = plan.regime == Regime::TILES;
    out.win_d_h = win_d_h(g, plan.bh, plan.win_sparse);
    out.win_slot = win_slot(g, fm);

    out.num_h_blks = cdiv(g.H_out, plan.bh);
    out.num_w_blks = cdiv(g.W_out, plan.bw);
    const uint32_t num_m_blocks = g.N * out.num_h_blks * out.num_w_blks;
    out.num_n_blocks = cdiv(g.N_band_tiles, plan.bn);
    out.num_units = num_m_blocks * g.num_bands * out.num_n_blocks;
    out.num_tap_groups = cdiv(g.num_taps, plan.taps);
    out.chunks_per_tap = cdiv(g.tap_tiles, plan.chunk);
    out.num_k_blocks = (out.num_tap_groups * out.chunks_per_tap) + has_bias;
    std::tie(out.out_subblock_h, out.out_subblock_w) = subblock(plan.bm, plan.bn, fm.fp32_dest);
    if (rs) {
        out.num_k_blocks = 1;  // bias folded into the whole-K weight slot / A block
        std::tie(out.out_subblock_h, out.out_subblock_w) = subblock(1, plan.bn, fm.fp32_dest);
    }
    const uint32_t nnb = out.num_n_blocks;
    const uint32_t nkb = out.num_k_blocks;

    // Work assignment.
    out.n_grouped = plan.mcast && plan.n_grouped;
    out.group_rows = out.n_grouped ? n_group_rows(g, nnb, num_cores, grid_x) : 0;
    TT_FATAL(!out.n_grouped || out.group_rows > 0, "aten_conv2d: n-grouped plan without a feasible group geometry");
    out.unit_stride = out.n_grouped ? nnb : 1;
    const uint32_t nb_align = (plan.mcast && nnb > 1 && !out.n_grouped) ? nnb : 1;
    CoreCoord work_grid{in.grid_x, in.grid_y};
    const uint32_t n_groups = out.num_units / nb_align;
    if (plan.mcast && !out.n_grouped && n_groups < num_cores && n_groups % in.grid_x != 0) {
        for (uint32_t gx = std::min(in.grid_x, n_groups); gx > 0; --gx) {
            if (n_groups % gx == 0 && n_groups / gx <= in.grid_y) {
                work_grid = CoreCoord{gx, n_groups / gx};
                break;
            }
        }
    }
    if (out.n_grouped) {
        const uint32_t group_cores = out.group_rows * in.grid_x;
        const uint32_t m_groups = out.num_units / nnb;
        out.all_cores = CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{in.grid_x - 1, (nnb * out.group_rows) - 1}));
        for (uint32_t nbk = 0; nbk < nnb; ++nbk) {
            uint32_t start = 0;
            for (uint32_t i = 0; i < group_cores; ++i) {
                const uint32_t count = (m_groups / group_cores) + (i < m_groups % group_cores ? 1 : 0);
                out.assignment.push_back(
                    {CoreCoord{i % in.grid_x, (nbk * out.group_rows) + (i / in.grid_x)}, (start * nnb) + nbk, count});
                start += count;
            }
            TT_FATAL(start == m_groups, "aten_conv2d: the n-group split lost units");
        }
    } else {
        const auto [n_cores, all_cores, group_1, group_2, units_1, units_2] =
            tt::tt_metal::split_work_to_cores(work_grid, n_groups, /*row_wise=*/true);
        out.all_cores = all_cores;
        uint32_t start = 0;
        for (const auto& [group, per_core] : {std::pair{group_1, units_1}, std::pair{group_2, units_2}}) {
            if (per_core == 0) {
                continue;
            }
            for (const CoreCoord& core : tt::tt_metal::corerange_to_cores(group, std::nullopt, /*row_wise=*/true)) {
                out.assignment.push_back({core, start * nb_align, per_core * nb_align});
                start += per_core;
            }
        }
        TT_FATAL(start * nb_align == out.num_units, "aten_conv2d: the work split lost units");
    }
    out.mcast_units = 0;
    for (const auto& a : out.assignment) {
        out.mcast_units = std::max(out.mcast_units, a.num_units);
    }
    const uint64_t bk_w_bytes = static_cast<uint64_t>(plan.bk) * plan.bn * fm.t_w;
    TT_FATAL(
        !plan.mcast || nb_align > 1 || out.n_grouped ||
            weight_mcast_applies(g, out.num_units, nnb, num_cores, out.mcast_units * nkb * bk_w_bytes),
        "aten_conv2d: a multicast plan the multicast does not apply to");

    // CB layout.
    Layout layout = cb_layout(g, plan.regime, plan.bh, plan.bw, plan.bn, plan.bk, has_bias, fm, plan.depth);
    TT_FATAL(layout_bytes(layout) == plan.l1, "aten_conv2d: the CB layout differs from the solved footprint");
    out.tfw = tfw_applies(g, plan.regime);
    TT_FATAL(out.tfw || !sfpu, "aten_conv2d: the SFPU path reads A from the tilize_from_window window");
    out.a_bf8 = false;  // bfloat8_b input only, which the ATen entry never takes
    if (out.tfw) {
        fullk_layout_adjust(layout, nkb);
    }
    if (rs) {
        out.rs_a_pages = s.rs->a_pages;
        rs_layout_adjust(g, layout, s.rs->a_pages, plan.bn, has_bias);
    } else {
        out.rs_a_pages = 1;
    }
    out.tfw_window_depth = 1;
    out.uiw = false;
    out.win_pitch = plan.cols;
    out.win_origin = 0;
    if (out.tfw) {
        const TfwWindow win = tfw_window_cbs(g, plan, layout, in.budget_bytes);
        out.tfw_window_depth = win.depth;
        out.uiw = win.uiw;
        out.win_pitch = win.pitch;
        out.win_origin = win.origin;
    }
    out.uiw_progressive = out.n_grouped && out.uiw && g.W % TILE == 0 && g.kH > 1 && plan.win_chunk == 0;
    TT_FATAL(
        !(plan.win_sparse || plan.win_chunk != 0) || (out.uiw && out.tfw && !sfpu && !rs),
        "aten_conv2d: a window fallback plan off the untilize_into_window path");
    const auto [out_page, out_pages] = layout.at(cbid::OUTPUT_ROWS);
    const uint32_t unit_tiles = plan.bm * plan.bn;
    if (unit_tiles > out_pages &&
        layout_bytes(layout) + (static_cast<uint64_t>(unit_tiles - out_pages) * out_page) <= in.budget_bytes) {
        layout[cbid::OUTPUT_ROWS] = {out_page, unit_tiles};
    }
    // l1_alias: the NCHW entry's phase CBs only (the NHWC entry has none).
    out.alias_off.fill(::aten_conv2d::ALIAS_NONE);
    if (g.nchw) {
        out.alias_off = alias_offsets(layout);
    }
    out.phase_alias = false;
    uint64_t aliased = 0;
    for (size_t i = 0; i < PHASE_ARENA_CBS.size(); ++i) {
        if (out.alias_off[i] != ::aten_conv2d::ALIAS_NONE) {
            out.phase_alias = true;
            aliased += static_cast<uint64_t>(layout.at(PHASE_ARENA_CBS[i]).first) * ALIAS_RING_PAGES[i];
        }
    }
    const auto [w_page, w_pages] = layout.at(cbid::WEIGHT_TILES);
    TT_FATAL(
        aliased <= static_cast<uint64_t>(w_page) * w_pages, "aten_conv2d: aliased phase CBs exceed cb_weight_tiles");

    // Flags of the named compile-time args.
    std::tie(out.nchw_k_in, out.nchw_k_out) = nchw_ks(g, static_cast<uint32_t>(out.assignment.size()));
    TT_FATAL(
        std::max(out.nchw_k_in, out.nchw_k_out) <= fm.nchw_k,
        "aten_conv2d: the phase scratch is sized for a smaller unit height");
    out.weight_resident = weight_resident(g, nnb, nkb, plan.depth, plan.mcast);
    const bool single_tile_weight = static_cast<uint64_t>(nkb) * plan.bk * plan.bn == 1;
    out.weight_bcast = out.weight_resident && out.assignment.size() >= 2 && !single_tile_weight;
    // Shared window fill: an n-grouped TILE-input window plan. First-fill split: the NHWC entry's per-step weight
    // multicast on a TILE-input window (never on the NCHW entry), where no fill is shared.
    out.fill_share = out.n_grouped && plan.regime == Regime::WINDOW && nnb > 1;
    // DEBUG (local only): ATEN_CONV_FILL_SPLIT_ANY=1 also splits the first fill on plans without the weight multicast.
    static const bool split_any = std::getenv("ATEN_CONV_FILL_SPLIT_ANY") != nullptr &&
                                  std::string(std::getenv("ATEN_CONV_FILL_SPLIT_ANY")) == "1";
    out.fill_split = !g.nchw && (plan.mcast || split_any) && plan.regime == Regime::WINDOW && !out.fill_share;
    out.weight_wl = plan.mcast && wp_wl && has_bias == 0 && out.mcast_units * nkb <= plan.depth;
    out.fill_before_weight = out.tfw && plan.depth == 1;
    out.zero_im2col_ring = g.W_out % TILE != 0;
    out.in_ct_block = fm.in_ct_block;
    out.fill_batch = fill_batch(fm);
    out.fill_tiles_ring = fill_tiles_ring(fm, plan.rows, plan.cols);
    out.fill_rows_ring = fill_rows_ring(fm);
    out.row_pitch = cdiv(plan.bw, TILE) * TILE;
    out.weight_mcast_stagger = out.n_grouped ? ngroup_stagger(in.grid_x) : 0;

    for (const auto& [id, pn] : layout) {
        TT_FATAL(id < out.cbs.size(), "aten_conv2d: CB id {} outside the layout", id);
        out.cbs[id] = CbSize{pn.first, pn.second};
    }
    // The token CBs the descriptor builder appended after the layout.
    if (out.weight_wl) {
        out.cbs[cbid::WL_TOKEN] = CbSize{TOKEN_PAGE_BYTES, WL_TOKEN_PAGES};
    }
    if (out.uiw_progressive) {
        out.cbs[cbid::WINDOW_STAGE] = CbSize{TOKEN_PAGE_BYTES, WINDOW_STAGE_PAGES};
    }

    // Multicast geometry.
    out.mcast_groups = out.n_grouped ? nnb : 1;
    out.mcast_rotate = out.n_grouped;

    // Scratch (NCHW entry): xs (N, H, W, C_in) then ys (N, H_out, W_out, C_out), ys starting on bank 0. The NHWC entry
    // reads and writes the caller's tensors.
    if (!g.nchw) {
        out.xs_tiles = out.ys_tiles = out.ys_offset_bytes = out.scratch_tiles = 0;
        return out;
    }
    out.xs_tiles = g.N * g.H * cdiv(g.W, TILE) * cdiv(g.C_in, TILE);
    out.ys_tiles = g.N * g.H_out * cdiv(g.W_out, TILE) * cdiv(g.C_out, TILE);
    const uint32_t ys_page = static_cast<uint32_t>(tt::round_up(out.xs_tiles, in.num_banks));
    out.ys_offset_bytes = (ys_page / in.num_banks) * in.t_in;
    out.scratch_tiles = ys_page + out.ys_tiles;
    return out;
}

}  // namespace impl

ConvGeometry conv_geometry(
    const std::array<uint32_t, 4>& nhwc_shape,
    uint32_t out_channels,
    const std::array<uint32_t, 2>& kernel_size,
    const std::array<uint32_t, 2>& stride,
    const std::array<uint32_t, 2>& padding,
    const std::array<uint32_t, 2>& dilation,
    uint32_t groups,
    tt::tt_metal::DataType dtype,
    uint32_t l1_alignment) {
    return conv_geometry(
        nhwc_shape,
        out_channels,
        kernel_size,
        stride,
        {padding[0], padding[0], padding[1], padding[1]},
        dilation,
        groups,
        dtype,
        l1_alignment,
        /*nchw=*/true);
}

ConvGeometry conv_geometry(
    const std::array<uint32_t, 4>& nhwc_shape,
    uint32_t out_channels,
    const std::array<uint32_t, 2>& kernel_size,
    const std::array<uint32_t, 2>& stride,
    const std::array<uint32_t, 4>& padding,
    const std::array<uint32_t, 2>& dilation,
    uint32_t groups,
    tt::tt_metal::DataType dtype,
    uint32_t l1_alignment,
    bool nchw) {
    using impl::TILE;
    ConvGeometry g{};
    g.nchw = nchw;
    g.N = nhwc_shape[0];
    g.H = nhwc_shape[1];
    g.W = nhwc_shape[2];
    g.C_in = nhwc_shape[3];
    g.C_out = out_channels;
    g.kH = kernel_size[0];
    g.kW = kernel_size[1];
    g.s_h = stride[0];
    g.s_w = stride[1];
    g.pt = padding[0];
    g.pb = padding[1];
    g.pl = padding[2];
    g.pr = padding[3];
    g.d_h = dilation[0];
    g.d_w = dilation[1];
    g.G = groups;
    TT_FATAL(
        std::min({g.kH, g.kW, g.s_h, g.s_w, g.d_h, g.d_w, g.G}) >= 1,
        "conv2d_nhwc: kernel/stride/dilation/groups must be >= 1 and padding >= 0");
    TT_FATAL(
        g.C_in % g.G == 0 && g.C_out % g.G == 0,
        "conv2d_nhwc: C_in={} and C_out={} must be divisible by groups={}",
        g.C_in,
        g.C_out,
        g.G);
    const int64_t h_span = static_cast<int64_t>(g.H) + g.pt + g.pb - (static_cast<int64_t>(g.d_h) * (g.kH - 1)) - 1;
    const int64_t w_span = static_cast<int64_t>(g.W) + g.pl + g.pr - (static_cast<int64_t>(g.d_w) * (g.kW - 1)) - 1;
    TT_FATAL(h_span >= 0 && w_span >= 0, "conv2d_nhwc: empty output");
    g.H_out = static_cast<uint32_t>(h_span / g.s_h) + 1;
    g.W_out = static_cast<uint32_t>(w_span / g.s_w) + 1;
    g.e_act = impl::elem_bytes(dtype, "activation");
    g.gather_align = l1_alignment;  // TILE input: the untilized rows are an L1 source
    g.Cin_g = g.C_in / g.G;
    g.Cout_g = g.C_out / g.G;
    g.groups_per_band = g.G == 1 ? 1 : std::min(g.G, TILE / std::gcd(g.Cout_g, TILE));
    g.num_bands = impl::cdiv(g.G, g.groups_per_band);
    g.band_cin = g.groups_per_band * g.Cin_g;
    g.band_cout = g.groups_per_band * g.Cout_g;
    g.lead.resize(g.num_bands);
    uint32_t max_lead = 0;
    for (uint32_t b = 0; b < g.num_bands; ++b) {
        const uint64_t bytes = static_cast<uint64_t>(b) * g.band_cin * g.e_act;
        g.lead[b] = static_cast<uint32_t>((bytes % g.gather_align) / g.e_act);
        max_lead = std::max(max_lead, g.lead[b]);
    }
    g.tap_stride = impl::cdiv(max_lead + g.band_cin, TILE) * TILE;
    g.tap_tiles = g.tap_stride / TILE;
    g.num_taps = g.kH * g.kW;
    g.K_band_tiles = g.num_taps * g.tap_tiles;
    g.N_band_tiles = impl::cdiv(g.band_cout, TILE);
    return g;
}

ConvGeometry weight_geometry(
    uint32_t out_channels,
    uint32_t in_channels_per_group,
    const std::array<uint32_t, 2>& kernel_size,
    uint32_t groups,
    tt::tt_metal::DataType dtype,
    uint32_t l1_alignment) {
    return conv_geometry(
        {1, kernel_size[0], kernel_size[1], in_channels_per_group * groups},
        out_channels,
        kernel_size,
        {1, 1},
        {0, 0},
        {1, 1},
        groups,
        dtype,
        l1_alignment);
}

std::array<uint32_t, 4> prepared_weight_shape(const ConvGeometry& g) {
    return {
        1, 1, g.num_bands * g.K_band_tiles * tt::constants::TILE_HEIGHT, g.N_band_tiles * tt::constants::TILE_WIDTH};
}

const ConvPlan& solve_conv_plan(const ConvPlanInputs& in) {
    static ttsl::Indestructible<std::map<ConvPlanInputs, ConvPlan>> cache;
    static std::mutex mutex;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        const auto it = cache.get().find(in);
        if (it != cache.get().end()) {
            return it->second;
        }
    }
    ConvPlan plan = impl::solve(in);
    if (std::getenv("ATEN_CONV_PLAN_LOG") != nullptr) {  // DEBUG (local only)
        const auto& g = plan.g;
        fmt::print(
            stderr,
            "ATEN_CONV_PLAN N{} {}x{} C{}->{} k{}x{} s{} d{} p{} -> {}x{} | tiles={} bh={} bw={} bm={} bn={} bk={} "
            "taps={} chunk={} kblocks={} units={} cores={} wmcast={} ngroup={} rowstream={} wdepth={} wresident={} "
            "wbcast={} tfw={} uiw={} cache={}x{} nblk={} sub={}x{} mcast_units={} fill_split={} fill_share={}\n",
            g.N, g.H, g.W, g.C_in, g.C_out, g.kH, g.kW, g.s_h, g.d_h, g.pt, g.H_out, g.W_out, plan.tile_direct,
            plan.block_h_out, plan.block_w_out, plan.block_m_tiles, plan.block_n_tiles, plan.block_k_tiles,
            plan.k_block_taps, plan.k_block_chunk_tiles, plan.num_k_blocks, plan.num_units, plan.assignment.size(),
            plan.weight_mcast, plan.n_grouped, plan.rowstream, plan.weight_depth, plan.weight_resident,
            plan.weight_bcast, plan.tfw, plan.uiw, plan.cache_rows, plan.cache_cols, plan.num_n_blocks,
            plan.out_subblock_h, plan.out_subblock_w, plan.mcast_units, plan.fill_split, plan.fill_share);
    }
    const std::lock_guard<std::mutex> lock(mutex);
    return cache.get().try_emplace(in, std::move(plan)).first->second;
}

PreparePlan solve_prepare_plan(
    const AtenConv2dPrepareWeightParams& attrs,
    bool src_2d,
    tt::tt_metal::DataType dtype,
    uint32_t tile_bytes,
    uint32_t l1_alignment) {
    using impl::cdiv;
    using impl::TILE;
    PreparePlan p{};
    p.g = weight_geometry(
        attrs.out_channels, attrs.in_channels_per_group, attrs.kernel_size, attrs.groups, dtype, l1_alignment);
    const ConvGeometry& g = p.g;
    const uint32_t kh = attrs.kernel_size[0];
    const uint32_t kw = attrs.kernel_size[1];
    p.src_2d = src_2d;
    p.elem_bytes = impl::elem_bytes(dtype, "weight");
    p.tile_bytes = tile_bytes;
    p.tap_batch = std::max(1u, std::min(g.num_taps, impl::PREP_OUT_BYTES / tile_bytes));
    p.src_kt = 1;
    p.rect_tiles = 1;
    p.src_kht = 1;
    p.src_kwt = 1;
    p.compact_plane = 0;
    p.corner_bytes = 0;
    uint64_t stage = 0;
    if (src_2d) {
        const uint32_t span = std::min(TILE, g.Cin_g) - 1;  // ci_hi - ci_lo inside one 32-position slot chunk
        const uint32_t n_kt = (((span * g.num_taps) + p.tap_batch - 1 + (TILE - 1)) / TILE) + 1;
        p.src_kt = cdiv(static_cast<uint64_t>(g.Cin_g) * g.num_taps, TILE);
        p.rect_tiles = 2 * n_kt;
        stage = static_cast<uint64_t>(p.rect_tiles) * tile_bytes;
        p.plane_bytes = 0;
        p.q_batch = TILE;
    } else {
        p.src_kht = cdiv(kh, TILE);
        p.src_kwt = cdiv(kw, TILE);
        const bool compact = kh <= impl::PREP_COMPACT_MAX && kw <= impl::PREP_COMPACT_MAX;
        p.corner_bytes = kh * tt::constants::FACE_WIDTH * p.elem_bytes;
        p.plane_bytes = compact ? cdiv(p.corner_bytes, impl::PREP_CORNER_ALIGN) * impl::PREP_CORNER_ALIGN
                                : p.src_kht * p.src_kwt * tile_bytes;
        p.q_batch = std::max(1u, std::min(TILE, impl::PREP_STAGE_BYTES / (TILE * p.plane_bytes)));
        p.compact_plane = compact ? 1 : 0;
        stage = static_cast<uint64_t>(p.q_batch) * TILE * p.plane_bytes;
    }
    const uint32_t budget = impl::l1_budget();
    const uint64_t need = stage + (static_cast<uint64_t>(p.tap_batch) * tile_bytes);
    if (need > budget) {
        throw UnsupportedAxisValue(fmt::format(
            "aten_conv2d_prepare_weight: kernel ({}, {}) too large for the on-device preparation ({} B of staging > {} "
            "B)",
            kh,
            kw,
            need,
            budget));
    }
    p.stage_bytes = static_cast<uint32_t>(stage);
    p.num_units = g.num_bands * g.N_band_tiles * g.tap_tiles;
    return p;
}

}  // namespace ttnn::operations::aten_conv2d::planner
