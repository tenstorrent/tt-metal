// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The host planner of aten_conv2d: the Python conv2d_nhwc.conv_geometry, the extent solve of
// conv2d_nhwc_program_descriptor (select_plan and its fallbacks, _fullk_plan, _rowstream_plan, _weight_pipeline), the
// unit assignment and the CB layout of create_program_descriptor, restricted to the NCHW entry (TILE DRAM-interleaved
// activation, TILE output, zeros padding, no ReLU, fp32 DEST), and aten_conv2d_device._prepare_plan.
//
// Every knob of the Python module that the NCHW entry only ever runs at one value is that value here; the arithmetic is
// the Python's, in the same order (costs in double, integer division where the Python floors).

#include "aten_conv2d_planner.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/math.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>
#include <tt-metalium/work_split.hpp>

#include "aten_conv2d_device_operation_types.hpp"
#include "kernels/aten_conv2d_args.hpp"

namespace ttnn::operations::aten_conv2d::detail {

namespace {
namespace conv_planner {

namespace cbid = ::aten_conv2d_args::cb;
using CbLayout = std::array<CbSize, cbid::COUNT>;
using tt::tt_metal::DataType;

constexpr uint32_t TILE = tt::constants::TILE_WIDTH;

// Buffer depths and ring sizes (conv2d_nhwc_program_descriptor.py, unchanged).
constexpr uint32_t kWeightDepth = 2;                     // per-core weight reads; shallowest multicast depth
constexpr std::array<uint32_t, 2> kMcastDepths{2, 3};    // multicast weight depths the solve tries
constexpr uint32_t kOutputRowsDepth = 2;                 // cb_output_rows groups
constexpr uint32_t kWindowCacheDepth = 1;                // window pages the solve budgets
constexpr uint32_t kTfwWindowDepth = 2;                  // tilize_from_window pages when two fit
constexpr uint32_t kFillBatchTiles = 16;                 // TILE-input fill hand-off, tiles
constexpr uint32_t kFillRingBatches = 2;                 // cb_input_rows batches
constexpr uint32_t kFillTilesRingMaxBytes = 256 * 1024;  // cb_input_tiles cap
constexpr uint32_t kLeanFillRingBytes = 0;               // n-grouped / SFPU / lean plans: one fill batch
constexpr uint32_t kNchwWholeTileMinUnitsPerCore = 4;    // whole-tile conversion units per core
constexpr uint32_t kNchwInPages = 32;                    // cb_phase_in
constexpr uint32_t kNchwRingTiles = 32;                  // cb_phase_out
constexpr uint32_t kNchwRmPages = 32;                    // cb_phase_rm
constexpr uint32_t kNchwGTiles = 8;                      // cb_phase_g
constexpr uint32_t kNchwPollBytes = 64;                  // cb_phase_scratch: the grid-barrier poll words
constexpr uint32_t kNchwTokenPages = 8;                  // cb_phase_tok_c / _w
constexpr uint32_t kTokenPageBytes = 16;                 // one token page (tokens, the go token)
constexpr uint32_t kWlTokenPages = 32;                   // cb_wl_token
constexpr uint32_t kWindowStagePages = 2;                // cb_window_stage
constexpr uint32_t kBiasStageBytesPerTile = 128;         // bias row 0 staged per tile: faces 0 / 1 at 64 B congruence
constexpr uint32_t kFp32DestTiles = 4;                   // half-sync float32 DEST: the subblock limit
constexpr uint64_t kMcastPartialMaxStreamBytes = 8ULL * 1024 * 1024;
constexpr uint64_t kMcastMinResidentWeightBytes = 64ULL * 1024;
constexpr uint32_t kNgroupMaxWholeNBm = 1;
constexpr uint32_t kNgroupStagger = 2;
constexpr uint32_t kWindowStagingTargetBytes = 16 * 1024;
constexpr uint32_t kWindowStagingMaxRun = 8;
constexpr uint32_t kWpTargetSteps = 4;
constexpr uint64_t kWpMinChunkedBytes = 256ULL * 1024;
constexpr uint32_t kWpMinNChunk = 8;

// Extent-solve cost model (relative units: one LoFi 32x32x32 tile-matmul).
constexpr double kTilizeCost = 2.0;
constexpr double kSpillCost = 1.0;
constexpr double kFp32SpillFactor = 2.0;
constexpr double kUntilizeCost = 1.0;
constexpr double kDramBytesPerUnit = 4096.0;
constexpr double kUnitOverheadCost = 200.0;
constexpr double kMcastStepCost = 50.0;
constexpr double kMcastStepLatency = 160.0;
constexpr double kMcastBytesPerUnit = 280.0;
constexpr double kMcastShallowStall = 100.0;
constexpr double kNgroupMcastShallowStall = 0.0;
constexpr double kOutTailBytesPerUnit = 2048.0;
constexpr double kChunkFillCost = 0.0;
constexpr uint32_t kPlanFidelityPhases = 4;  // the solve prices the matmul at HiFi4 (PLAN_MATH_FIDELITY)
constexpr uint32_t kSfpuMacCost = 256;
constexpr uint32_t kSfpuMaxQ = 4;

constexpr std::array<uint32_t, 4> kPhaseArenaCbs{cbid::PHASE_IN, cbid::PHASE_OUT, cbid::PHASE_RM, cbid::PHASE_G};
constexpr std::array<uint32_t, 4> kAliasRingPages{kNchwInPages, kNchwRingTiles, kNchwRmPages, kNchwGTiles};

// Formats: the per-call tile sizes and the plan's L1 profile (the NCHW entry is TILE in / out, fp32 DEST).
struct Formats {
    uint32_t t_act = 0, t_w = 0, t_p = 0, t_out = 0, t_in = 0;
    uint32_t in_ct_block = 1;
    bool sfpu = false;
    uint32_t nchw_k = 2;
    std::optional<uint32_t> fill_ring_cap;
    bool win_sparse = false;
    uint32_t win_chunk = 0;
};

struct SolvedPlan {
    uint32_t bh = 1, bw = 1, bm = 1, bn = 1, taps = 1, chunk = 1, bk = 1, cache_rows = 1, cache_cols = 1;
    uint64_t l1 = 0;
    bool mcast = false;
    uint32_t depth = kWeightDepth;
    bool n_grouped = false;
    uint32_t nchw_k = 2;
    std::optional<uint32_t> fill_ring_cap;
    bool win_sparse = false;
    uint32_t win_chunk = 0;
    double cost = 0.0;
};

struct RsPlan {
    SolvedPlan plan;
    uint32_t a_pages = 0;
};

struct TfwWindow {
    uint32_t depth = 1;
    bool uiw = false;
    uint32_t pitch = 0, origin = 0;
};

int64_t floor_div(int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

uint32_t act_elem_bytes(DataType dtype) {
    switch (dtype) {
        case DataType::FLOAT32: return 4;
        case DataType::BFLOAT16:
        case DataType::BFLOAT8_B:
        case DataType::BFLOAT4_B: return 2;  // block-float windows are untilized to bfloat16
        default: throw UnsupportedAxisValue(fmt::format("conv2d_nhwc: activation dtype {} not supported", dtype));
    }
}

DataType window_dtype(DataType dtype) {
    return (dtype == DataType::BFLOAT8_B || dtype == DataType::BFLOAT4_B) ? DataType::BFLOAT16 : dtype;
}

uint64_t layout_bytes(const CbLayout& l) {
    uint64_t total = 0;
    for (const auto& e : l) {
        total += static_cast<uint64_t>(e.page_bytes) * e.num_pages;
    }
    return total;
}

std::pair<uint32_t, uint32_t> subblock(uint32_t bm, uint32_t bn) {
    uint32_t best_h = 1, best_w = 1;
    for (uint32_t h = 1; h <= kFp32DestTiles; ++h) {
        for (uint32_t w = 1; w <= kFp32DestTiles; ++w) {
            if (h * w > kFp32DestTiles || bm % h != 0 || bn % w != 0) {
                continue;
            }
            if (h * w > best_h * best_w || (h * w == best_h * best_w && w > best_w)) {
                best_h = h;
                best_w = w;
            }
        }
    }
    return {best_h, best_w};
}

uint32_t nchw_halves(uint64_t n_units_whole, uint32_t num_cores) {
    return n_units_whole >= static_cast<uint64_t>(kNchwWholeTileMinUnitsPerCore) * num_cores ? 2 : 1;
}

std::pair<uint32_t, uint32_t> nchw_ks(const ConvGeometry& g, uint32_t num_cores) {
    const uint64_t in_units =
        static_cast<uint64_t>(g.N) * tt::div_up(g.H, TILE) * tt::div_up(g.W, TILE) * tt::div_up(g.C_in, TILE);
    const uint64_t out_units =
        static_cast<uint64_t>(g.N) * tt::div_up(g.H_out, TILE) * tt::div_up(g.W_out, TILE) * tt::div_up(g.C_out, TILE);
    return {nchw_halves(in_units, num_cores), nchw_halves(out_units, num_cores)};
}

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

uint32_t win_d_h_of(const ConvGeometry& g, uint32_t bh, bool sparse) {
    return sparse ? std::min(g.d_h, ((bh - 1) * g.s_h) + 1) : g.d_h;
}

uint32_t win_slot_of(const ConvGeometry& g, const Formats& fm) {
    return fm.win_chunk != 0 ? fm.win_chunk * TILE : g.tap_stride;
}

uint32_t block_m_of(uint32_t bh, uint32_t bw) { return bh * tt::div_up(bw, TILE); }  // TILE output: row-pitch map

std::pair<uint32_t, uint32_t> cache_extent(const ConvGeometry& g, uint32_t bh, uint32_t bw, bool sparse = false) {
    const uint32_t rows = ((bh - 1) * g.s_h) + ((g.kH - 1) * win_d_h_of(g, bh, sparse)) + 1;
    const uint32_t cols = ((bw - 1) * g.s_w) + ((g.kW - 1) * g.d_w) + 1;
    return {rows, cols};
}

// The window regime's spatial shape for a target block_m.
std::pair<uint32_t, uint32_t> spatial_shape(const ConvGeometry& g, uint32_t block_m, bool sparse) {
    const uint32_t px = TILE * block_m;
    std::vector<uint32_t> cands;
    if (g.W_out <= px) {
        cands.push_back(g.W_out);
    }
    for (uint32_t c = 1; TILE * c < g.W_out && c <= block_m; ++c) {
        cands.push_back(TILE * c);
    }
    if (cands.empty()) {
        cands.push_back(std::min(g.W_out, TILE));
    }
    bool have = false;
    double best_ratio = 0.0;
    int64_t best_neg = 0;
    uint32_t best_bh = 1, best_bw = 1;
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

uint32_t fill_batch_of(const Formats& fm) { return std::max(1u, kFillBatchTiles / fm.in_ct_block); }

uint32_t fill_rows_ring_of(const Formats& fm) { return kFillRingBatches * fill_batch_of(fm); }

uint32_t fill_tiles_ring_of(const Formats& fm, uint32_t cache_rows, uint32_t cache_cols) {
    const uint32_t whole = cache_rows * (tt::div_up(cache_cols - 1, TILE) + 1);
    const uint32_t ring_cap = fm.fill_ring_cap.value_or(kFillTilesRingMaxBytes);
    const uint32_t cap = std::max(1u, ring_cap / (fm.in_ct_block * fm.t_in));
    return std::max(fill_batch_of(fm), std::min(whole, cap));
}

// Window slots an untilized channel x pixel tile writes outside its window row, (left, right), max over w-blocks.
std::pair<uint32_t, uint32_t> nchw_spill(const ConvGeometry& g, uint32_t bw) {
    int64_t left = 0, right = 0;
    const int64_t tile = TILE;
    const uint32_t num_w_blks = tt::div_up(g.W_out, bw);
    for (uint32_t w_blk = 0; w_blk < num_w_blks; ++w_blk) {
        const int64_t w0 = static_cast<int64_t>(w_blk) * bw;
        const int64_t valid_w = std::min<int64_t>(g.W_out - w0, bw);
        const int64_t iw_base = (w0 * g.s_w) - g.pl;
        const int64_t need = ((valid_w - 1) * g.s_w) + (static_cast<int64_t>(g.kW - 1) * g.d_w) + 1;
        const int64_t c_a = std::max<int64_t>(0, -iw_base);
        const int64_t c_b = std::min<int64_t>(need, std::max<int64_t>(0, g.W - iw_base));
        if (c_a >= c_b) {
            continue;
        }
        const int64_t wt_lo = floor_div(iw_base + c_a, tile);
        const int64_t wt_hi = floor_div(iw_base + c_b - 1, tile);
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
    return has_bias *
           ((tt::div_up(g.C_out, TILE) * kBiasStageBytesPerTile) + (g.num_bands * g.N_band_tiles * TILE * g.e_act));
}

// l1_alias: the phase CBs that fit cb_weight_tiles' bytes become (page, 0), plus the go token.
void alias_phase(CbLayout& l) {
    const uint64_t arena = static_cast<uint64_t>(l[cbid::WEIGHT_TILES].page_bytes) * l[cbid::WEIGHT_TILES].num_pages;
    uint64_t used = 0;
    bool any_alias = false;
    for (const uint32_t cb : kPhaseArenaCbs) {
        CbSize& e = l[cb];
        const uint64_t bytes = static_cast<uint64_t>(e.page_bytes) * e.num_pages;
        if (e.num_pages != 0 && used + bytes <= arena) {
            used += bytes;
            e.num_pages = 0;
            any_alias = true;
        }
    }
    if (any_alias) {
        l[cbid::PHASE_GO] = {kTokenPageBytes, 1};
    }
}

std::array<uint32_t, 4> alias_offsets(const CbLayout& l) {
    std::array<uint32_t, 4> out{};
    out.fill(::aten_conv2d_args::ALIAS_NONE);
    uint32_t off = 0;
    for (size_t i = 0; i < kPhaseArenaCbs.size(); ++i) {
        const CbSize& e = l[kPhaseArenaCbs[i]];
        if (e.num_pages == 0) {
            out[i] = off;
            off += e.page_bytes * kAliasRingPages[i];
        }
    }
    return out;
}

// The single source of every CB's (page, pages) on the NCHW entry (the core's TILE-input window path in its final
// form, the bias row tail and the conversion phases' CBs, the phase CBs aliased).
CbLayout cb_layout(
    const ConvGeometry& g,
    uint32_t bh,
    uint32_t bw,
    uint32_t block_n,
    uint32_t block_k,
    uint32_t has_bias,
    const Formats& fm,
    uint32_t weight_depth) {
    const auto [taps, chunk] = k_split(g, block_k, fm.win_chunk);
    const uint32_t bk = taps * chunk;
    const uint32_t bm = block_m_of(bh, bw);
    const uint32_t slot = win_slot_of(g, fm) * g.e_act;
    const uint32_t out_group = subblock(bm, block_n).first;
    const auto [rows, cols] = cache_extent(g, bh, bw, fm.win_sparse);
    const bool uiw = g.num_bands == 1 && fm.in_ct_block * TILE == win_slot_of(g, fm);
    uint32_t pitch = cols, origin = 0;
    if (uiw) {
        std::tie(pitch, origin) = nchw_window_geom(g, bw, cols);
    }
    CbLayout l{};
    l[cbid::FILL_CONSTANTS] = {slot + (has_bias * chunk * fm.t_act) + nchw_bias_bytes(g, has_bias), 1};
    l[cbid::IM2COL_TILES] = {fm.t_act, fm.sfpu ? 1 : bm * bk};
    l[cbid::WEIGHT_TILES] = {fm.t_w, weight_depth * bk * block_n};
    l[cbid::MATMUL_PARTIALS] = {fm.t_p, bm * block_n};
    l[cbid::OUTPUT_ROWS] = {fm.t_out, kOutputRowsDepth * out_group * block_n};
    l[cbid::WINDOW_CACHE] = {((rows * pitch) + origin) * slot, kWindowCacheDepth};
    l[cbid::INPUT_TILES] = {fm.t_in, fill_tiles_ring_of(fm, rows, cols) * fm.in_ct_block};
    l[cbid::INPUT_ROWS] = {fm.t_act, uiw ? 1 : fill_rows_ring_of(fm) * fm.in_ct_block};
    l[cbid::PHASE_SCRATCH] = {kNchwPollBytes, 1};
    l[cbid::PHASE_IN] = {fm.t_in, kNchwInPages};
    l[cbid::PHASE_OUT] = {fm.t_in, kNchwRingTiles};
    l[cbid::PHASE_RM] = {fm.t_in, kNchwRmPages};
    l[cbid::PHASE_G] = {fm.t_in, kNchwGTiles};
    l[cbid::PHASE_TOK_C] = {kTokenPageBytes, kNchwTokenPages};
    l[cbid::PHASE_TOK_W] = {kTokenPageBytes, kNchwTokenPages};
    alias_phase(l);
    return l;
}

uint64_t l1_total(
    const ConvGeometry& g,
    uint32_t bh,
    uint32_t bw,
    uint32_t block_n,
    uint32_t block_k,
    uint32_t has_bias,
    const Formats& fm,
    uint32_t weight_depth) {
    return layout_bytes(cb_layout(g, bh, bw, block_n, block_k, has_bias, fm, weight_depth));
}

bool uiw_applies(const ConvGeometry& g, uint32_t win_chunk) {
    const uint32_t in_ct = win_chunk != 0 ? win_chunk : in_ct_block_of(g);
    return g.num_bands == 1 && in_ct * TILE == (win_chunk != 0 ? win_chunk * TILE : g.tap_stride);
}

// tilize_from_window's CBs, in place on a layout (whole-window pages; untilize_into_window's one-page token).
TfwWindow tfw_window_cbs(
    const ConvGeometry& g,
    const SolvedPlan& plan,
    CbLayout& l,
    uint64_t budget,
    std::optional<uint32_t> depth = std::nullopt) {
    l[cbid::IM2COL_ROWS] = {};
    TfwWindow w;
    w.uiw = uiw_applies(g, plan.win_chunk);
    w.pitch = plan.cache_cols;
    w.origin = 0;
    if (w.uiw) {
        std::tie(w.pitch, w.origin) = nchw_window_geom(g, plan.bw, plan.cache_cols);
    }
    const uint32_t window_bytes = ((plan.cache_rows * w.pitch) + w.origin) *
                                  (plan.win_chunk != 0 ? plan.win_chunk * TILE : g.tap_stride) * g.e_act;
    if (w.uiw) {
        l[cbid::INPUT_ROWS].num_pages = 1;
    }
    const CbSize& win = l[cbid::WINDOW_CACHE];
    const uint64_t rest = layout_bytes(l) - (static_cast<uint64_t>(win.page_bytes) * win.num_pages);
    w.depth = depth.has_value()
                  ? *depth
                  : (rest + (static_cast<uint64_t>(kTfwWindowDepth) * window_bytes) <= budget ? kTfwWindowDepth : 1);
    l[cbid::WINDOW_CACHE] = {window_bytes, w.depth};
    return w;
}

uint32_t plan_nkb(const ConvGeometry& g, const SolvedPlan& p, uint32_t has_bias) {
    return (tt::div_up(g.num_taps, p.taps) * tt::div_up(g.tap_tiles, p.chunk)) + has_bias;
}

bool weight_resident(
    const ConvGeometry& g, uint32_t num_n_blocks, uint32_t num_k_blocks, uint32_t depth, bool weight_mcast) {
    return !weight_mcast && g.num_bands == 1 && num_n_blocks == 1 && depth % num_k_blocks == 0;
}

uint64_t act_bytes(const ConvGeometry& g, uint32_t bh, uint32_t bw, uint64_t m_blocks, bool sparse) {
    const auto [rows, cols] = cache_extent(g, bh, bw, sparse);
    return m_blocks * g.num_bands * rows * cols * g.band_cin * g.e_act;
}

std::vector<uint32_t> candidates_m(uint32_t m_cap) {
    std::vector<uint32_t> out;
    uint32_t v = 1;
    while (v <= m_cap) {
        out.push_back(v);
        v = v < kFillBatchTiles ? v + 1 : static_cast<uint32_t>(v * 1.15) + 1;
    }
    if (std::find(out.begin(), out.end(), m_cap) == out.end()) {
        out.push_back(m_cap);
    }
    return out;
}

std::vector<uint32_t> candidates_k(const ConvGeometry& g, uint32_t win_chunk) {
    std::vector<uint32_t> out;
    if (win_chunk != 0) {
        for (uint32_t t = 1; t <= g.num_taps; ++t) {
            out.push_back(t * win_chunk);
        }
        return out;
    }
    std::set<uint32_t> ks{g.K_band_tiles};
    for (uint32_t t = 1; t <= g.num_taps; ++t) {
        ks.insert(t * g.tap_tiles);
    }
    uint32_t c = g.tap_tiles;
    while (c > 1) {
        c = tt::div_up(c, 2u);
        ks.insert(c);
    }
    for (const uint32_t k : ks) {
        if (k >= 1 && k <= g.K_band_tiles) {
            out.push_back(k);
        }
    }
    return out;
}

bool weight_mcast_applies(
    const ConvGeometry& g, uint64_t num_units, uint32_t num_n_blocks, uint32_t num_cores, uint64_t stream_bytes) {
    if (!(g.num_bands == 1 && num_n_blocks == 1)) {
        return false;
    }
    if (num_units >= num_cores) {
        return true;
    }
    return num_units >= 2 && stream_bytes <= kMcastPartialMaxStreamBytes;
}

uint32_t n_group_rows(const ConvGeometry& g, uint32_t num_n_blocks, uint32_t num_cores, uint32_t grid_x) {
    if (grid_x == 0 || num_n_blocks < 2 || g.num_bands != 1) {
        return 0;
    }
    return (num_cores / grid_x) / num_n_blocks;
}

double sfpu_n_cost(uint32_t block_n) {
    constexpr std::array<double, kSfpuMaxQ + 1> q_cost{0.0, 2.25, 1.31, 1.17, 1.0};
    const uint32_t full = block_n / kSfpuMaxQ;
    const uint32_t rest = block_n % kSfpuMaxQ;
    return (static_cast<double>(full * kSfpuMaxQ) * q_cost[kSfpuMaxQ]) +
           (rest != 0 ? static_cast<double>(rest) * q_cost[rest] : 0.0);
}

uint32_t ngroup_stagger(uint32_t grid_x) {
    uint32_t k = kNgroupStagger;
    while (k != 0 && std::gcd(k, grid_x) != 1) {
        ++k;
    }
    return k;
}

SolvedPlan with_resident_weights(
    const ConvGeometry& g, const SolvedPlan& plan, uint32_t has_bias, const Formats& fm, uint64_t budget) {
    const uint32_t nkb = plan_nkb(g, plan, has_bias);
    const uint32_t nnb = tt::div_up(g.N_band_tiles, plan.bn);
    if (plan.mcast || g.num_bands != 1 || nnb != 1 || weight_resident(g, nnb, nkb, plan.depth, false)) {
        return plan;
    }
    const uint32_t depth = nkb;
    const uint64_t l1 = l1_total(g, plan.bh, plan.bw, plan.bn, plan.bk, has_bias, fm, depth);
    if (l1 > budget) {
        return plan;
    }
    SolvedPlan out = plan;
    out.depth = depth;
    out.l1 = l1;
    return out;
}

bool weight_dominated(
    const ConvGeometry& g, const SolvedPlan& plan, uint32_t has_bias, const Formats& fm, uint32_t num_cores) {
    const uint64_t m_blocks = static_cast<uint64_t>(g.N) * tt::div_up(g.H_out, plan.bh) * tt::div_up(g.W_out, plan.bw);
    uint64_t units = m_blocks * g.num_bands * tt::div_up(g.N_band_tiles, plan.bn);
    const uint32_t nkb = plan_nkb(g, plan, has_bias);
    if (weight_resident(g, tt::div_up(g.N_band_tiles, plan.bn), nkb, plan.depth, false)) {
        if (static_cast<uint64_t>(nkb) * plan.bk * plan.bn * fm.t_w <= kMcastMinResidentWeightBytes) {
            return false;
        }
        units = std::min<uint64_t>(units, num_cores);
    }
    const uint64_t w_bytes = units * nkb * plan.bk * plan.bn * fm.t_w;
    const uint64_t act = act_bytes(g, plan.bh, plan.bw, m_blocks, fm.win_sparse);
    const uint64_t out_bytes =
        static_cast<uint64_t>(g.N) * g.H_out * g.W_out * g.num_bands * g.band_cout * fm.t_out / 1024;
    return w_bytes > act + out_bytes;
}

// The extent solve: the coarsest L1-feasible (block_m, block_n, block_k) by modelled cost. mcast: only plans the
// weight multicast applies to, priced with its lockstep terms; grid_x (0: none) enables the n-grouped candidates.
std::optional<SolvedPlan> solve_extents(
    const ConvGeometry& g,
    uint32_t num_cores,
    uint64_t budget,
    uint32_t has_bias,
    const Formats& fm,
    uint32_t fidelity_phases,
    bool mcast,
    uint32_t grid_x) {
    const uint32_t m_tiles_total = g.N * tt::div_up(g.H_out * g.W_out, TILE);
    const uint32_t m_cap = std::max(1u, tt::div_up(m_tiles_total * g.num_bands, num_cores));
    const auto base_vec = candidates_m(m_cap);
    const std::set<uint32_t> base_m(base_vec.begin(), base_vec.end());
    std::set<uint32_t> all_m = base_m;
    if (mcast && grid_x != 0) {
        for (const uint32_t v : candidates_m(tt::div_up(m_tiles_total, grid_x))) {
            all_m.insert(v);
        }
    }
    const uint32_t k_real = g.K_band_tiles + has_bias;
    std::set<uint32_t> bn_cands;
    for (uint32_t d = 1; d <= g.N_band_tiles; ++d) {
        bn_cands.insert(tt::div_up(g.N_band_tiles, d));
    }
    const std::vector<uint32_t> k_cands = candidates_k(g, fm.win_chunk);
    const uint32_t nwc = fm.win_chunk != 0 ? tt::div_up(g.tap_tiles, fm.win_chunk) : 1;

    struct Shape {
        uint32_t bm_target, bh, bw;
    };
    std::vector<Shape> shapes;
    for (const uint32_t bm : all_m) {
        const auto [bh, bw] = spatial_shape(g, bm, fm.win_sparse);
        shapes.push_back({bm, bh, bw});
    }

    struct Best {
        double cost;
        int64_t neg;
        uint32_t depth, bh, bw, bn, bk;
        bool grouped;
        Formats fm;
    };
    auto search = [&](const std::vector<Shape>& cand_shapes) -> std::optional<Best> {
        std::optional<Best> best;
        for (const Shape& s : cand_shapes) {
            const uint32_t bm = block_m_of(s.bh, s.bw);
            const uint64_t m_blocks =
                static_cast<uint64_t>(g.N) * tt::div_up(g.H_out, s.bh) * tt::div_up(g.W_out, s.bw);
            for (const uint32_t bn : bn_cands) {
                const uint32_t nnb = tt::div_up(g.N_band_tiles, bn);
                const uint64_t units = m_blocks * g.num_bands * nnb;
                uint64_t upc = (units + num_cores - 1) / num_cores;
                const uint32_t group_rows = mcast ? n_group_rows(g, nnb, num_cores, grid_x) : 0;
                const uint32_t group_cores = group_rows * grid_x;
                Formats fm_c = fm;
                if (group_rows != 0) {
                    upc = (m_blocks + group_cores - 1) / group_cores;
                    const auto [k_in, k_out] = nchw_ks(g, nnb * group_cores);
                    fm_c.nchw_k = std::max(k_in, k_out);
                    fm_c.fill_ring_cap = kLeanFillRingBytes;
                } else if (!base_m.contains(s.bm_target)) {
                    continue;
                }
                const auto [sb_h, sb_w] = subblock(bm, bn);
                for (const uint32_t bk : k_cands) {
                    const std::vector<uint32_t> depths =
                        mcast ? std::vector<uint32_t>(kMcastDepths.begin(), kMcastDepths.end())
                              : std::vector<uint32_t>{kWeightDepth};
                    for (const uint32_t depth : depths) {
                        const uint64_t l1 = l1_total(g, s.bh, s.bw, bn, bk, has_bias, fm_c, depth);
                        if (l1 > budget) {
                            continue;
                        }
                        const auto [taps, chunk] = k_split(g, bk, fm.win_chunk);
                        const uint32_t bk_eff = taps * chunk;
                        const uint32_t nkb = (tt::div_up(g.num_taps, taps) * tt::div_up(g.tap_tiles, chunk)) + has_bias;
                        double mm = 0.0;
                        if (fm.sfpu) {
                            mm = static_cast<double>(bm) * sfpu_n_cost(bn) * k_real * fidelity_phases;
                        } else {
                            mm = static_cast<double>(static_cast<uint64_t>(bm) * bn * k_real * fidelity_phases) *
                                 (1.0 + (1.0 / (sb_h * sb_w)));
                        }
                        const double tz = static_cast<double>(static_cast<uint64_t>(nkb) * bm * bk_eff) * kTilizeCost;
                        const double spill = static_cast<double>(static_cast<uint64_t>(nkb - 1) * bm * bn) *
                                             kSpillCost * kFp32SpillFactor;
                        const double unt = (static_cast<double>(static_cast<uint64_t>(bm) * bn) * kUntilizeCost) +
                                           (static_cast<double>(nwc - 1) * kChunkFillCost);
                        double compute = 0.0, dram = 0.0, tail = 0.0;
                        if (mcast) {
                            if (group_rows == 0 && !weight_mcast_applies(
                                                       g,
                                                       units,
                                                       nnb,
                                                       num_cores,
                                                       upc * nkb * bk_eff * bn * static_cast<uint64_t>(fm.t_w))) {
                                continue;
                            }
                            const uint32_t groups = group_rows != 0 ? nnb : 1;
                            double step_compute = ((mm + tz + spill) / nkb) + kMcastStepCost;
                            const double shallow = group_rows != 0 ? kNgroupMcastShallowStall : kMcastShallowStall;
                            step_compute += depth <= kWeightDepth ? shallow : 0.0;
                            const double step_delivery =
                                kMcastStepLatency +
                                (static_cast<double>(static_cast<uint64_t>(bk_eff) * bn * fm.t_w) / kMcastBytesPerUnit);
                            compute = static_cast<double>(upc) *
                                      ((nkb * std::max(step_compute, step_delivery)) + unt + kUnitOverheadCost);
                            uint64_t act = act_bytes(g, s.bh, s.bw, m_blocks, fm.win_sparse);
                            act *= group_rows != 0 ? groups : (fm.win_chunk != 0 ? nnb : 1);
                            const uint64_t w_dram = groups * upc * nkb * bk_eff * bn * static_cast<uint64_t>(fm.t_w);
                            dram = static_cast<double>(act + w_dram) / kDramBytesPerUnit;
                            const uint64_t busy = group_rows != 0 ? static_cast<uint64_t>(groups) * group_cores
                                                                  : static_cast<uint64_t>(num_cores);
                            tail = static_cast<double>(busy * bm * bn * fm.t_out) / kOutTailBytesPerUnit;
                        } else {
                            compute = static_cast<double>(upc) * (mm + tz + spill + unt);
                            const uint64_t w_blocks = units * nkb;
                            dram = static_cast<double>(w_blocks * bk_eff * bn * fm.t_w) / kDramBytesPerUnit;
                        }
                        const double cost = std::max(compute, dram) + (0.25 * std::min(compute, dram)) + tail;
                        const int64_t neg = -static_cast<int64_t>(static_cast<uint64_t>(bm) * bn * bk_eff);
                        if (!best.has_value() || cost < best->cost ||
                            (cost == best->cost && (neg < best->neg || (neg == best->neg && depth < best->depth)))) {
                            best = Best{cost, neg, depth, s.bh, s.bw, bn, bk_eff, group_rows != 0, fm_c};
                        }
                    }
                }
            }
        }
        return best;
    };

    std::optional<Best> best = search(shapes);
    const uint32_t min_bw = std::min(g.W_out, TILE);
    const bool has_min_shape =
        std::any_of(shapes.begin(), shapes.end(), [&](const Shape& s) { return s.bh == 1 && s.bw == min_bw; });
    if (!best.has_value() && !has_min_shape) {
        best = search({Shape{1, 1, min_bw}});
    }
    if (!best.has_value()) {
        return std::nullopt;
    }
    SolvedPlan p;
    std::tie(p.taps, p.chunk) = k_split(g, best->bk, fm.win_chunk);
    std::tie(p.cache_rows, p.cache_cols) = cache_extent(g, best->bh, best->bw, fm.win_sparse);
    p.bh = best->bh;
    p.bw = best->bw;
    p.bm = block_m_of(best->bh, best->bw);
    p.bn = best->bn;
    p.bk = p.taps * p.chunk;
    p.l1 = l1_total(g, best->bh, best->bw, best->bn, best->bk, has_bias, best->fm, best->depth);
    p.mcast = mcast;
    p.depth = best->depth;
    p.n_grouped = best->grouped;
    p.nchw_k = best->fm.nchw_k;
    p.fill_ring_cap = best->fm.fill_ring_cap;
    p.win_sparse = fm.win_sparse;
    p.win_chunk = fm.win_chunk;
    p.cost = best->cost;
    return p;
}

std::optional<SolvedPlan> solve_with_mcast(
    const ConvGeometry& g,
    uint32_t num_cores,
    uint64_t budget,
    uint32_t has_bias,
    const Formats& fm,
    uint32_t fidelity_phases,
    uint32_t grid_x) {
    std::optional<SolvedPlan> plan = solve_extents(g, num_cores, budget, has_bias, fm, fidelity_phases, false, 0);
    if (plan.has_value()) {
        plan = with_resident_weights(g, *plan, has_bias, fm, budget);
    }
    if (plan.has_value() && !fm.sfpu && weight_dominated(g, *plan, has_bias, fm, num_cores)) {
        std::optional<SolvedPlan> mplan = solve_extents(g, num_cores, budget, has_bias, fm, fidelity_phases, true, 0);
        if (grid_x != 0 && mplan.has_value() && mplan->bm <= kNgroupMaxWholeNBm) {
            mplan = solve_extents(g, num_cores, budget, has_bias, fm, fidelity_phases, true, grid_x);
        }
        if (!mplan.has_value() && grid_x != 0) {
            mplan = solve_extents(g, num_cores, budget, has_bias, fm, fidelity_phases, true, grid_x);
        }
        if (mplan.has_value()) {
            return mplan;
        }
    }
    return plan;
}

// TT_CONV2D_NHWC_WIN_FALLBACK: nullopt (unset), or (sparse only, chunk) with chunk 0 = the best one.
std::optional<std::pair<bool, int64_t>> parse_win_fallback(const std::string& raw) {
    std::string v = raw;
    const auto not_space = [](unsigned char c) { return std::isspace(c) == 0; };
    v.erase(v.begin(), std::find_if(v.begin(), v.end(), not_space));
    v.erase(std::find_if(v.rbegin(), v.rend(), not_space).base(), v.end());
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (v.empty()) {
        return std::nullopt;
    }
    if (v == "sparse") {
        return std::pair<bool, int64_t>{true, 0};
    }
    if (v == "chunk") {
        return std::pair<bool, int64_t>{false, 0};
    }
    const std::string prefix = "chunk=";
    if (v.starts_with(prefix)) {
        const std::string num = v.substr(prefix.size());
        try {
            size_t used = 0;
            const int64_t n = std::stoll(num, &used);
            if (used == num.size()) {
                return std::pair<bool, int64_t>{false, n};
            }
        } catch (const std::exception&) {
        }
        throw std::invalid_argument(fmt::format("invalid literal for int() with base 10: '{}'", num));
    }
    throw std::invalid_argument(fmt::format("TT_CONV2D_NHWC_WIN_FALLBACK='{}': expected sparse, chunk or chunk=N", v));
}

bool win_fallback_applies(const ConvGeometry& g, const Formats& fm) { return g.num_bands == 1 && !fm.sfpu; }

std::optional<SolvedPlan> solve_dilated_fallback(
    const ConvGeometry& g,
    uint32_t num_cores,
    uint64_t budget,
    uint32_t has_bias,
    const Formats& fm,
    uint32_t fidelity_phases,
    uint32_t grid_x,
    const std::optional<std::pair<bool, int64_t>>& forced) {
    if (!win_fallback_applies(g, fm)) {
        return std::nullopt;
    }
    auto solve = [&](Formats f) {
        std::optional<SolvedPlan> p = solve_with_mcast(g, num_cores, budget, has_bias, f, fidelity_phases, grid_x);
        if (!p.has_value() && f.fill_ring_cap != kLeanFillRingBytes) {
            f.fill_ring_cap = kLeanFillRingBytes;
            p = solve_with_mcast(g, num_cores, budget, has_bias, f, fidelity_phases, grid_x);
        }
        return p;
    };
    const bool sparse_only = forced.has_value() && forced->first;
    const int64_t forced_chunk = forced.has_value() ? forced->second : 0;
    if (!forced.has_value() || sparse_only) {
        Formats f = fm;
        f.win_sparse = true;
        std::optional<SolvedPlan> plan = solve(f);
        if (plan.has_value() || sparse_only) {
            return plan;
        }
    }
    std::optional<SolvedPlan> best;
    for (uint32_t c = g.tap_tiles - 1; c >= 1; --c) {
        if (g.tap_tiles % c != 0 || (forced_chunk != 0 && static_cast<int64_t>(c) != forced_chunk)) {
            continue;
        }
        Formats f = fm;
        f.win_sparse = true;
        f.win_chunk = c;
        f.in_ct_block = c;
        std::optional<SolvedPlan> p = solve(f);
        if (p.has_value() && (!best.has_value() || p->cost < best->cost)) {
            best = p;
        }
    }
    return best;
}

SolvedPlan select_plan(
    const ConvGeometry& g,
    uint32_t num_cores,
    uint64_t budget,
    uint32_t has_bias,
    const Formats& fm,
    uint32_t fidelity_phases,
    uint32_t grid_x,
    const std::string& win_fallback) {
    const auto forced_win = parse_win_fallback(win_fallback);
    if (forced_win.has_value() && win_fallback_applies(g, fm)) {
        auto plan = solve_dilated_fallback(g, num_cores, budget, has_bias, fm, fidelity_phases, grid_x, forced_win);
        if (plan.has_value()) {
            return *plan;
        }
    }
    // TILE input: always the window regime (pixels exist only after the on-device untilize into the window).
    std::optional<SolvedPlan> plan = solve_with_mcast(g, num_cores, budget, has_bias, fm, fidelity_phases, grid_x);
    if (!plan.has_value() && fm.fill_ring_cap != kLeanFillRingBytes) {
        Formats lean = fm;
        lean.fill_ring_cap = kLeanFillRingBytes;
        plan = solve_with_mcast(g, num_cores, budget, has_bias, lean, fidelity_phases, grid_x);
    }
    if (!plan.has_value()) {
        plan = solve_dilated_fallback(g, num_cores, budget, has_bias, fm, fidelity_phases, grid_x, std::nullopt);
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

Formats plan_formats(const Formats& fm, const SolvedPlan& p) {
    Formats out = fm;
    out.nchw_k = p.nchw_k;
    out.fill_ring_cap = p.fill_ring_cap;
    out.win_sparse = p.win_sparse;
    out.win_chunk = p.win_chunk;
    out.in_ct_block = p.win_chunk != 0 ? p.win_chunk : fm.in_ct_block;
    return out;
}

// Whole K in one block when the whole-K footprint fits and the tfw window keeps its depth (fp32 DEST: always).
SolvedPlan fullk_plan(
    const ConvGeometry& g, const SolvedPlan& plan, uint32_t has_bias, const Formats& fm, uint64_t budget) {
    if (plan.bk >= g.K_band_tiles || plan.win_sparse || plan.win_chunk != 0) {
        return plan;
    }
    const auto [taps, chunk] = k_split(g, g.K_band_tiles);
    const uint32_t nkb = (tt::div_up(g.num_taps, taps) * tt::div_up(g.tap_tiles, chunk)) + has_bias;
    const uint32_t nnb = tt::div_up(g.N_band_tiles, plan.bn);
    uint32_t depth = plan.depth;
    if (!plan.mcast && g.num_bands == 1 && nnb == 1) {
        depth = nkb;  // resident: one slot per K-block
    } else if (!plan.mcast) {
        depth = kWeightDepth;
    }
    const uint32_t bk = taps * chunk;
    SolvedPlan cand = plan;
    cand.taps = taps;
    cand.chunk = chunk;
    cand.bk = bk;
    cand.depth = depth;
    cand.l1 = l1_total(g, plan.bh, plan.bw, plan.bn, bk, has_bias, fm, depth);
    CbLayout base_layout = cb_layout(g, plan.bh, plan.bw, plan.bn, plan.bk, has_bias, fm, plan.depth);
    const uint32_t win_depth = tfw_window_cbs(g, plan, base_layout, budget).depth;
    CbLayout layout = cb_layout(g, plan.bh, plan.bw, plan.bn, bk, has_bias, fm, depth);
    tfw_window_cbs(g, plan, layout, budget, win_depth);
    if (nkb == 1) {
        layout[cbid::MATMUL_PARTIALS].num_pages = 1;  // a single whole-K block with TILE output never spills
    }
    if (layout_bytes(layout) > budget) {
        return plan;
    }
    return cand;
}

bool rowstream_carved_out(const ConvGeometry& g, const SolvedPlan& kb, uint32_t has_bias, uint32_t num_cores) {
    const uint64_t units = static_cast<uint64_t>(g.N) * tt::div_up(g.H_out, kb.bh) * tt::div_up(g.W_out, kb.bw);
    const bool shares_panels = kb.bh > 1 && (g.kH - 1) * g.d_h >= g.s_h;
    if (!shares_panels && units <= num_cores) {
        return true;
    }
    const uint32_t nnb = tt::div_up(g.N_band_tiles, kb.bn);
    const uint32_t nkb = plan_nkb(g, kb, has_bias);
    const uint64_t upc = ((units * g.num_bands * nnb) + num_cores - 1) / num_cores;
    return weight_resident(g, nnb, nkb, kb.depth, kb.mcast) && upc >= 3;
}

std::optional<RsPlan> rowstream_plan(
    const ConvGeometry& g,
    const SolvedPlan& plan,
    const SolvedPlan& kblocked,
    uint32_t has_bias,
    const Formats& fm,
    uint64_t budget,
    uint32_t num_cores) {
    if (fm.sfpu || g.num_bands != 1 || plan.win_sparse || plan.win_chunk != 0) {
        return std::nullopt;
    }
    if (rowstream_carved_out(g, kblocked, has_bias, num_cores)) {
        return std::nullopt;
    }
    const uint32_t k = g.K_band_tiles;
    const uint32_t bn = g.N_band_tiles;
    SolvedPlan cand = plan;
    cand.bn = bn;
    cand.bm = block_m_of(plan.bh, plan.bw);
    cand.taps = g.num_taps;
    cand.chunk = g.tap_tiles;
    cand.bk = k;
    cand.mcast = false;
    cand.depth = 1;
    cand.n_grouped = false;
    cand.nchw_k = 2;
    cand.fill_ring_cap = std::nullopt;
    CbLayout layout = cb_layout(g, cand.bh, cand.bw, bn, k, has_bias, fm, 1);
    cand.l1 = layout_bytes(layout);
    RsPlan rs{cand, (cand.cache_rows * tt::div_up(cand.bw, TILE) * g.kW * g.tap_tiles) + (has_bias * g.tap_tiles)};
    layout[cbid::IM2COL_TILES].num_pages = rs.a_pages;
    layout[cbid::WEIGHT_TILES].num_pages = (g.K_band_tiles + has_bias) * bn;
    layout[cbid::MATMUL_PARTIALS].num_pages = 1;
    tfw_window_cbs(g, cand, layout, budget);
    if (layout_bytes(layout) > budget) {
        return std::nullopt;
    }
    return rs;
}

struct WeightPipeline {
    uint32_t bn, bk, depth;
    bool wl;
};

std::optional<WeightPipeline> weight_pipeline(
    const ConvGeometry& g,
    const SolvedPlan& plan,
    bool has_rs,
    uint32_t has_bias,
    const Formats& fm,
    uint64_t budget,
    uint32_t num_cores) {
    if (!plan.mcast || has_rs || plan.win_sparse || plan.win_chunk != 0) {
        return std::nullopt;
    }
    uint32_t bn = plan.bn, bk = plan.bk;
    const uint64_t m_blocks =
        static_cast<uint64_t>(g.N) * tt::div_up(g.H_out, plan.bh) * tt::div_up(g.W_out, plan.bw) * g.num_bands;
    const uint32_t nnb = tt::div_up(g.N_band_tiles, plan.bn);
    const uint32_t nkb = plan_nkb(g, plan, has_bias);
    if (nnb != 1 || m_blocks * nnb > num_cores || has_bias != 0) {
        return WeightPipeline{bn, bk, plan.depth, false};
    }
    if (nkb == 1 && static_cast<uint64_t>(bk) * bn * fm.t_w >= kWpMinChunkedBytes) {
        if (bn / kWpTargetSteps >= kWpMinNChunk) {
            bn = bn / kWpTargetSteps;
        } else if (bn >= 2 * kWpMinNChunk) {
            bn = kWpMinNChunk;
        } else {
            bk = tt::div_up(g.K_band_tiles, kWpTargetSteps);
        }
    }
    const auto [taps, chunk] = k_split(g, bk);
    const uint32_t steps =
        tt::div_up(g.N_band_tiles, bn) * tt::div_up(g.num_taps, taps) * tt::div_up(g.tap_tiles, chunk);
    const uint32_t depth = std::max(steps, plan.depth);
    const uint64_t l1 = l1_total(g, plan.bh, plan.bw, bn, taps * chunk, has_bias, fm, depth);
    if (l1 > budget) {
        return WeightPipeline{plan.bn, plan.bk, plan.depth, false};
    }
    return WeightPipeline{bn, taps * chunk, depth, true};
}

uint32_t staging_px_of(const ConvGeometry& g, uint32_t num_banks) {
    const uint32_t in_page = tt::div_up(g.C_in * g.e_act, g.gather_align) * g.gather_align;
    const uint32_t run =
        std::max(1u, std::min(kWindowStagingMaxRun, kWindowStagingTargetBytes / (in_page * num_banks)));
    return num_banks * run;
}

ConvPlan build_plan(const ConvPlanInputs& in) {
    TT_FATAL(in.grid_x > 0 && in.grid_y > 0, "aten_conv2d: empty worker grid");
    TT_FATAL(in.num_dram_banks > 0, "aten_conv2d: no DRAM banks");
    ConvPlan out;
    out.g = conv_geometry(
        in.nhwc_shape,
        in.out_channels,
        in.kernel_size,
        in.stride,
        {in.padding[0], in.padding[0], in.padding[1], in.padding[1]},
        in.dilation,
        in.groups,
        in.dtype,
        in.gather_align);
    const ConvGeometry& g = out.g;
    const uint32_t has_bias = in.has_bias ? 1 : 0;
    // x, the prepared weight and the output share x's dtype on the NCHW entry.
    const uint32_t t_io = tt::tt_metal::tile_size(in.dtype);
    const bool sfpu = in.fp32_sfpu && in.dtype == DataType::FLOAT32;
    Formats base_fm;
    base_fm.t_act = tt::tt_metal::tile_size(window_dtype(in.dtype));
    base_fm.t_w = t_io;
    base_fm.t_p = tt::tt_metal::tile_size(DataType::FLOAT32);  // fp32 DEST: float32 partials
    base_fm.t_out = t_io;
    base_fm.t_in = t_io;
    base_fm.in_ct_block = in_ct_block_of(g);
    base_fm.sfpu = sfpu;
    if (sfpu) {
        base_fm.fill_ring_cap = kLeanFillRingBytes;
    }
    const uint32_t num_cores_avail = in.grid_x * in.grid_y;
    const uint64_t budget = in.l1_budget;
    const uint32_t mac_cost = sfpu ? kSfpuMacCost : kPlanFidelityPhases;

    auto solve_all = [&](uint32_t grid_x) {
        const SolvedPlan p =
            select_plan(g, num_cores_avail, budget, has_bias, base_fm, mac_cost, grid_x, in.win_fallback);
        const Formats pfm = plan_formats(base_fm, p);
        const SolvedPlan kb = fullk_plan(g, p, has_bias, pfm, budget);
        std::optional<RsPlan> rs = rowstream_plan(g, p, kb, has_bias, pfm, budget, num_cores_avail);
        return std::tuple<SolvedPlan, SolvedPlan, std::optional<RsPlan>>{p, kb, rs};
    };
    auto [first, kblocked, rs] = solve_all(in.grid_x);
    if (rs.has_value() && first.n_grouped) {
        std::tie(first, kblocked, rs) = solve_all(0);
    }
    SolvedPlan plan = rs.has_value() ? rs->plan : kblocked;
    const Formats fm = plan_formats(base_fm, plan);
    const auto wp = weight_pipeline(g, plan, rs.has_value(), has_bias, fm, budget, num_cores_avail);
    bool wp_wl = false;
    if (wp.has_value()) {
        wp_wl = wp->wl;
        std::tie(plan.taps, plan.chunk) = k_split(g, wp->bk);
        plan.bk = plan.taps * plan.chunk;
        plan.bn = wp->bn;
        plan.depth = wp->depth;
        plan.l1 = l1_total(g, plan.bh, plan.bw, plan.bn, plan.bk, has_bias, fm, plan.depth);
    }

    // Derived counts.
    const uint32_t num_h_blks = tt::div_up(g.H_out, plan.bh);
    const uint32_t num_w_blks = tt::div_up(g.W_out, plan.bw);
    const uint32_t num_m_blocks = g.N * num_h_blks * num_w_blks;
    const uint32_t num_n_blocks = tt::div_up(g.N_band_tiles, plan.bn);
    const uint32_t num_units = num_m_blocks * g.num_bands * num_n_blocks;
    const uint32_t num_tap_groups = tt::div_up(g.num_taps, plan.taps);
    const uint32_t chunks_per_tap = tt::div_up(g.tap_tiles, plan.chunk);
    uint32_t num_k_blocks = (num_tap_groups * chunks_per_tap) + has_bias;
    auto [sb_h, sb_w] = subblock(plan.bm, plan.bn);
    if (rs.has_value()) {
        num_k_blocks = 1;  // bias folded into the whole-K weight slot / A block
        std::tie(sb_h, sb_w) = subblock(1, plan.bn);
    }

    // Unit assignment (n-grouped bands of grid rows, or the row-major work split, n-block aligned with the pipeline).
    const bool n_grouped = plan.mcast && plan.n_grouped;
    const uint32_t group_rows = n_grouped ? n_group_rows(g, num_n_blocks, num_cores_avail, in.grid_x) : 0;
    TT_FATAL(!n_grouped || group_rows > 0, "aten_conv2d: n-grouped plan without a feasible group geometry");
    const uint32_t unit_stride = n_grouped ? num_n_blocks : 1;
    const uint32_t nb_align = (plan.mcast && num_n_blocks > 1 && !n_grouped) ? num_n_blocks : 1;
    tt::tt_metal::CoreCoord work_grid{in.grid_x, in.grid_y};
    const uint32_t n_groups = num_units / nb_align;
    if (plan.mcast && !n_grouped && n_groups < in.grid_x * in.grid_y && n_groups % in.grid_x != 0) {
        for (uint32_t gx = std::min(in.grid_x, n_groups); gx > 0; --gx) {
            if (n_groups % gx == 0 && n_groups / gx <= in.grid_y) {
                work_grid = tt::tt_metal::CoreCoord{gx, n_groups / gx};
                break;
            }
        }
    }
    if (n_grouped) {
        const uint32_t group_cores = group_rows * in.grid_x;
        const uint32_t m_groups = num_units / num_n_blocks;
        out.all_cores = tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange(
            tt::tt_metal::CoreCoord{0, 0}, tt::tt_metal::CoreCoord{in.grid_x - 1, (num_n_blocks * group_rows) - 1}));
        for (uint32_t nbk = 0; nbk < num_n_blocks; ++nbk) {
            uint32_t start = 0;
            for (uint32_t i = 0; i < group_cores; ++i) {
                const uint32_t count = (m_groups / group_cores) + (i < m_groups % group_cores ? 1 : 0);
                const tt::tt_metal::CoreCoord core{i % in.grid_x, (nbk * group_rows) + (i / in.grid_x)};
                out.assignment.push_back({core, (start * num_n_blocks) + nbk, count});
                start += count;
            }
            TT_FATAL(start == m_groups, "aten_conv2d: n-group split covers {} of {} m-blocks", start, m_groups);
        }
    } else {
        const auto [split_cores, all_cores, group_1, group_2, per_1, per_2] =
            tt::tt_metal::split_work_to_cores(work_grid, n_groups, /*row_wise=*/true);
        out.all_cores = all_cores;
        uint32_t start = 0;
        for (const auto& [group, per_core] : {std::pair{group_1, per_1}, std::pair{group_2, per_2}}) {
            if (per_core == 0) {
                continue;
            }
            for (const auto& core : tt::tt_metal::corerange_to_cores(group, std::nullopt, /*row_wise=*/true)) {
                out.assignment.push_back({core, start * nb_align, per_core * nb_align});
                start += per_core;
            }
        }
        TT_FATAL(start * nb_align == num_units, "aten_conv2d: work split covers {} of {} units", start, num_units);
    }
    TT_FATAL(!out.assignment.empty(), "aten_conv2d: no core holds a unit");
    uint32_t mcast_units = 0;
    for (const auto& a : out.assignment) {
        mcast_units = std::max(mcast_units, a.num_units);
    }
    const uint64_t bk_w_bytes = static_cast<uint64_t>(plan.bk) * plan.bn * fm.t_w;
    TT_FATAL(
        !plan.mcast || nb_align > 1 || n_grouped ||
            weight_mcast_applies(
                g,
                num_units,
                num_n_blocks,
                num_cores_avail,
                static_cast<uint64_t>(mcast_units) * num_k_blocks * bk_w_bytes),
        "aten_conv2d: a weight-multicast plan outside the multicast's domain");

    // CBs.
    CbLayout layout = cb_layout(g, plan.bh, plan.bw, plan.bn, plan.bk, has_bias, fm, plan.depth);
    TT_FATAL(
        layout_bytes(layout) == plan.l1,
        "aten_conv2d: CB layout ({} B) differs from the solved footprint ({} B)",
        layout_bytes(layout),
        plan.l1);
    if (num_k_blocks == 1) {
        layout[cbid::MATMUL_PARTIALS].num_pages = 1;  // whole-K, TILE output: the partials CB is a placeholder
    }
    if (rs.has_value()) {
        layout[cbid::IM2COL_TILES].num_pages = rs->a_pages;
        layout[cbid::WEIGHT_TILES].num_pages = (g.K_band_tiles + has_bias) * plan.bn;
        layout[cbid::MATMUL_PARTIALS].num_pages = 1;
    }
    const TfwWindow win = tfw_window_cbs(g, plan, layout, budget);
    const bool uiw_progressive = n_grouped && win.uiw && g.W % TILE == 0 && g.kH > 1 && plan.win_chunk == 0;
    TT_FATAL(
        !(plan.win_sparse || plan.win_chunk != 0) || (win.uiw && !sfpu && !rs.has_value()),
        "aten_conv2d: a sparse / chunked window plan off the untilize_into_window path");
    const auto [out_page, out_pages] = layout[cbid::OUTPUT_ROWS];
    const uint32_t unit_out = plan.bm * plan.bn;
    if (unit_out > out_pages &&
        layout_bytes(layout) + (static_cast<uint64_t>(unit_out - out_pages) * out_page) <= budget) {
        layout[cbid::OUTPUT_ROWS].num_pages = unit_out;
    }
    const auto alias = alias_offsets(layout);
    uint64_t aliased_bytes = 0;
    bool any_alias = false;
    for (size_t i = 0; i < kPhaseArenaCbs.size(); ++i) {
        if (alias[i] != ::aten_conv2d_args::ALIAS_NONE) {
            any_alias = true;
            aliased_bytes += static_cast<uint64_t>(layout[kPhaseArenaCbs[i]].page_bytes) * kAliasRingPages[i];
        }
    }
    TT_FATAL(
        aliased_bytes <=
            static_cast<uint64_t>(layout[cbid::WEIGHT_TILES].page_bytes) * layout[cbid::WEIGHT_TILES].num_pages,
        "aten_conv2d: aliased phase CBs exceed cb_weight_tiles");

    const auto [nchw_k_in, nchw_k_out] = nchw_ks(g, static_cast<uint32_t>(out.assignment.size()));
    TT_FATAL(
        std::max(nchw_k_in, nchw_k_out) <= fm.nchw_k,
        "aten_conv2d: the phase scratch is sized for a smaller unit height");
    const bool resident = weight_resident(g, num_n_blocks, num_k_blocks, plan.depth, plan.mcast);
    const bool single_tile_weight = num_k_blocks * plan.bk * plan.bn == 1;
    const bool weight_bcast = resident && out.assignment.size() >= 2 && !single_tile_weight;
    const bool fill_share = n_grouped && num_n_blocks > 1;
    const bool weight_wl = plan.mcast && wp_wl && has_bias == 0 && mcast_units * num_k_blocks <= plan.depth;
    if (weight_wl) {
        layout[cbid::WL_TOKEN] = {kTokenPageBytes, kWlTokenPages};
    }
    if (uiw_progressive) {
        layout[cbid::WINDOW_STAGE] = {kTokenPageBytes, kWindowStagePages};
    }

    out.regime = Regime::WINDOW;
    out.block_h_out = plan.bh;
    out.block_w_out = plan.bw;
    out.block_m_tiles = plan.bm;
    out.block_n_tiles = plan.bn;
    out.k_block_taps = plan.taps;
    out.k_block_chunk_tiles = plan.chunk;
    out.block_k_tiles = plan.bk;
    out.cache_rows = plan.cache_rows;
    out.cache_cols = plan.cache_cols;
    out.weight_mcast = plan.mcast;
    out.weight_depth = plan.depth;
    out.n_grouped = n_grouped;
    out.win_sparse = plan.win_sparse;
    out.win_chunk = plan.win_chunk;
    out.rowstream = rs.has_value();
    out.rs_a_pages = rs.has_value() ? rs->a_pages : 1;
    out.sfpu = sfpu;
    out.tfw = true;
    out.uiw = win.uiw;
    out.uiw_progressive = uiw_progressive;
    out.a_bf8 = false;
    out.tfw_window_depth = win.depth;
    out.win_pitch = win.pitch;
    out.win_origin = win.origin;
    out.win_d_h = win_d_h_of(g, plan.bh, plan.win_sparse);
    out.win_slot = win_slot_of(g, fm);
    out.num_h_blks = num_h_blks;
    out.num_w_blks = num_w_blks;
    out.num_n_blocks = num_n_blocks;
    out.num_units = num_units;
    out.num_tap_groups = num_tap_groups;
    out.chunks_per_tap = chunks_per_tap;
    out.num_k_blocks = num_k_blocks;
    out.out_subblock_h = sb_h;
    out.out_subblock_w = sb_w;
    out.unit_stride = unit_stride;
    out.group_rows = group_rows;
    out.mcast_units = mcast_units;
    out.weight_mcast_stagger = n_grouped ? ngroup_stagger(in.grid_x) : 0;
    out.in_ct_block = fm.in_ct_block;
    out.fill_batch = fill_batch_of(fm);
    out.fill_tiles_ring = fill_tiles_ring_of(fm, plan.cache_rows, plan.cache_cols);
    out.fill_rows_ring = fill_rows_ring_of(fm);
    out.row_pitch = tt::div_up(plan.bw, TILE) * TILE;
    out.staging_px = staging_px_of(g, in.num_dram_banks);
    out.in_page_bytes = fm.t_in;
    out.nchw_k_in = nchw_k_in;
    out.nchw_k_out = nchw_k_out;
    out.weight_resident = resident;
    out.weight_bcast = weight_bcast;
    out.fill_split = false;  // the first-fill split never runs on the NCHW entry
    out.fill_share = fill_share;
    out.weight_wl = weight_wl;
    out.phase_alias = any_alias;
    out.alias_off_in = alias[0];
    out.alias_off_out = alias[1];
    out.alias_off_rm = alias[2];
    out.alias_off_g = alias[3];
    out.cb_layout.assign(layout.begin(), layout.end());
    if (plan.mcast) {
        out.mcast_mode = WeightMcastMode::PER_STEP;
        out.mcast_groups = n_grouped ? num_n_blocks : 1;
        out.mcast_rotating = n_grouped;  // n-groups rotate their injector; one group keeps a fixed injector
    } else if (weight_bcast) {
        out.mcast_mode = WeightMcastMode::BROADCAST;
        out.mcast_groups = 1;
        out.mcast_rotating = false;
    } else {
        out.mcast_mode = WeightMcastMode::ABSENT;
    }
    return out;
}

}  // namespace conv_planner
}  // namespace

ConvGeometry conv_geometry(
    const std::array<uint32_t, 4>& nhwc_shape,
    uint32_t out_channels,
    const std::array<uint32_t, 2>& kernel_size,
    const std::array<uint32_t, 2>& stride,
    const std::array<uint32_t, 4>& padding,
    const std::array<uint32_t, 2>& dilation,
    uint32_t groups,
    tt::tt_metal::DataType dtype,
    uint32_t gather_align) {
    using conv_planner::TILE;
    ConvGeometry g{};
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
    if (std::min({g.kH, g.kW, g.s_h, g.s_w, g.d_h, g.d_w, g.G}) < 1) {
        throw std::invalid_argument("conv2d_nhwc: kernel/stride/dilation/groups must be >= 1 and padding >= 0");
    }
    if (g.C_in % g.G != 0 || g.C_out % g.G != 0) {
        throw std::invalid_argument(
            fmt::format("conv2d_nhwc: C_in={} and C_out={} must be divisible by groups={}", g.C_in, g.C_out, g.G));
    }
    const int64_t h_out =
        conv_planner::floor_div(
            static_cast<int64_t>(g.H) + g.pt + g.pb - (static_cast<int64_t>(g.d_h) * (g.kH - 1)) - 1, g.s_h) +
        1;
    const int64_t w_out =
        conv_planner::floor_div(
            static_cast<int64_t>(g.W) + g.pl + g.pr - (static_cast<int64_t>(g.d_w) * (g.kW - 1)) - 1, g.s_w) +
        1;
    if (h_out < 1 || w_out < 1) {
        throw std::invalid_argument(fmt::format("conv2d_nhwc: empty output ({}x{})", h_out, w_out));
    }
    g.H_out = static_cast<uint32_t>(h_out);
    g.W_out = static_cast<uint32_t>(w_out);
    g.e_act = conv_planner::act_elem_bytes(dtype);
    TT_FATAL(gather_align > 0, "aten_conv2d: zero gather alignment");
    g.gather_align = gather_align;
    g.Cin_g = g.C_in / g.G;
    g.Cout_g = g.C_out / g.G;
    g.groups_per_band = g.G == 1 ? 1 : std::min(g.G, TILE / std::gcd(g.Cout_g, TILE));
    g.num_bands = tt::div_up(g.G, g.groups_per_band);
    g.band_cin = g.groups_per_band * g.Cin_g;
    g.band_cout = g.groups_per_band * g.Cout_g;
    g.lead.clear();
    uint32_t max_lead = 0;
    for (uint32_t b = 0; b < g.num_bands; ++b) {
        const uint64_t byte_off = static_cast<uint64_t>(b) * g.band_cin * g.e_act;
        const auto lead = static_cast<uint32_t>((byte_off % gather_align) / g.e_act);
        g.lead.push_back(lead);
        max_lead = std::max(max_lead, lead);
    }
    g.tap_stride = tt::div_up(max_lead + g.band_cin, TILE) * TILE;
    g.tap_tiles = g.tap_stride / TILE;
    g.num_taps = g.kH * g.kW;
    g.K_band_tiles = g.num_taps * g.tap_tiles;
    g.N_band_tiles = tt::div_up(g.band_cout, TILE);
    return g;
}

std::array<uint32_t, 4> prepared_weight_shape(const ConvGeometry& g) {
    return {
        1, 1, g.num_bands * g.K_band_tiles * tt::constants::TILE_HEIGHT, g.N_band_tiles * tt::constants::TILE_WIDTH};
}

ConvGeometry weight_geometry(
    uint32_t out_channels,
    uint32_t in_channels_per_group,
    const std::array<uint32_t, 2>& kernel_size,
    uint32_t groups,
    tt::tt_metal::DataType dtype) {
    return conv_geometry(
        {1, kernel_size[0], kernel_size[1], in_channels_per_group * groups},
        out_channels,
        kernel_size,
        {1, 1},
        {0, 0, 0, 0},
        {1, 1},
        groups,
        dtype,
        tt::tt_metal::hal::get_l1_alignment());
}

const ConvPlan& solve_conv_plan(const ConvPlanInputs& inputs) {
    static std::mutex memo_mutex;
    static std::map<ConvPlanInputs, ConvPlan> memo;
    const std::lock_guard<std::mutex> lock(memo_mutex);
    const auto it = memo.find(inputs);
    if (it != memo.end()) {
        return it->second;
    }
    return memo.emplace(inputs, conv_planner::build_plan(inputs)).first->second;
}

PrepareWeightPlan solve_prepare_weight_plan(
    const ConvGeometry& g, bool src_2d, uint32_t tile_bytes, uint32_t elem_bytes, uint32_t l1_unreserved_bytes) {
    constexpr uint32_t tile = tt::constants::TILE_WIDTH;
    constexpr uint32_t plane_align = 64;  // the DRAM-read congruence of a staged plane corner
    PrepareWeightPlan p;
    p.tap_batch = std::max(1u, std::min(g.num_taps, PREP_OUT_BYTES / tile_bytes));
    if (src_2d) {
        const uint32_t span = std::min(tile, g.Cin_g) - 1;  // ci_hi - ci_lo inside one 32-position slot chunk
        const uint32_t n_kt = (((span * g.num_taps) + p.tap_batch - 1 + tile - 1) / tile) + 1;
        p.src_kt = tt::div_up(g.Cin_g * g.num_taps, tile);
        p.rect_tiles = 2 * n_kt;
        p.stage_bytes = p.rect_tiles * tile_bytes;
        p.plane_bytes = 0;
        p.q_batch = tile;
    } else {
        const uint32_t kht = tt::div_up(g.kH, tile);
        const uint32_t kwt = tt::div_up(g.kW, tile);
        const bool compact = g.kH <= tt::constants::FACE_HEIGHT && g.kW <= tt::constants::FACE_WIDTH;
        const uint32_t corner = g.kH * tt::constants::FACE_WIDTH * elem_bytes;
        const uint32_t plane = compact ? tt::div_up(corner, plane_align) * plane_align : kht * kwt * tile_bytes;
        const uint32_t q_batch = std::max(1u, std::min(tile, PREP_STAGE_BYTES / (tile * plane)));
        p.src_kht = kht;
        p.src_kwt = kwt;
        p.compact_plane = compact ? 1 : 0;
        p.corner_bytes = corner;
        p.plane_bytes = plane;
        p.q_batch = q_batch;
        p.stage_bytes = q_batch * tile * plane;
    }
    const auto budget = static_cast<uint64_t>(static_cast<double>(l1_unreserved_bytes) * 0.85);
    const uint64_t need = static_cast<uint64_t>(p.stage_bytes) + (static_cast<uint64_t>(p.tap_batch) * tile_bytes);
    if (need > budget) {
        throw UnsupportedAxisValue(fmt::format(
            "aten_conv2d_prepare_weight: kernel ({}, {}) too large for the on-device preparation ({} B of staging > "
            "{} B)",
            g.kH,
            g.kW,
            need,
            budget));
    }
    return p;
}

}  // namespace ttnn::operations::aten_conv2d::detail
