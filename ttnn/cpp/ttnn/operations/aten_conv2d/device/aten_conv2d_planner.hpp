// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <compare>
#include <cstdint>
#include <string>
#include <vector>

#include <tt-metalium/base_types.hpp>
#include <tt-metalium/core_coord.hpp>

#include "ttnn/tensor/tensor.hpp"

// The host planner of aten_conv2d (the Python conv2d_nhwc.conv_geometry, conv2d_nhwc_program_descriptor's extent solve,
// select_plan / _fullk_plan / _rowstream_plan / _weight_pipeline, the unit assignment and _cb_layout, restricted to the
// NCHW entry: TILE DRAM-interleaved activation, TILE output, zeros padding, no ReLU; and aten_conv2d_device's
// _prepare_plan). Integers in, integers out; it reads no tensor and no device.
namespace ttnn::operations::aten_conv2d::detail {

// conv2d_nhwc.ConvGeometry (nchw = true, tiled = true, sharded = false).
struct ConvGeometry {
    uint32_t N, H, W, C_in, C_out;
    uint32_t kH, kW, s_h, s_w;
    uint32_t pt, pb, pl, pr;
    uint32_t d_h, d_w, G;
    uint32_t H_out, W_out;
    uint32_t e_act;         // 4 float32, 2 bfloat16
    uint32_t gather_align;  // tt::tt_metal::hal::get_l1_alignment() (TILE input)
    uint32_t Cin_g, Cout_g, groups_per_band, num_bands, band_cin, band_cout;
    std::vector<uint32_t> lead;  // per band
    uint32_t tap_stride, tap_tiles, num_taps, K_band_tiles, N_band_tiles;
};

// Python conv_geometry(...) with nchw=True; padding (top, bottom, left, right). Throws std::invalid_argument where the
// Python raised ValueError.
ConvGeometry conv_geometry(
    const std::array<uint32_t, 4>& nhwc_shape,
    uint32_t out_channels,
    const std::array<uint32_t, 2>& kernel_size,
    const std::array<uint32_t, 2>& stride,
    const std::array<uint32_t, 4>& padding,
    const std::array<uint32_t, 2>& dilation,
    uint32_t groups,
    tt::tt_metal::DataType dtype,
    uint32_t gather_align);

// [1, 1, num_bands * K_band_tiles * 32, N_band_tiles * 32] (aten_conv2d_device.prepared_weight_shape).
std::array<uint32_t, 4> prepared_weight_shape(const ConvGeometry& g);

// The geometry every call with this weight derives (aten_conv2d_device.weight_geometry: a 1x1-output dummy call).
ConvGeometry weight_geometry(
    uint32_t out_channels,
    uint32_t in_channels_per_group,
    const std::array<uint32_t, 2>& kernel_size,
    uint32_t groups,
    tt::tt_metal::DataType dtype);

// ---- the conv plan ---------------------------------------------------------------------------------------------

// Everything the solve reads (the memo key). Device facts come from the factory: the worker grid, the DRAM bank count
// (device->dram_grid_size() x * y), the budget int(hal::get_max_worker_l1_unreserved_size() * 0.85).
struct ConvPlanInputs {
    std::array<uint32_t, 4> nhwc_shape{};
    uint32_t out_channels = 0;
    std::array<uint32_t, 2> kernel_size{};
    std::array<uint32_t, 2> stride{};
    std::array<uint32_t, 2> padding{};
    std::array<uint32_t, 2> dilation{};
    uint32_t groups = 1;
    tt::tt_metal::DataType dtype = tt::tt_metal::DataType::BFLOAT16;
    bool has_bias = false;
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
    bool fp32_sfpu = false;
    std::string win_fallback;
    uint32_t grid_x = 0, grid_y = 0;
    uint32_t num_dram_banks = 0;
    uint32_t l1_budget = 0;
    uint32_t gather_align = 0;
    auto operator<=>(const ConvPlanInputs&) const = default;
};

enum class Regime : uint32_t { WINDOW, DIRECT, TILES };

// One core's units: local unit u is flat unit first_unit + u * unit_stride.
struct CoreAssignment {
    tt::tt_metal::CoreCoord core;
    uint32_t first_unit = 0;
    uint32_t num_units = 0;
};

// (page bytes, pages) of one circular buffer; pages == 0: not allocated (aliased into the weight CB or absent).
struct CbSize {
    uint32_t page_bytes = 0;
    uint32_t num_pages = 0;
};

// Weight multicast attach (Python ttnn.Mcast in create_program_descriptor): none, per-step multicast, or the
// resident-weight broadcast.
enum class WeightMcastMode : uint32_t { ABSENT, PER_STEP, BROADCAST };

// The solved plan and every value create_descriptor derives from it (the final plan after the fullk / rowstream /
// weight-pipeline upgrades, the unit assignment, the CB layout and the named compile-time knobs).
struct ConvPlan {
    ConvGeometry g;
    Regime regime = Regime::WINDOW;
    uint32_t block_h_out = 1, block_w_out = 1, block_m_tiles = 1, block_n_tiles = 1;
    uint32_t k_block_taps = 1, k_block_chunk_tiles = 1, block_k_tiles = 1;
    uint32_t cache_rows = 1, cache_cols = 1;
    bool weight_mcast = false;
    uint32_t weight_depth = 2;
    bool n_grouped = false;
    bool win_sparse = false;
    uint32_t win_chunk = 0;
    bool rowstream = false;
    uint32_t rs_a_pages = 1;
    bool sfpu = false;
    bool tfw = false;
    bool uiw = false;
    bool uiw_progressive = false;
    bool a_bf8 = false;
    uint32_t tfw_window_depth = 1;
    uint32_t win_pitch = 0, win_origin = 0, win_d_h = 1, win_slot = 0;
    uint32_t num_h_blks = 1, num_w_blks = 1, num_n_blocks = 1, num_units = 1;
    uint32_t num_tap_groups = 1, chunks_per_tap = 1, num_k_blocks = 1;
    uint32_t out_subblock_h = 1, out_subblock_w = 1;
    uint32_t unit_stride = 1, group_rows = 0, mcast_units = 0, weight_mcast_stagger = 0;
    uint32_t in_ct_block = 1, fill_batch = 1, fill_tiles_ring = 1, fill_rows_ring = 1;
    uint32_t row_pitch = 0, staging_px = 0, in_page_bytes = 0;
    uint32_t nchw_k_in = 2, nchw_k_out = 2;
    bool weight_resident = false, weight_bcast = false;
    bool fill_split = false, fill_share = false, weight_wl = false;
    bool phase_alias = false;
    // Byte offsets of CB_PHASE_IN / OUT / RM / G inside cb_weight_tiles (args::ALIAS_NONE: own allocation).
    uint32_t alias_off_in = 0xFFFFFFFFu, alias_off_out = 0xFFFFFFFFu, alias_off_rm = 0xFFFFFFFFu,
             alias_off_g = 0xFFFFFFFFu;
    // Indexed by CB id (kernels/aten_conv2d_args.hpp cb::*), up to cb::COUNT.
    std::vector<CbSize> cb_layout;
    tt::tt_metal::CoreRangeSet all_cores;
    std::vector<CoreAssignment> assignment;  // core order = the Python's
    WeightMcastMode mcast_mode = WeightMcastMode::ABSENT;
    uint32_t mcast_groups = 1;    // receiver groups (n-grouped: num_n_blocks)
    bool mcast_rotating = false;  // McastRotatingSenderConfig, else explicit fixed senders (each group's first core)
};

// The solve, memoized on its inputs (returns a reference into the memo: never copy it). Throws SupportRefusal when no
// window fits L1 (the Python's SupportRefusal).
const ConvPlan& solve_conv_plan(const ConvPlanInputs& inputs);

// ---- the weight preparation plan (aten_conv2d_device._prepare_plan) --------------------------------------------

struct PrepareWeightPlan {
    uint32_t tap_batch = 1, src_kt = 1, rect_tiles = 1, src_kht = 1, src_kwt = 1;
    uint32_t compact_plane = 0, corner_bytes = 0, plane_bytes = 0, q_batch = 32;
    uint32_t stage_bytes = 0;
};

// Throws UnsupportedAxisValue when the staging cannot fit (budget int(get_max_worker_l1_unreserved_size() * 0.85)).
PrepareWeightPlan solve_prepare_weight_plan(
    const ConvGeometry& g, bool src_2d, uint32_t tile_bytes, uint32_t elem_bytes, uint32_t l1_unreserved_bytes);

// The preparation program's L1 knobs.
constexpr uint32_t PREP_STAGE_BYTES = 384 * 1024;
constexpr uint32_t PREP_OUT_BYTES = 128 * 1024;

}  // namespace ttnn::operations::aten_conv2d::detail
