// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/base_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>

#include "aten_conv2d_device_operation_types.hpp"

// The host planner of aten_conv2d: the C++ translation of conv2d_nhwc.conv_geometry, aten_conv2d_device.
// weight_geometry / _prepare_plan and conv2d_nhwc_program_descriptor's solve (select_plan, _fullk_plan,
// _rowstream_plan, _weight_pipeline, the unit assignment, _cb_layout with l1_alias, the tfw window, every flag that
// feeds a named compile-time arg) for the core's two native entries: the NCHW entry (aten_conv2d: NCHW x converted
// into an NHWC TILE scratch, nchw = true) and the NHWC entry (aten_conv2d_nhwc: the caller's NHWC TILE tensors,
// nchw = false; the window regime, or the tile-direct regime for pointwise convs). Integers in, integers out; no
// tensor, no device.
namespace ttnn::operations::aten_conv2d::planner {

// Knobs of the Python descriptor builder that both the solve (CB layout, cost model, L1 budget) and the program
// factory / device operation (named compile-time args, token CBs, plan inputs) read: one copy each.
inline constexpr uint32_t NCHW_IN_PAGES = 32;       // phase A / C input ring, pages (nchw_in_ring)
inline constexpr uint32_t NCHW_RING_TILES = 32;     // phase A / C output ring, tiles (nchw_out_ring)
inline constexpr uint32_t NCHW_RM_PAGES = 32;       // phase row-major block, pages (nchw_rm_pages)
inline constexpr uint32_t NCHW_G_TILES = 8;         // phase A tilize -> transpose, tiles (nchw_g_tiles)
inline constexpr uint32_t TOKEN_PAGE_BYTES = 16;    // 16-byte token pages (unit indices, go / wl / stage tokens)
inline constexpr uint32_t WL_TOKEN_PAGES = 32;      // cb_wl_token pages
inline constexpr uint32_t WINDOW_STAGE_PAGES = 2;   // cb_window_stage pages
inline constexpr uint32_t SFPU_MAX_Q = 4;           // SFPU matmul: output tiles per DEST pass (sfpu_max_q)
inline constexpr double L1_BUDGET_FRACTION = 0.85;  // share of the unreserved worker L1 a plan may take

// conv2d_nhwc.ConvGeometry of a TILE-input entry (tiled = true, sharded = false, gather_align = L1 alignment): the
// NCHW entry (nchw = true) or the NHWC entry (nchw = false).
struct ConvGeometry {
    uint32_t N, H, W, C_in, C_out;
    uint32_t kH, kW, s_h, s_w;
    uint32_t pt, pb, pl, pr;
    uint32_t d_h, d_w, G;
    uint32_t H_out, W_out;
    uint32_t e_act, gather_align;
    uint32_t Cin_g, Cout_g, groups_per_band, num_bands, band_cin, band_cout;
    std::vector<uint32_t> lead;  // per band
    uint32_t tap_stride, tap_tiles, num_taps, K_band_tiles, N_band_tiles;
    bool nchw = true;  // ConvGeometry.nchw: the NCHW entry's layout (phase CBs, its window geometry)
};

// conv_geometry(...) with nchw=True; e_act from dtype (float32 4, bfloat16 2). Validity was checked by the entry.
ConvGeometry conv_geometry(
    const std::array<uint32_t, 4>& nhwc_shape,
    uint32_t out_channels,
    const std::array<uint32_t, 2>& kernel_size,
    const std::array<uint32_t, 2>& stride,
    const std::array<uint32_t, 2>& padding,  // symmetric (pt = pb, pl = pr)
    const std::array<uint32_t, 2>& dilation,
    uint32_t groups,
    tt::tt_metal::DataType dtype,
    uint32_t l1_alignment);

// conv_geometry(...) of either entry, with the padding as (top, bottom, left, right).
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
    bool nchw);

// aten_conv2d_device.weight_geometry: the 1x1-output geometry the prepared layout depends on.
ConvGeometry weight_geometry(
    uint32_t out_channels,
    uint32_t in_channels_per_group,
    const std::array<uint32_t, 2>& kernel_size,
    uint32_t groups,
    tt::tt_metal::DataType dtype,
    uint32_t l1_alignment);

// [1, 1, num_bands * K_band_tiles * 32, N_band_tiles * 32].
std::array<uint32_t, 4> prepared_weight_shape(const ConvGeometry& g);

// Everything the convolution's solve reads. Device values come from the device once per call of the solve:
// grid = compute_with_storage_grid_size(), num_banks = dram_grid_size().x * .y,
// budget = uint32_t(hal::get_max_worker_l1_unreserved_size() * 0.85) (computed in double, truncated).
struct ConvPlanInputs {
    std::array<uint32_t, 4> x_shape;  // the input's shape: (N, C, H, W) on the NCHW entry, (N, H, W, C) on the NHWC one
    bool nchw;                        // the entry: aten_conv2d (NCHW) or aten_conv2d_nhwc (NHWC)
    uint32_t out_channels;
    std::array<uint32_t, 2> kernel_size, stride;
    std::array<uint32_t, 4> padding;  // top, bottom, left, right
    std::array<uint32_t, 2> dilation;
    uint32_t groups;
    tt::tt_metal::DataType dtype;  // x's (= weight's = output's)
    bool has_bias;
    bool fp32_sfpu;  // FP32_SFPU_ENV (the NCHW entry only)
    WinFallback win_fallback;
    uint32_t win_fallback_chunk;
    uint32_t grid_x, grid_y, num_banks, budget_bytes, l1_alignment;
    // Tile sizes (tt::tt_metal::tile_size): window / weight / partials / output / input, all from dtype.
    uint32_t t_act, t_w, t_p, t_out, t_in;
    tt::tt_metal::MathFidelity math_fidelity;  // HiFi2 bfloat16, HiFi4 float32
    bool fp32_dest_acc_en;                     // always true (default_compute_kernel_config)
    auto operator<=>(const ConvPlanInputs&) const = default;
};

// One core's unit range (the Python's `assignment`), in assignment order.
struct CoreUnits {
    tt::tt_metal::CoreCoord core;
    uint32_t first_unit;
    uint32_t num_units;
};

// One circular buffer of the layout: page size and page count (0 pages: aliased into WEIGHT_TILES or absent).
struct CbSize {
    uint32_t page_size = 0;
    uint32_t num_pages = 0;
};

// The solved convolution plan: every value create_descriptor emits, so the factory only builds the descriptor.
struct ConvPlan {
    ConvGeometry g;
    // Python Plan (after fullk / rowstream / weight pipeline)
    uint32_t block_h_out, block_w_out, block_m_tiles, block_n_tiles, block_k_tiles;
    uint32_t k_block_taps, k_block_chunk_tiles, cache_rows, cache_cols, weight_depth;
    bool weight_mcast, n_grouped, rowstream, sfpu;
    uint32_t win_chunk;
    bool tile_direct;  // the regime: "tiles" (the NHWC entry's pointwise convs: input tiles straight into A), else
                       // "window"
    uint32_t win_d_h, win_slot;
    // derived
    uint32_t num_h_blks, num_w_blks, num_n_blocks, num_units, num_tap_groups, chunks_per_tap, num_k_blocks;
    uint32_t out_subblock_h, out_subblock_w, unit_stride, mcast_units, group_rows;
    uint32_t in_ct_block, fill_batch, fill_tiles_ring, fill_rows_ring, row_pitch, rs_a_pages;
    uint32_t nchw_k_in, nchw_k_out, weight_mcast_stagger;
    bool tfw, uiw, uiw_progressive, a_bf8, weight_resident, weight_bcast, weight_wl, fill_split, fill_share;
    bool fill_before_weight, zero_im2col_ring;
    uint32_t tfw_window_depth, win_pitch, win_origin;
    // CB layout by id (cb:: of kernels/aten_conv2d_args.hpp), its data-format roles and the l1_alias offsets
    std::array<CbSize, 32> cbs{};
    std::array<uint32_t, 4> alias_off{};  // PHASE_IN, PHASE_OUT, PHASE_RM, PHASE_G (ALIAS_NONE when not aliased)
    bool phase_alias;
    // work assignment and the multicast geometry
    std::vector<CoreUnits> assignment;
    tt::tt_metal::CoreRangeSet all_cores;  // merged rectangles
    uint32_t mcast_groups;                 // receiver groups (n-grouped: num_n_blocks)
    bool mcast_rotate;                     // rotating injector (n-grouped) vs explicit fixed injectors
    // scratch (NCHW entry; 0 on the NHWC entry): xs pages / ys byte offset inside the scratch tensor, its total pages
    // (one tile per page)
    uint32_t xs_tiles, ys_tiles, ys_offset_bytes, scratch_tiles;
};

// The solve, memoized on its inputs: returns a reference into a process-lifetime cache. Throws SupportRefusal when no
// window fits L1 (the Python's SupportRefusal from the plan solve).
const ConvPlan& solve_conv_plan(const ConvPlanInputs& in);

// aten_conv2d_device._prepare_plan: the preparation kernel's sizes.
struct PreparePlan {
    ConvGeometry g;
    bool src_2d;
    uint32_t elem_bytes, tile_bytes;
    uint32_t tap_batch, src_kt, rect_tiles, src_kht, src_kwt, compact_plane, corner_bytes, plane_bytes, q_batch;
    uint32_t stage_bytes;  // cb STAGE total size
    uint32_t num_units;    // num_bands * N_band_tiles * tap_tiles
};

// Throws UnsupportedAxisValue when the staging exceeds 85 % of hal::get_max_worker_l1_unreserved_size().
PreparePlan solve_prepare_plan(
    const AtenConv2dPrepareWeightParams& attrs,
    bool src_2d,
    tt::tt_metal::DataType dtype,
    uint32_t tile_bytes,
    uint32_t l1_alignment);

}  // namespace ttnn::operations::aten_conv2d::planner
