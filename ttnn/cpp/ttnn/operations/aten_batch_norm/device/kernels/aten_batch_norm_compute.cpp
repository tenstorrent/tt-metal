// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm compute (TRISC unpack / math / pack), regime eval_outer_stream (op_design.md),
// variant: eval, channel_dim outer, fp32 DEST.
//
// Block operations owned here (all compute is eltwise_chain; the only raw API is read_tile_value,
// which no helper replaces — op_design.md "Helpers considered and rejected"):
//   derive_save_values   — one chain over the staging tiles of a save window (cb_save_rows):
//                          float32(running_mean) and rsqrt(running_var + eps), slot layout preserved; the rsqrt runs
//                          on the staged SFPU vectors only (bn::SaveInvstdScoped, Perf 1).
//   derive_channel_table — one chain over the staging tiles of a channel window: scale = weight *
//                          rsqrt(running_var + eps), shift = bias - running_mean * scale, packed straight into the
//                          resident fp32 table CBs. Channels outer: ONE fused SFPU element over only the vectors that
//                          hold staged slots (bn::TableDeriveScoped, bn_table_scoped.hpp, Perf 1: bit-identical to
//                          the library chain it replaced, 1-2.6 us shorter on every core's prologue). Parameter
//                          presence is compile-time (has_weight / has_bias): absent weight = 1 (no multiply), absent
//                          bias = 0 (shift = -(running_mean * scale)).
//   (BatchNorm1d layouts last / second_last, regime eval_rowcol: the same kernel with x walked as 32-channel
//   blocks — see "eval_rowcol" below.)
//   affine_block         — the block's x tiles in ONE chain (bn::affine_block): CopyTile(x) -> AffineSelect ->
//                          PackTile, out = (valid ? x * scale[c] + shift[c] : 0) in one fused fp32 SFPU pass
//                          (one MAD, positional padding select; bn_sfpu_affine.hpp), rounded once at pack. The
//                          block is walked first: windows open (table rebuilt) at their first tile, each tile
//                          gets its channel's two scalars (read_tile_value once per channel change) and its mask
//                          class; then the chain runs over all of them with its inits emitted once per block.
//
// Helper deviation (Refinement 3, documented): the Phase 0 per-(channel, class)-run chain
// CopyTile(x) + MulUnary + AddUnary [+ CopyTile(mask) + Mask] is replaced by one custom SFPU chain element
// (bn::AffineSelect: raw sfpi inside the eltwise_chain, which still owns CB sync, DEST sync, init and reconfig).
// The library has no element that fuses a scalar MAD with a positional padding select, and the Mask path needs a
// second CB operand (cb_pad_masks, deleted from eval) whose CopyTile makes the chain's math-MOP setup non-uniform,
// so the chain re-inits per tile; at 56x56 / 14x14 / 7x7 every tile is its own run, so that cost was per tile.
//
// eval_rowcol (layout last / second_last): the channel axis of the walk is the 32-channel block (a tile column of
// (N, C), a tile row of (N, C, L)); a window stages one row-0 / column-0 parameter page per block, and
// derive_operand_tiles is ONE chain from those staged vectors straight to the resident operand CBs (bnv::EvalDerive,
// bn_vec_fused.hpp: rsqrt / scale / shift on the vectors, replicated over the tile in DEST — Perf 1, replacing the
// table chain + table pages + bn::ReplicateVec chain). The affine runs per run of tiles of the same block (the walk is
// column-major for last) with the block's operand tiles resident in DEST (bn::affine_tiles_run_resident, raw LLK,
// Perf 1: the chain re-unpacked both fp32 operand tiles and re-initialized per x tile).
// A window that opens mid-block first runs the block's earlier tiles against the previous window's operands.
//
// Regime eval_outer_param_mcast (param_mcast): the window is the whole parameter table, opened once at the run's
// first tile (the reader receives its rows from the injector's multicast); the rest is unchanged.
//
// Precision: fp32 DEST everywhere. A float32 cb_x_tiles / cb_param_rows / cb_save_rows is tagged UnpackToDestFp32
// by the host (all are read through CopyTile only), so fp32 data reaches the SFPU unrounded.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"
#include "channel_window.hpp"
#include "bn_compute.hpp"
#include "bn_table_scoped.hpp"
#include "bn_vec_fused.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace ckl = compute_kernel_lib;
using ckl::Dst;

namespace {

// Staging pages of one parameter, addressed by a caller-managed base (cb_param_rows is waited and
// popped around each chain by the caller: TileAddressing::Offset needs that lifecycle).
constexpr auto rows_in = ckl::input(
    bn::cb_param_rows,
    ckl::WaitPolicy::None,
    ckl::PopPolicy::None,
    ckl::InputTileMapping::Block,
    ckl::DataFormatReconfig::Enabled,
    ckl::TileAddressing::Offset);

// Staging pages of a save window (running_mean, running_var), caller-managed wait / pop as rows_in.
constexpr auto save_rows_in = ckl::input(
    bn::cb_save_rows,
    ckl::WaitPolicy::None,
    ckl::PopPolicy::None,
    ckl::InputTileMapping::Block,
    ckl::DataFormatReconfig::Enabled,
    ckl::TileAddressing::Offset);

// Pages of a table / save-value pair a window does not fill: published without being computed so the
// pair keeps its nominal table_tiles push quantum (CB ring-wrap rule); nothing ever reads them.
ALWI void publish_unfilled(DataflowBuffer& first, DataflowBuffer& second, uint32_t pages) {
    if (pages > 0) {
        first.reserve_back(pages);
        first.push_back(pages);
        second.reserve_back(pages);
        second.push_back(pages);
    }
}

}  // namespace

void kernel_main() {
    // ---- compile-time args (order mirrors aten_batch_norm_program_descriptor.py) ----
    namespace ct = ::aten_batch_norm::eval_compute_ct;
    namespace rt = ::aten_batch_norm::eval_compute_rt;
    namespace common = ::aten_batch_norm::eval_compute_common;
    constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
    constexpr uint32_t plane_tiles = get_compile_time_arg_val(ct::PLANE_TILES);
    constexpr uint32_t num_channels = get_compile_time_arg_val(ct::NUM_UNITS);
    constexpr uint32_t ht_tiles = get_compile_time_arg_val(ct::HT_TILES);
    constexpr uint32_t wt_tiles = get_compile_time_arg_val(ct::WT_TILES);
    constexpr bool has_row_pad = get_compile_time_arg_val(ct::HAS_ROW_PAD) != 0;
    constexpr bool has_col_pad = get_compile_time_arg_val(ct::HAS_COL_PAD) != 0;
    constexpr uint32_t table_tiles = get_compile_time_arg_val(ct::TABLE_TILES);
    constexpr uint32_t slot_elems = get_compile_time_arg_val(ct::SLOT_ELEMS);
    constexpr uint32_t window_channels_max = get_compile_time_arg_val(ct::WINDOW_UNITS_MAX);
    constexpr uint32_t window_param_tiles_max = get_compile_time_arg_val(ct::WINDOW_PARAM_TILES_MAX);
    constexpr uint32_t num_params = get_compile_time_arg_val(ct::NUM_PARAMS);
    constexpr uint32_t weight_slot = get_compile_time_arg_val(ct::WEIGHT_SLOT);
    constexpr uint32_t bias_slot = get_compile_time_arg_val(ct::BIAS_SLOT);
    constexpr uint32_t rmean_slot = get_compile_time_arg_val(ct::RMEAN_SLOT);
    constexpr uint32_t rvar_slot = get_compile_time_arg_val(ct::RVAR_SLOT);
    constexpr uint32_t slots_per_stage_tile = get_compile_time_arg_val(ct::SLOTS_PER_STAGE_TILE);
    constexpr bool has_weight = get_compile_time_arg_val(ct::HAS_WEIGHT) != 0;
    constexpr bool has_bias = get_compile_time_arg_val(ct::HAS_BIAS) != 0;
    constexpr uint32_t h_valid_last = get_compile_time_arg_val(ct::H_VALID_LAST);
    constexpr uint32_t w_valid_last = get_compile_time_arg_val(ct::W_VALID_LAST);
    constexpr uint32_t layout = get_compile_time_arg_val(ct::LAYOUT);             // bn::LAYOUT_*
    constexpr bool param_mcast = get_compile_time_arg_val(ct::PARAM_MCAST) != 0;  // full-table window

    constexpr uint32_t rows_pages = num_params * table_tiles;
    constexpr uint32_t save_rows_pages = bn::SAVE_ROWS_PARAMS * table_tiles;

    // ---- runtime args ----
    const uint32_t tile_start = get_arg_val<uint32_t>(rt::TILE_START);
    const uint32_t core_tiles = get_arg_val<uint32_t>(rt::CORE_TILES);
    const uint32_t save_count = get_arg_val<uint32_t>(rt::SAVE_COUNT);
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(common::EPS_BITS);

    compute_kernel_hw_startup(bn::cb_x_tiles, bn::cb_x_tiles, bn::cb_out_tiles);

    DataflowBuffer rows(bn::cb_param_rows);
    DataflowBuffer save_rows(bn::cb_save_rows);
    DataflowBuffer scale_table(bn::cb_channel_scale);
    DataflowBuffer shift_table(bn::cb_channel_shift);
    DataflowBuffer save_mean_values(bn::cb_save_mean_values);
    DataflowBuffer save_invstd_values(bn::cb_save_invstd_values);
    DataflowBuffer x_tiles(bn::cb_x_tiles);
    DataflowBuffer out_tiles(bn::cb_out_tiles);

    // ---- derive_save_values (owner cores) ----
    const uint32_t save_windows = bn::num_save_windows(save_count, window_param_tiles_max);
    for (uint32_t sw = 0; sw < save_windows; ++sw) {
        MaybeDeviceZoneScope("compute_save_derive");
        const uint32_t used =
            bn::staged_tiles(bn::save_window_pt_count(save_count, sw, window_param_tiles_max), slots_per_stage_tile);
        save_rows.wait_front(save_rows_pages);
        // float32(running_mean) as copied; rsqrt(running_var + eps) on the staged vectors only (bn_table_scoped.hpp).
        const uint32_t save_slots = 2 * bn::save_window_pt_count(save_count, sw, window_param_tiles_max);
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(used),
            ckl::CopyTile<save_rows_in, Dst::D0>{save_rows, bn::SAVE_ROWS_RMEAN * table_tiles},
            ckl::CopyTile<save_rows_in, Dst::D1>{save_rows, bn::SAVE_ROWS_RVAR * table_tiles},
            bn::SaveInvstdScoped{save_slots, slots_per_stage_tile, slot_elems, eps_bits},
            ckl::PackTile<ckl::output(bn::cb_save_mean_values), Dst::D0>{save_mean_values},
            ckl::PackTile<ckl::output(bn::cb_save_invstd_values), Dst::D1>{save_invstd_values});
        save_rows.pop_front(save_rows_pages);
        publish_unfilled(save_mean_values, save_invstd_values, table_tiles - used);
    }

    // derive_channel_table, channels outer (slot layout, n_slots = 2 * pt_count staged slots): ONE fused SFPU pass over
    // only the vectors of each staging tile that hold staged slots — scale = [w *] rsqrt(rv + eps) (D0),
    // shift = [b -] rm * scale (D1) (bn::TableDeriveScoped, bn_table_scoped.hpp). Leaves the tables waited.
    auto derive_channel_table = [&](uint32_t used, uint32_t n_slots) {
        {
            MaybeDeviceZoneScope("compute_wait_rows");
            rows.wait_front(rows_pages);
        }
        MaybeDeviceZoneScope("compute_table");
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(used),
            ckl::CopyTile<rows_in, Dst::D0>{rows, rvar_slot * table_tiles},
            ckl::Optional<has_weight, ckl::CopyTile<rows_in, Dst::D1>>{rows, weight_slot * table_tiles},
            ckl::CopyTile<rows_in, Dst::D2>{rows, rmean_slot * table_tiles},
            ckl::Optional<has_bias, ckl::CopyTile<rows_in, Dst::D3>>{rows, bias_slot * table_tiles},
            bn::TableDeriveScoped<has_weight, has_bias>{n_slots, slots_per_stage_tile, slot_elems, eps_bits},
            ckl::PackTile<ckl::output(bn::cb_channel_scale), Dst::D0>{scale_table},
            ckl::PackTile<ckl::output(bn::cb_channel_shift), Dst::D1>{shift_table});
        rows.pop_front(rows_pages);
        publish_unfilled(scale_table, shift_table, table_tiles - used);
        scale_table.wait_front(table_tiles);
        shift_table.wait_front(table_tiles);
    };

    if (core_tiles == 0) {
        return;
    }

    if constexpr (layout != bn::LAYOUT_OUTER) {
        // ---- eval_rowcol ----
        DataflowBuffer operand_scale(bn::cb_operand_scale);
        DataflowBuffer operand_shift(bn::cb_operand_shift);
        bn::TileCursor cur;
        cur.init(plane_tiles, num_channels, ht_tiles, wt_tiles, has_row_pad, has_col_pad, tile_start);
        const uint32_t p_last = (tile_start + core_tiles - 1) / plane_tiles;
        bn::ChannelWindow window{};
        bool have_window = false;
        // Tiles of the current block not yet run: operand index in the window and mask class.
        static uint32_t pending_unit[block_tiles];
        static uint32_t pending_cls[block_tiles];
        uint32_t n_pending = 0;

        // affine over the pending tiles: one resident run per run of tiles of one block (one operand tile pair,
        // resident in DEST across the run; bn::affine_tiles_run_resident), classes per tile.
        auto flush = [&]() {
            uint32_t i = 0;
            while (i < n_pending) {
                const uint32_t base = pending_unit[i];
                uint32_t run = 1;
                while (i + run < n_pending && pending_unit[i + run] == base) {
                    ++run;
                }
                bn::affine_tiles_run_resident<layout, h_valid_last, w_valid_last>(
                    x_tiles, operand_scale, operand_shift, out_tiles, run, base, pending_cls + i);
                i += run;
            }
            n_pending = 0;
        };

        const uint32_t num_blocks = (core_tiles + block_tiles - 1) / block_tiles;
        for (uint32_t b = 0; b < num_blocks; ++b) {
            MaybeDeviceZoneScope("compute_rowcol_block");
            const uint32_t block_start = b * block_tiles;
            const uint32_t n = (core_tiles - block_start) < block_tiles ? (core_tiles - block_start) : block_tiles;
            for (uint32_t i = 0; i < n; ++i) {
                if (bn::window_opens_here(cur, block_start + i == 0, have_window, window)) {
                    flush();
                    if (have_window) {
                        operand_scale.pop_front(table_tiles);
                        operand_shift.pop_front(table_tiles);
                    }
                    window = bn::open_window<layout>(cur.c, p_last - cur.p + 1, num_channels, window_channels_max);
                    have_window = true;
                    const uint32_t used = window.pt_count;
                    // derive_operand_tiles: ONE chain from the staged parameter vectors straight to the operand tiles
                    // (bnv::EvalDerive: rsqrt(rv + eps), [w *], [b -] rm * scale on the vectors, replicated in DEST;
                    // Perf 1 — no table pages, no replicate chain).
                    {
                        MaybeDeviceZoneScope("compute_wait_rows");
                        rows.wait_front(rows_pages);
                    }
                    MaybeDeviceZoneScope("compute_operand_tiles");
                    const bnv::VecArgs eval_args{0u, eps_bits, 0u, 0u};
                    ckl::eltwise_chain(
                        ckl::IterationShape::tiles(used),
                        ckl::CopyTile<rows_in, Dst::D0>{rows, rvar_slot * table_tiles},
                        ckl::Optional<has_weight, ckl::CopyTile<rows_in, Dst::D1>>{rows, weight_slot * table_tiles},
                        ckl::CopyTile<rows_in, Dst::D2>{rows, rmean_slot * table_tiles},
                        ckl::Optional<has_bias, ckl::CopyTile<rows_in, Dst::D3>>{rows, bias_slot * table_tiles},
                        bnv::EvalDerive<layout, has_weight, has_bias>{&eval_args},
                        ckl::PackTile<ckl::output(bn::cb_operand_scale), Dst::D0>{operand_scale},
                        ckl::PackTile<ckl::output(bn::cb_operand_shift), Dst::D1>{operand_shift});
                    rows.pop_front(rows_pages);
                    publish_unfilled(operand_scale, operand_shift, table_tiles - used);
                    operand_scale.wait_front(table_tiles);
                    operand_shift.wait_front(table_tiles);
                }
                pending_unit[n_pending] = cur.c - window.lo;
                pending_cls[n_pending] = bn::layout_tile_class<layout>(cur, cur.c, num_channels);
                ++n_pending;
                cur.advance();
            }
            flush();
        }
        if (have_window) {
            operand_scale.pop_front(table_tiles);
            operand_shift.pop_front(table_tiles);
        }
        return;
    }

    bn::TileCursor cur;
    cur.init(plane_tiles, num_channels, ht_tiles, wt_tiles, has_row_pad, has_col_pad, tile_start);
    const uint32_t p_last = (tile_start + core_tiles - 1) / plane_tiles;
    bn::ChannelWindow window{};
    bool have_window = false;
    uint32_t cached_channel = 0xFFFFFFFFu;
    uint32_t scale_bits = 0;
    uint32_t shift_bits = 0;
    static bn::AffineTile block_params[block_tiles];  // per-tile scalars + class of the current block

    const uint32_t num_blocks = (core_tiles + block_tiles - 1) / block_tiles;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const uint32_t block_start = b * block_tiles;
        const uint32_t n = (core_tiles - block_start) < block_tiles ? (core_tiles - block_start) : block_tiles;

        // Zones (permanent): compute_walk (window opens: compute_wait_rows + compute_table inside), compute_wait_x
        // (starved on the reader), compute_affine (the chain; its pack-side reserve waits on the writer).
        {
            MaybeDeviceZoneScope("compute_walk");
            // Walk the block: open windows at their first tile, gather each tile's scalars and mask class.
            for (uint32_t i = 0; i < n; ++i) {
                if (bn::window_opens_here(cur, block_start + i == 0, have_window, window)) {
                    // derive_channel_table for the new window (rebuilt in place).
                    if (have_window) {
                        scale_table.pop_front(table_tiles);
                        shift_table.pop_front(table_tiles);
                    }
                    const uint32_t planes_left = param_mcast ? num_channels : p_last - cur.p + 1;  // mcast: whole table
                    window = bn::open_channel_window(cur.c, planes_left, num_channels, window_channels_max);
                    have_window = true;
                    const uint32_t used = bn::staged_tiles(window.pt_count, slots_per_stage_tile);
                    derive_channel_table(used, 2 * window.pt_count);
                    cached_channel = 0xFFFFFFFFu;
                }
                if (cur.c != cached_channel) {
                    const uint32_t e = bn::window_element(window.pt_lo, cur.c, slot_elems);
                    scale_bits = ckernel::read_tile_value(bn::cb_channel_scale, e / bn::TILE_ELEMS, e % bn::TILE_ELEMS);
                    shift_bits = ckernel::read_tile_value(bn::cb_channel_shift, e / bn::TILE_ELEMS, e % bn::TILE_ELEMS);
                    cached_channel = cur.c;
                }
                block_params[i] = bn::AffineTile{scale_bits, shift_bits, cur.tile_class()};
                cur.advance();
            }
        }
        {
            MaybeDeviceZoneScope("compute_wait_x");
            x_tiles.wait_front(n);  // the chain waits per tile on the same block (one push per block)
        }

        // affine_block: one chain over the block's tiles.
        MaybeDeviceZoneScope("compute_affine");
        bn::affine_block<h_valid_last, w_valid_last>(x_tiles, out_tiles, n, block_params);
    }

    if (have_window) {
        scale_table.pop_front(table_tiles);
        shift_table.pop_front(table_tiles);
    }
}
