// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm training compute (TRISC unpack / math / pack), regime train_rowcol (op_design.md): BatchNorm1d's
// layouts, channel_dim last ((N, C): a channel is a tile column) and second_last ((N, C, L): a channel is a tile row),
// fp32 DEST. A core owns whole 32-channel blocks (a tile column / a tile row: the reader and writer are the channels-
// outer training kernels with the channel replaced by the block); per block:
//
//   sample_shift  — the block's first x tile's row 0 (last) / column 0 (second_last) — one valid sample of each of
//                   the block's 32 channels — replicated over the tile in place (bnv::SampleRep: SFPTRANSP for last,
//                   lane-0 select + SFPSHFT2 butterfly for second_last) into cb_sample_shift: the shift a.
//   stats_pass    — RAW LLK (bn_rowcol_sfpu.hpp): ONE DEST section for the whole block — slot 2 = a, slots 0 / 1 =
//                   the S1 / S2 accumulators; per x tile copy_tile -> slot 3 and one SFPU call: d = select(x - a)
//                   (positional padding select, class per tile, BEFORE accumulating), the vectors of a tile that hold
//                   the same channels pre-added in LREGs into one accumulator vector per group (S1 += d, S2 += d^2);
//                   one pack of S1 / S2 per block into cb_stat_partials (the other vectors stay 0).
//   derive        — ONE chain (bn_vec_fused.hpp): CopyTile S1, S2, a, [weight] -> bnv::DeriveAc (the within-tile sums
//                   down the rows / across the columns on the vectors that hold them, mean = a + S1/n,
//                   var = max(S2/n - (S1/n)^2, 0), invstd = rsqrt(var + eps) with the LLK rsqrt body, scale = [w *]
//                   invstd, [shift]) -> [bias -> DeriveB] -> [running_mean -> RunningCc] -> [running_var -> RunningDc]
//                   -> [RecordsLast] -> the operand tiles (scale / shift replicated over a tile) and ONE record page
//                   (mean, invstd, running_mean + m (mean - running_mean), running_var + m (var n/(n-1) -
//                   running_var); the writer reads value k at vec_lane_word(lane) + its word offset). The block's
//                   parameter vectors are waited here (the reader lands them after the block's first x block).
//   normalize     — RAW LLK (bn_rowcol_sfpu.hpp): scale / shift copied once into slots 1 / 2 of BOTH DEST halves (the
//                   first section of each half); the packer releases the other sections without clearing DEST, the
//                   last section of each half with a clear; per x tile copy_tile -> slot 0 and one SFPU call
//                   (x * scale + shift, positional padding select; the operands loaded into LREGs once per vector
//                   group) -> pack.
//
// Helper bypass (Perf 1, measured; do not restore the chains): the stats and normalize passes bypass ckl::eltwise_chain
// — with CopyTiles of different CBs it re-runs every element's init and srcA reconfig per tile, re-unpacks the operand
// tiles per tile, and acquires / releases / clears DEST per tile, so it can neither keep an accumulator nor an operand
// in DEST across tiles (perf_experiments/rowcol_tile_passes: per 32-tile block stats 14.5 -> 5.6 us, normalize 13.1 ->
// 5.0 us). The derive replaces ckl::reduce_mean (two AccumulateViaAdd calls) and ~20 full-tile library SFPU passes over
// three chains (cb_moments_raw / cb_moments / cb_channel_scalars round trips) and bn::ReplicateVec with custom
// elements on the 1-8 vectors that hold a block's per-channel values (perf_experiments/rowcol_vector_chains: 7.0 ->
// 2.1 us per block). (8, 64, 100) train bf16: 43.1 -> see changelog Perf 1.
//
// Why a separate compute kernel from the channels-outer training compute: every per-channel quantity is a 32-lane
// vector here, not a scalar, the statistics reduce within the tile (columns / rows) instead of to a scalar.
// Precision: x is copied to DEST unrounded (bf16 exact; float32 x tagged UnpackToDestFp32 by the host), and so is every
// fp32 intermediate (all tagged); every subtraction, square, accumulation and the within-tile sum run in fp32 (only
// their association differs from the chains: group pre-addition, then the within-tile sum). NaN / garbage in padding
// lanes never reaches a valid channel: the stats select before accumulating, the derive moves values only within a
// channel (transposes / butterflies), column-0 broadcasts select the other lanes to 0.0 before adding.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"
#include "channel_window.hpp"
#include "bn_compute.hpp"
#include "bn_rowcol_sfpu.hpp"
#include "bn_vec_fused.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace ckl = compute_kernel_lib;
using ckl::Dst;

namespace {

// One page of a caller-managed fp32 intermediate, selected by its Offset base.
template <uint32_t cb>
constexpr auto page_in = ckl::input(
    cb,
    ckl::WaitPolicy::None,
    ckl::PopPolicy::None,
    ckl::InputTileMapping::Scalar,
    ckl::DataFormatReconfig::Enabled,
    ckl::TileAddressing::Offset);

// One page of a caller-managed output window (reserve before, push after the chain).
template <uint32_t cb>
constexpr auto page_out = ckl::output(
    cb, ckl::ReservePolicy::None, ckl::PushPolicy::None, ckl::DataFormatReconfig::Enabled, ckl::TileAddressing::Offset);

// A staged parameter vector (cb_param_rows, caller-managed), selected by its page.
constexpr auto rows_in = page_in<bn::cb_param_rows>;

}  // namespace

void kernel_main() {
    // ---- compile-time args (order mirrors aten_batch_norm_program_descriptor.py, _train_rowcol_compute_ct) ----
    namespace ct = ::aten_batch_norm::train_rowcol_compute_ct;
    namespace rt = ::aten_batch_norm::train_compute_rt;
    namespace common = ::aten_batch_norm::train_compute_common;
    constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
    constexpr uint32_t plane_tiles = get_compile_time_arg_val(ct::PLANE_TILES);  // tiles per run: Nt or Lt
    constexpr uint32_t num_units = get_compile_time_arg_val(ct::NUM_UNITS);      // 32-channel blocks
    constexpr bool has_row_pad = get_compile_time_arg_val(ct::HAS_ROW_PAD) != 0;
    constexpr bool has_col_pad = get_compile_time_arg_val(ct::HAS_COL_PAD) != 0;
    constexpr uint32_t h_valid_last = get_compile_time_arg_val(ct::H_VALID_LAST);
    constexpr uint32_t w_valid_last = get_compile_time_arg_val(ct::W_VALID_LAST);
    constexpr uint32_t table_tiles = get_compile_time_arg_val(ct::TABLE_TILES);
    constexpr uint32_t window_units_max = get_compile_time_arg_val(ct::WINDOW_UNITS_MAX);
    constexpr uint32_t num_params = get_compile_time_arg_val(ct::NUM_PARAMS);
    constexpr uint32_t weight_slot = get_compile_time_arg_val(ct::WEIGHT_SLOT);
    constexpr uint32_t bias_slot = get_compile_time_arg_val(ct::BIAS_SLOT);
    constexpr uint32_t rmean_slot = get_compile_time_arg_val(ct::RMEAN_SLOT);
    constexpr uint32_t rvar_slot = get_compile_time_arg_val(ct::RVAR_SLOT);
    constexpr bool has_weight = get_compile_time_arg_val(ct::HAS_WEIGHT) != 0;
    constexpr bool has_bias = get_compile_time_arg_val(ct::HAS_BIAS) != 0;
    constexpr bool has_stats = get_compile_time_arg_val(ct::HAS_STATS) != 0;
    constexpr uint32_t channel_tiles = get_compile_time_arg_val(ct::CHANNEL_TILES);  // tiles per block
    constexpr bool resident = get_compile_time_arg_val(ct::RESIDENT) != 0;
    constexpr uint32_t layout = get_compile_time_arg_val(ct::LAYOUT);  // bn::LAYOUT_LAST / bn::LAYOUT_SECOND_LAST
    [[maybe_unused]] constexpr uint32_t num_gather_values = get_compile_time_arg_val(ct::NUM_GATHER_VALUES);

    static_assert(layout == bn::LAYOUT_LAST || layout == bn::LAYOUT_SECOND_LAST, "train_rowcol: BatchNorm1d layouts");
    constexpr bool non_aligned = has_row_pad || has_col_pad;
    constexpr uint32_t rows_pages = num_params * table_tiles;
    constexpr uint32_t num_blocks = channel_tiles / block_tiles;
    static_assert(num_blocks * block_tiles == channel_tiles, "block_tiles must divide channel_tiles");
    static_assert(num_params == 0 || table_tiles == 1, "x-first parameter staging: one block per window");

    // ---- runtime args ----
    const uint32_t c_lo = get_arg_val<uint32_t>(rt::C_LO);  // first block
    const uint32_t c_count = get_arg_val<uint32_t>(rt::C_COUNT);
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(common::EPS_BITS);
    const uint32_t n_count = get_common_arg_val<uint32_t>(common::N_COUNT);  // logical elements per channel
    const uint32_t momentum_bits = get_common_arg_val<uint32_t>(common::MOMENTUM_BITS);
    const uint32_t unbias_bits = get_common_arg_val<uint32_t>(common::UNBIAS_BITS);  // n / (n - 1)

    compute_kernel_hw_startup(bn::cb_x_tiles, bn::cb_x_tiles, bn::cb_out_tiles);

    // The fused derive's fp32 operands (1 / n as reduce_mean computed it).
    const float inv_n = 1.0f / static_cast<float>(n_count);
    bnv::VecArgs vec_args{0u, eps_bits, momentum_bits, unbias_bits};
    __builtin_memcpy(&vec_args.inv_n_bits, &inv_n, sizeof(inv_n));

    DataflowBuffer rows(bn::cb_param_rows);
    DataflowBuffer x_tiles(bn::cb_x_tiles);
    DataflowBuffer out_tiles(bn::cb_out_tiles);
    DataflowBuffer partials(bn::cb_stat_partials);
    DataflowBuffer gather(bn::cb_gather_values);
    DataflowBuffer sample(bn::cb_sample_shift);
    DataflowBuffer operand_scale(bn::cb_operand_scale);
    DataflowBuffer operand_shift(bn::cb_operand_shift);

    // Class of tile t (0 .. channel_tiles) of block c: tile l = t % plane_tiles of its run (last: the tile row).
    auto tile_class = [&](uint32_t c, uint32_t t) -> uint32_t {
        const uint32_t l = t % plane_tiles;
        if constexpr (layout == bn::LAYOUT_LAST) {
            return ((has_row_pad && l == plane_tiles - 1) ? bn::CLASS_ROW_BIT : 0u) |
                   ((has_col_pad && c == num_units - 1) ? bn::CLASS_COL_BIT : 0u);
        } else {
            return ((has_row_pad && c == num_units - 1) ? bn::CLASS_ROW_BIT : 0u) |
                   ((has_col_pad && l == plane_tiles - 1) ? bn::CLASS_COL_BIT : 0u);
        }
    };
    // The classes of block c's tiles [t0, t0 + block_tiles).
    static uint32_t block_classes[block_tiles];
    auto fill_classes = [&](uint32_t c, uint32_t t0) {
        for (uint32_t i = 0; i < block_tiles; ++i) {
            block_classes[i] = non_aligned ? tile_class(c, t0 + i) : 0u;
        }
    };

    const uint32_t c_end = c_lo + c_count;
    for (uint32_t c = c_lo; c < c_end; ++c) {
        // The block's staged parameter vectors: one block per window (ROWCOL_TRAIN_TABLE_TILES = 1), waited at the
        // derive and popped right after it (the reader lands them after the block's first x block).
        bn::ChannelWindow window{};
        if constexpr (num_params > 0) {
            window = bn::open_block_window(c, c_end - c, num_units, window_units_max);
        }
        const uint32_t stage = c - window.lo;  // the block's staging page of each parameter

        // ---- sample_shift: the first tile's row 0 / column 0 (valid: row n = 0 / column l = 0) replicated ----
        {
            MaybeDeviceZoneScope("compute_wait_x_first");
            x_tiles.wait_front(1);
        }
        {
            MaybeDeviceZoneScope("compute_sample_shift");
            sample.reserve_back(1);
            ckl::eltwise_chain(
                ckl::IterationShape::one_tile(),
                ckl::CopyTile<page_in<bn::cb_x_tiles>, Dst::D0>{x_tiles, 0},
                bnv::SampleRep<layout>{},
                ckl::PackTile<page_out<bn::cb_sample_shift>, Dst::D0>{sample, 0});
            sample.push_back(1);
            sample.wait_front(1);
        }

        // ---- stats_pass (raw, kernel head): slots 0 / 1 = S1 / S2 group accumulators, 2 = a, 3 = x ----
        {
            MaybeDeviceZoneScope("compute_stats");
            partials.reserve_back(bn::STAT_PARTIAL_PAGES);
            tile_regs_acquire();
            reconfig_data_format_srca(bn::cb_sample_shift);
            copy_init(bn::cb_sample_shift);
            copy_tile(bn::cb_sample_shift, 0, 2);
            bn::affine_select_tile_init();  // the plain unary-SFPU init (ADDR_MOD_7)
            MATH((bnx::zero_acc(0)));
            reconfig_data_format_srca(bn::cb_sample_shift, bn::cb_x_tiles);
            copy_init(bn::cb_x_tiles);
            for (uint32_t b = 0; b < num_blocks; ++b) {
                uint32_t block_base = 0;
                {
                    MaybeDeviceZoneScope("compute_stats_wait_x");
                    if constexpr (resident) {
                        x_tiles.wait_front((b + 1) * block_tiles);  // cumulative: the block stays resident
                        block_base = b * block_tiles;
                    } else {
                        x_tiles.wait_front(block_tiles);
                    }
                }
                fill_classes(c, b * block_tiles);
                for (uint32_t i = 0; i < block_tiles; ++i) {
                    MATH(TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU));  // x reuses slot 3
                    copy_tile(bn::cb_x_tiles, block_base + i, 3);
                    MATH((bnx::dispatch_class<h_valid_last, w_valid_last, bnx::AccPre<layout>::template Fn>(
                        0, block_classes[i])));
                }
                if constexpr (!resident) {
                    x_tiles.pop_front(block_tiles);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(bn::cb_stat_partials);
            pack_reconfig_l1_acc(0);
            pack_tile<true>(0, bn::cb_stat_partials, 0);
            pack_tile<true>(1, bn::cb_stat_partials, 1);
            tile_regs_release();
            partials.push_back(bn::STAT_PARTIAL_PAGES);
        }

        // ---- derive: ONE chain (bn_vec_fused.hpp) -> operand tiles + the record page ----
        {
            MaybeDeviceZoneScope("compute_derive");
            partials.wait_front(bn::STAT_PARTIAL_PAGES);
            if constexpr (num_params > 0) {
                MaybeDeviceZoneScope("compute_wait_rows");
                rows.wait_front(rows_pages);
            }
            operand_scale.reserve_back(1);
            operand_shift.reserve_back(1);
            gather.reserve_back(1);
            ckl::eltwise_chain(
                ckl::IterationShape::one_tile(),
                ckl::CopyTile<page_in<bn::cb_stat_partials>, Dst::D0>{partials, 0},
                ckl::CopyTile<page_in<bn::cb_stat_partials>, Dst::D1>{partials, 1},
                ckl::CopyTile<page_in<bn::cb_sample_shift>, Dst::D2>{sample, 0},
                ckl::Optional<has_weight, ckl::CopyTile<rows_in, Dst::D3>>{rows, weight_slot * table_tiles + stage},
                bnv::DeriveAc<layout, has_weight, has_bias>{&vec_args},
                ckl::Optional<has_bias, ckl::CopyTile<rows_in, Dst::D1>>{rows, bias_slot * table_tiles + stage},
                ckl::Optional<has_bias, bnv::DeriveB<layout>>{&vec_args},
                ckl::Optional<has_stats, ckl::CopyTile<rows_in, Dst::D3>>{rows, rmean_slot * table_tiles + stage},
                ckl::Optional<has_stats, bnv::RunningCc<layout>>{&vec_args},
                ckl::Optional<has_stats, ckl::CopyTile<rows_in, Dst::D3>>{rows, rvar_slot * table_tiles + stage},
                ckl::Optional<has_stats, bnv::RunningDc<layout>>{&vec_args},
                ckl::Optional < layout == bn::LAYOUT_LAST,
                bnv::RecordsLast < has_stats >> {},
                ckl::PackTile<page_out<bn::cb_operand_scale>, Dst::D0>{operand_scale, 0},
                ckl::PackTile<page_out<bn::cb_operand_shift>, Dst::D1>{operand_shift, 0},
                ckl::PackTile<page_out<bn::cb_gather_values>, Dst::D2>{gather, 0});
            partials.pop_front(bn::STAT_PARTIAL_PAGES);
            sample.pop_front(1);
            if constexpr (num_params > 0) {
                rows.pop_front(rows_pages);
            }
            gather.push_back(1);
            operand_scale.push_back(1);
            operand_shift.push_back(1);
            operand_scale.wait_front(1);
            operand_shift.wait_front(1);
        }

        // ---- normalize (raw, kernel head): scale / shift resident in slots 1 / 2 of both DEST halves ----
        {
            MaybeDeviceZoneScope("compute_normalize");
            reconfig_data_format_srca(bn::cb_x_tiles);
            copy_init(bn::cb_x_tiles);
            bn::affine_select_tile_init();
            pack_reconfig_data_format(bn::cb_out_tiles);
            pack_reconfig_l1_acc(0);
            uint32_t t_all = 0;
            for (uint32_t b = 0; b < num_blocks; ++b) {
                x_tiles.wait_front(block_tiles);  // resident: already there
                out_tiles.reserve_back(block_tiles);
                fill_classes(c, b * block_tiles);
                for (uint32_t i = 0; i < block_tiles; ++i, ++t_all) {
                    tile_regs_acquire();
                    if (t_all < 2) {  // the first section of each DEST half: load the operands
                        reconfig_data_format_srca(bn::cb_x_tiles, bn::cb_operand_scale);
                        copy_init(bn::cb_operand_scale);
                        copy_tile(bn::cb_operand_scale, 0, 1);
                        copy_tile(bn::cb_operand_shift, 0, 2);
                        reconfig_data_format_srca(bn::cb_operand_scale, bn::cb_x_tiles);
                        copy_init(bn::cb_x_tiles);
                    }
                    copy_tile(bn::cb_x_tiles, i, 0);
                    MATH((bnx::dispatch_class<h_valid_last, w_valid_last, bnx::AffLreg<layout>::template Fn>(
                        0, block_classes[i])));
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0, bn::cb_out_tiles, i);
                    if (t_all + 2 >= channel_tiles) {  // the last section of each half: release with the clear
                        tile_regs_release();
                    } else {  // keep the operands: release without clearing DEST (Blackhole LLK)
                        PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
                    }
                }
                out_tiles.push_back(block_tiles);
                x_tiles.pop_front(block_tiles);
            }
            operand_scale.pop_front(1);
            operand_shift.pop_front(1);
        }
    }
}
