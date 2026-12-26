// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <optional>

#define BCAST_LLKOP EltwiseBinaryType::ELWMUL
#define BCAST_DIM BroadcastType::COL

#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/layernorm.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

namespace ckl = compute_kernel_lib;

// SPLIT REDUCE across Cores
void kernel_main() {
    constexpr bool is_mcast_sender = get_arg(args::is_mcast_sender) == 1;
#ifdef FUSE_GAMMA
    constexpr bool do_gamma = true;
#else
    constexpr bool do_gamma = false;
#endif
#ifdef FUSE_BETA
    constexpr bool do_beta = true;
#else
    constexpr bool do_beta = false;
#endif
    constexpr uint32_t num_cores_per_mcast_group = get_arg(args::num_cores_per_mcast_group);
    // True when a reconfig-relevant operand is fp32: the per-group reconfig_data_format calls below
    // are then required. All-bf16 compiles them out (no-ops). See program factory.
    constexpr bool enable_fp32_reconfig = get_arg(args::enable_fp32_reconfig) != 0;

    constexpr uint32_t batch = get_arg(args::batch);
    constexpr uint32_t group = get_arg(args::group);

    constexpr uint32_t num_cols_per_group = get_arg(args::num_cols_per_group);

    const volatile uint32_t block_h = get_arg(args::block_h);
    constexpr uint32_t block_w = get_arg(args::block_w);
    constexpr uint32_t block_hw = get_arg(args::block_hw);

    constexpr uint32_t subblock_w = get_arg(args::subblock_w);
    constexpr uint32_t num_subblocks_w = get_arg(args::num_subblocks_w);

    constexpr uint32_t per_core_M = get_arg(args::per_core_M);
    constexpr uint32_t per_core_N = get_arg(args::per_core_N);
    constexpr uint32_t per_core_MN = get_arg(args::per_core_MN);

    constexpr uint32_t per_core_N_tile_bytes = get_arg(args::per_core_N_tile_bytes);
    constexpr uint32_t num_groups_per_reset = get_arg(args::num_groups_per_reset);

    constexpr uint32_t single_tile_size_bytes = get_arg(args::single_tile_size_bytes);
    constexpr uint32_t num_tiles_per_batch = get_arg(args::num_tiles_per_batch);

    constexpr uint32_t num_tiles_input_mask = get_arg(args::num_tiles_input_mask);
    constexpr uint32_t block_w_last = get_arg(args::block_w_last);
    constexpr bool GROUP_SIZE_IS_POWER_OF_2 = get_arg(args::GROUP_SIZE_IS_POWER_OF_2) == 1;
    constexpr bool GROUP_SIZE_SMALLER_THAN_TILE_W = get_arg(args::GROUP_SIZE_SMALLER_THAN_TILE_W) == 1;
    constexpr uint32_t group_row_offset = get_arg(args::group_row_offset);
    constexpr uint32_t tile_width = get_arg(args::tile_width);

    // Non-tile-aligned H*W; see compute/groupnorm.cpp. logical_hw / padded_hw only keep two shapes
    // padding to the same size out of one cached program; has_row_mask is what this branches on.
    constexpr uint32_t logical_hw [[maybe_unused]] = get_arg(args::logical_hw);
    constexpr uint32_t padded_hw [[maybe_unused]] = get_arg(args::padded_hw);
#ifdef GN_SPLIT_GROUPS
    // (start, width) of each channel segment on this core, in processing order.
    const auto split_segments = get_arg(args::split_segments);
#endif
#ifdef PAD_CORRECTION
    constexpr bool has_row_mask = true;
#else
    constexpr bool has_row_mask = false;
#endif
    // Composed-mask protocol: the writer ships ONE row-0-only column-selector set per (batch,
    // group) unconditionally; under has_row_mask this kernel composes the batch's final
    // row-tile's mask on device as rowvalid x column selector -> mask_last.
    constexpr uint32_t mask_tiles_per_group = block_w;

    constexpr uint32_t block_w_minus_one = block_w - 1;
    constexpr uint32_t tile_w_minux_group_size = tile_width - num_cols_per_group;
    // group_row_offset is the signed difference encoded in uint32_t by the host. Modular
    // addition reconstructs the original group size for both positive and negative offsets.
    constexpr uint32_t full_group_size = (block_w_minus_one * tile_width) + group_row_offset;
    constexpr uint32_t group_start_stride = full_group_size % tile_width;
    constexpr uint32_t full_tiles_per_group = full_group_size / tile_width;

    // dst regs
    constexpr uint32_t dst0 = 0;
    constexpr uint32_t scaler0 = 0;

    // input cbs
    constexpr uint32_t dfb_in0_id = dfb::in0;
    constexpr uint32_t dfb_in_id = dfb::in;
    constexpr uint32_t dfb_scaler_id = dfb::scaler;
    constexpr uint32_t dfb_scaler_global_id = dfb::scaler_global;
    constexpr uint32_t dfb_eps_id = dfb::eps;
#ifdef FUSE_GAMMA
    constexpr uint32_t dfb_gamma_id = dfb::gamma;
#endif
#ifdef FUSE_BETA
    constexpr uint32_t dfb_beta_id = dfb::beta;
#endif
    constexpr uint32_t dfb_input_mask_id = dfb::input_mask;
    // Pass-1 operand source: tilized-input DFB when the reader tilizes, raw input DFB otherwise.
    // The inits for the ops that read it name it too: on Quasar an unpack init points the unpacker at
    // that DFB's L1 ring, so an init on dfb_in0_id would make the ops read the raw input.
#ifdef TILIZE_IN
    constexpr uint32_t dfb_pass1_src_id = dfb_in_id;
#else
    constexpr uint32_t dfb_pass1_src_id = dfb_in0_id;
#endif

    // interm cbs
#ifdef READER_REPACK
    constexpr uint32_t dfb_repack_id = dfb::repack;
    constexpr uint32_t dfb_repack_out_id = dfb::repack_out;
#endif
    constexpr uint32_t dfb_x_id = dfb::x;
    constexpr uint32_t dfb_ex_partial_id = dfb::ex_partial;
    constexpr uint32_t dfb_ex_id = dfb::ex;
    constexpr uint32_t dfb_ex_external_id = dfb::ex_external;
    constexpr uint32_t dfb_ex_global_mcast_id = dfb::ex_global;
    constexpr uint32_t dfb_ex_global_id = num_cores_per_mcast_group == 1 ? dfb_ex_partial_id : dfb_ex_global_mcast_id;
    constexpr uint32_t dfb_ex2pe_id = dfb::ex2pe;
    constexpr uint32_t dfb_ones_id = dfb::ones;
    // Composed-mask DFBs, created only under pad correction (has_row_mask); aliased to
    // always-present DFBs otherwise.
#ifdef PAD_CORRECTION
    constexpr uint32_t dfb_rowvalid_id = dfb::rowvalid;
    constexpr uint32_t dfb_mask_last_id = dfb::mask_last;
#else
    constexpr uint32_t dfb_rowvalid_id = dfb_ones_id;
    constexpr uint32_t dfb_mask_last_id = dfb_input_mask_id;
#endif

    // output dfb
    constexpr uint32_t dfb_out0_id = dfb::out0;
#ifdef UNTILIZE_OUT
#ifndef FUSE_NEGATIVE_MASK
    // not used in cases of negative mask
    constexpr uint32_t dfb_out_id = dfb::out_rm;
#endif
#else
    // Exactly one of gamma/beta writes through dfb_in_id; both-or-neither goes to dfb_out0_id.
    constexpr bool only_one_of_gamma_beta = do_gamma != do_beta;
    constexpr uint32_t dfb_out_id = only_one_of_gamma_beta ? dfb_in_id : dfb_out0_id;
#endif

    // tile offset
    uint32_t index_subblock_w_offset = 0;
    uint32_t index_h_offset = 0;
    const uint32_t index_w_offset = 0;
    uint32_t index_b_offset = 0;
    uint32_t index_g_offset = 0;
    // data offset
    const uint32_t num_datum_per_row_offeset = 0;
    // inplace out cbs
    bool copy_or_add = true;
    uint32_t group_reset_index = 0;
    uint32_t index_block_w = 0;
    uint32_t row_offset = num_cols_per_group;

#ifdef UNTILIZE_OUT
#ifndef FUSE_NEGATIVE_MASK
    constexpr int dfb_outgamma_id = dfb_in_id;
    constexpr int dfb_inbeta_id = do_gamma ? dfb_outgamma_id : dfb_out_id;
    constexpr int dfb_outbeta_id = do_gamma ? dfb_out_id : dfb_in_id;
    constexpr int dfb_untilize_in_no_gamma_id = do_beta ? dfb_outbeta_id : dfb_out_id;
    constexpr int dfb_untilize_in_id = (do_gamma and not do_beta) ? dfb_outgamma_id : dfb_untilize_in_no_gamma_id;
    constexpr int dfb_untilize_out_id =
#ifdef READER_REPACK
        dfb_repack_out_id;
#else
        dfb_out0_id;
#endif
#else
    constexpr int dfb_outgamma_id = dfb_in_id;
    constexpr int dfb_inbeta_id = dfb_in_id;
    constexpr int dfb_outbeta_id = dfb_in_id;
    constexpr int dfb_untilize_in_id = dfb_in_id;
    constexpr int dfb_untilize_out_id =
#ifdef READER_REPACK
        dfb_repack_out_id;
#else
        dfb_out0_id;
#endif
#endif
#else
    constexpr int dfb_outgamma_id = do_beta ? dfb_in_id : dfb_out0_id;
    constexpr int dfb_inbeta_id = do_gamma ? dfb_outgamma_id : dfb_out_id;
    constexpr int dfb_outbeta_id = dfb_out0_id;
#endif

#ifdef FUSE_NEGATIVE_MASK
    // Used in cases of negative mask provided
    constexpr uint32_t dfb_in_negative_mask_id = dfb::negative_mask;
#endif

    constexpr auto x_strided_col_input = ckl::input(
        dfb_x_id,
        ckl::WaitPolicy::None,
        ckl::PopPolicy::None,
        ckl::InputTileMapping::Col,
        ckl::DataFormatReconfig::Disabled,
        ckl::TileAddressing::Strided);
    constexpr auto x_strided_block_input = ckl::input(
        dfb_x_id,
        ckl::WaitPolicy::None,
        ckl::PopPolicy::None,
        ckl::InputTileMapping::Block,
        ckl::DataFormatReconfig::Disabled,
        ckl::TileAddressing::Strided);
#ifndef FUSE_NEGATIVE_MASK
    constexpr auto out_strided_col_input = ckl::input(
        dfb_out_id,
        ckl::WaitPolicy::None,
        ckl::PopPolicy::None,
        ckl::InputTileMapping::Col,
        ckl::DataFormatReconfig::Disabled,
        ckl::TileAddressing::Strided);
#endif
    constexpr auto in_strided_block_input = ckl::input(
        dfb_in_id,
        ckl::WaitPolicy::None,
        ckl::PopPolicy::None,
        ckl::InputTileMapping::Block,
        ckl::DataFormatReconfig::Disabled,
        ckl::TileAddressing::Strided);
#ifndef FUSE_NEGATIVE_MASK
    constexpr auto out_strided_output = ckl::output(
        dfb_out_id,
        ckl::ReservePolicy::None,
        ckl::PushPolicy::None,
        ckl::DataFormatReconfig::Disabled,
        ckl::TileAddressing::Strided);
#endif
    constexpr auto in_strided_output = ckl::output(
        dfb_in_id,
        ckl::ReservePolicy::None,
        ckl::PushPolicy::None,
        ckl::DataFormatReconfig::Disabled,
        ckl::TileAddressing::Strided);

#ifdef FUSE_BETA
    DataflowBuffer dfb_beta(dfb_beta_id);
#endif
    DataflowBuffer dfb_eps(dfb_eps_id);
    DataflowBuffer dfb_ex2pe(dfb_ex2pe_id);
    DataflowBuffer dfb_ex_partial(dfb_ex_partial_id);
    DataflowBuffer dfb_ex_global_mcast(dfb_ex_global_mcast_id);
    auto& dfb_ex_global = num_cores_per_mcast_group == 1 ? dfb_ex_partial : dfb_ex_global_mcast;
#ifdef FUSE_GAMMA
    DataflowBuffer dfb_gamma(dfb_gamma_id);
#endif
    DataflowBuffer dfb_in(dfb_in_id);
#ifdef FUSE_NEGATIVE_MASK
    DataflowBuffer dfb_in_negative_mask(dfb_in_negative_mask_id);
#endif
    DataflowBuffer dfb_input_mask(dfb_input_mask_id);
    DataflowBuffer dfb_mask_last(dfb_mask_last_id);
    DataflowBuffer dfb_ones(dfb_ones_id);
#ifndef FUSE_NEGATIVE_MASK
    DataflowBuffer dfb_out(dfb_out_id);
#endif
    DataflowBuffer dfb_outbeta(dfb_outbeta_id);
    DataflowBuffer dfb_outgamma(dfb_outgamma_id);
#ifndef FUSE_NEGATIVE_MASK
    // dfb_inbeta_id always aliases one of these buffers; bind the existing object.
    static_assert(dfb_inbeta_id == dfb_in_id || dfb_inbeta_id == dfb_out_id || dfb_inbeta_id == dfb_outgamma_id);
    auto& dfb_inbeta = dfb_inbeta_id == dfb_in_id ? dfb_in : dfb_inbeta_id == dfb_out_id ? dfb_out : dfb_outgamma;
#endif
    DataflowBuffer dfb_rowvalid(dfb_rowvalid_id);
    DataflowBuffer dfb_scaler(dfb_scaler_id);
    DataflowBuffer dfb_scaler_global(dfb_scaler_global_id);
    DataflowBuffer dfb_x(dfb_x_id);
    DataflowBuffer dfb_ex_external(dfb_ex_external_id);
    std::optional<DataflowBufferAnyPattern> dfb_ex;
    if constexpr (is_mcast_sender && num_cores_per_mcast_group > 1) {
        dfb_ex.emplace(dfb_ex_id);
    }
#ifdef TILIZE_IN
#ifdef READER_REPACK
    DataflowBuffer dfb_in_rm(dfb_repack_id);
#else
    DataflowBuffer dfb_in_rm(dfb_in0_id);
#endif
#endif
#ifdef UNTILIZE_OUT
#ifndef FUSE_NEGATIVE_MASK
    static_assert(dfb_untilize_in_id == dfb_in_id || dfb_untilize_in_id == dfb_out_id);
    auto& dfb_untilize_in = dfb_untilize_in_id == dfb_in_id ? dfb_in : dfb_out;
#else
    static_assert(dfb_untilize_in_id == dfb_in_id);
    auto& dfb_untilize_in = dfb_in;
#endif
    DataflowBuffer dfb_untilize_out(dfb_untilize_out_id);
#endif

// tilize input from RM to tile layout
#ifdef TILIZE_IN
    compute_kernel_hw_startup(dfb_in0_id, dfb_in0_id, dfb_in_id);
// Tilize in0 -> in (row-major to tiled)
#ifdef READER_REPACK
    constexpr uint32_t dfb_in_rm_id = dfb_repack_id;
    compute_kernel_lib::tilize<
        per_core_N,
        dfb_in_rm_id,
        dfb_in_id,
        compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
        compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(
        dfb_in_rm, dfb_in, per_core_M);
#else
    constexpr uint32_t dfb_in_rm_id = dfb_in0_id;
    compute_kernel_lib::tilize<
        per_core_N,
        dfb_in_rm_id,
        dfb_in_id,
        compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::tilize_config::WaitMode::NoWait,
        compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(
        dfb_in_rm, dfb_in, per_core_M);
#endif
    dfb_in.wait_front(per_core_MN);
#else
    compute_kernel_hw_startup(dfb_in0_id, dfb_input_mask_id, dfb_x_id);
#endif

    if constexpr (has_row_mask) {
        dfb_rowvalid.wait_front(1);
    }

    index_b_offset = 0;
    for (uint32_t b = 0; b < batch; ++b) {
        index_g_offset = 0;
        row_offset = num_cols_per_group;
        copy_or_add = true;
        group_reset_index = 0;
        uint32_t group_start_offset = 0;
#ifdef GN_SPLIT_GROUPS
        // Output tiles of this batch already written (bit t = tile t). Segments are not processed left
        // to right, so the first segment to reach a tile copies into it and later ones add.
        static_assert(per_core_N <= 32, "split_written_tiles has one bit per tile; the host limits per_core_Nt to 32");
        uint32_t split_written_tiles = 0;
#endif
        for (uint32_t g = 0; g < group; ++g) {
#ifdef GN_SPLIT_GROUPS
            // Groups that span channel cores (#40280): segment g of this core = channels
            // [seg_start, seg_start + seg_width), split_segments[2g] and [2g + 1], in the host's processing order.
            const uint32_t seg_start = split_segments[2 * g];
            const uint32_t seg_width = split_segments[(2 * g) + 1];
            index_g_offset = seg_start / tile_width;
            const uint32_t valid_block_w = ((seg_start % tile_width) + seg_width + tile_width - 1) / tile_width;
#else
            const uint32_t valid_block_w = (group_start_offset + full_group_size + tile_width - 1) / tile_width;
#endif
            const uint32_t synchronized_block_w = ((valid_block_w + subblock_w - 1) / subblock_w) * subblock_w;
            const uint32_t math_block_w = synchronized_block_w == block_w ? valid_block_w : block_w;
            const auto valid_group_shape =
                ckl::IterationShape::grid(block_h, math_block_w).block_size(subblock_w, ckl::BlockTailSync::FullBlock);

            // mask input
            index_h_offset = index_b_offset + index_g_offset;
            reconfig_data_format_srcb(dfb_in0_id, dfb_input_mask_id);
            dfb_input_mask.wait_front(mask_tiles_per_group);
            // Compose the final row-tile's mask: rowvalid[r] * colsel[c] -> dfb_mask_last. The
            // column selector's row 0 is broadcast down the rowvalid tile, so the product
            // varies down the rows.
            if constexpr (has_row_mask) {
                if constexpr (enable_fp32_reconfig) {
                    reconfig_data_format_srca(dfb_rowvalid_id);
                    pack_reconfig_data_format(dfb_mask_last_id);
                }
                mul_bcast_rows_init(dfb_rowvalid_id, dfb_input_mask_id);
#ifdef ARCH_QUASAR
                // The packs below are raw pack_tile calls, and Quasar's pack_tile writes to the DFB the last
                // pack init set up.
                pack_init(dfb_mask_last_id);
#endif
                dfb_mask_last.reserve_back(block_w);
                index_subblock_w_offset = 0;
                for (uint32_t j = 0; j < num_subblocks_w; ++j) {
                    tile_regs_acquire();
                    for (uint32_t w = 0; w < subblock_w; ++w) {
                        mul_tiles_bcast_rows(dfb_rowvalid_id, dfb_input_mask_id, 0, w + index_subblock_w_offset, w);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t w = 0; w < subblock_w; ++w) {
                        pack_tile(w, dfb_mask_last_id);
                    }
                    tile_regs_release();
                    index_subblock_w_offset += subblock_w;
                }
                dfb_mask_last.push_back(block_w);
                if constexpr (enable_fp32_reconfig) {
                    reconfig_data_format_srca(dfb_in0_id);
                    pack_reconfig_data_format(dfb_x_id);
                }
            }
            dfb_x.reserve_back(block_hw);
            const uint32_t bcast_row_tiles = has_row_mask ? block_h - 1 : block_h;
            mul_bcast_rows_init(dfb_pass1_src_id, dfb_input_mask_id);
#ifdef ARCH_QUASAR
            // Raw pack_tile calls below; from the second group on, the last pack init was for another DFB.
            pack_init(dfb_x_id);
#endif
            for (uint32_t i = 0; i < bcast_row_tiles; ++i) {
                index_subblock_w_offset = 0;
                for (uint32_t j = 0; j < num_subblocks_w; ++j) {
                    tile_regs_acquire();
                    for (uint32_t w = 0; w < subblock_w; ++w) {
                        uint32_t index = w + index_subblock_w_offset + index_h_offset;
                        // When the last group spans fewer than block_w tiles, the index can
                        // exceed the DFB tile count. Clamp it so the read stays in bounds;
                        // the input mask guarantees the result from the clamped tile is zeroed.
                        if (index >= per_core_MN) {
                            index = per_core_MN - 1;
                        }
                        mul_tiles_bcast_rows(
                            dfb_pass1_src_id, dfb_input_mask_id, index, w + index_subblock_w_offset, w);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t dst_i = 0; dst_i < subblock_w; ++dst_i) {
                        pack_tile(dst_i, dfb_x_id);
                    }
                    tile_regs_release();
                    index_subblock_w_offset += subblock_w;
                }
                index_h_offset += per_core_N;
            }
            // Peeled final row-tile: full-tile multiply with the composed mask.
            if constexpr (has_row_mask) {
                dfb_mask_last.wait_front(block_w);
                reconfig_data_format_srcb(dfb_input_mask_id, dfb_mask_last_id);
                mul_init(dfb_pass1_src_id, dfb_mask_last_id);
                index_subblock_w_offset = 0;
                for (uint32_t j = 0; j < num_subblocks_w; ++j) {
                    tile_regs_acquire();
                    for (uint32_t w = 0; w < subblock_w; ++w) {
                        uint32_t index = w + index_subblock_w_offset + index_h_offset;
                        if (index >= per_core_MN) {
                            index = per_core_MN - 1;
                        }
                        mul_tiles(dfb_pass1_src_id, dfb_mask_last_id, index, w + index_subblock_w_offset, w);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < subblock_w; ++i) {
                        pack_tile(i, dfb_x_id);
                    }
                    tile_regs_release();
                    index_subblock_w_offset += subblock_w;
                }
                index_h_offset += per_core_N;
            }
            dfb_x.push_back(block_hw);
            reconfig_data_format_srcb(has_row_mask ? dfb_mask_last_id : dfb_input_mask_id, dfb_ones_id);
            // Partial-E[x]
            dfb_x.wait_front(block_hw);
            // Accumulate into dest directly by using mul_tiles (tile * 1 is accumulated into dest)
            // Alternative is to use reduce_tile multiple times, but this showed to be more precise and faster.
            ckl::eltwise_chain(
                valid_group_shape,
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Mul,
                    x_strided_block_input,
                    ckl::input(
                        dfb_ones_id, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, ckl::DataFormatReconfig::Disabled),
                    ckl::Dst::D0,
                    ckl::DestAccumulation::WholeShape>{
                    dfb_x, dfb_ones, ckl::StridedTileRange{.base = 0, .row_stride = block_w}},
                ckl::PackTile<ckl::output(
                    dfb_ex2pe_id,
                    ckl::ReservePolicy::OneUpfront,
                    ckl::PushPolicy::OneAtEnd,
                    ckl::DataFormatReconfig::Disabled,
                    ckl::TileAddressing::Direct,
                    ckl::DestAccumulation::WholeShape)>{dfb_ex2pe});

            // reduce only one final tile
            //
            // Note that reader_mcast_sender_unary_sharded_gn_v2.cpp depends on the
            // documented behavior of REDUCE_SCALAR's packer to set every
            // non-result datum of dfb_ex_partial to zero.
            // If this `reduce<…, REDUCE_SCALAR>` pack into dfb_ex_partial is
            // ever replaced by something that does not have the same
            // packer-zero contract (e.g. a `pack_tile` / `pack_block`
            // path like welford_groupnorm_sharded_v2.cpp uses), the sharded
            // reader's "single-tile-overwrite trick" must be adjusted accordingly
            // (e.g. use `zero_whole_dfb` from groupnorm_zero_fill.hpp, mirroring the
            // mcast reader). Same applies to the second REDUCE_SCALAR pack into
            // dfb_ex_partial later in this kernel (variance).
            compute_kernel_lib::
                reduce<PoolType::SUM, ReduceDim::REDUCE_SCALAR, dfb_ex2pe_id, dfb_scaler_id, dfb_ex_partial_id>(
                    dfb_ex2pe, dfb_scaler, dfb_ex_partial, compute_kernel_lib::ReduceInputBlockShape::single());

            if constexpr (is_mcast_sender and num_cores_per_mcast_group > 1) {
                compute_kernel_lib::reduce<
                    PoolType::SUM,
                    ReduceDim::REDUCE_SCALAR,
                    dfb_ex_external_id,
                    dfb_scaler_global_id,
                    dfb_ex_id,
                    compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile,
                    compute_kernel_lib::ReduceDataFormatReconfigMode::NONE>(
                    dfb_ex_external, dfb_scaler_global, *dfb_ex, compute_kernel_lib::ReduceInputBlockShape::single());
                // The sender reader copies dfb_ex into this core's dfb_ex_global and multicasts it into the
                // receivers' dfb_ex_global, so the reader is dfb_ex_global's only filler on every core.
            }

            // fp32: reset both srcs so fp32 x/mean aren't read through the partial-E[x] bf16 dfb_ones format.
            // The reconfig has to precede the init: the init's LLK assert checks that the unpack config
            // registers already describe these operands. (The MOP is built from the init's static
            // arguments; the registers themselves are consumed later, by UNPACR.)
            if constexpr (enable_fp32_reconfig) {
                reconfig_data_format_srca(dfb_x_id);
                reconfig_data_format_srcb(dfb_ex_global_id);
            }
            ckl::sub<
                ckl::input(
                    dfb_x_id,
                    ckl::WaitPolicy::PerBlockSize,
                    ckl::PopPolicy::PerBlockSize,
                    ckl::InputTileMapping::Block,
                    ckl::DataFormatReconfig::Disabled),
                ckl::input(
                    dfb_ex_global_id,
                    ckl::BroadcastDim::Scalar,
                    ckl::WaitPolicy::Upfront,
                    ckl::PopPolicy::AtEnd,
                    ckl::DataFormatReconfig::Disabled),
                ckl::output(
                    dfb_x_id,
                    ckl::ReservePolicy::PerBlockSize,
                    ckl::PushPolicy::PerBlockSize,
                    ckl::DataFormatReconfig::Disabled)>(valid_group_shape, dfb_x, dfb_ex_global, dfb_x);

            reconfig_data_format_srcb(dfb_ex_global_id, dfb_input_mask_id);
            // Re-mask (x - E[x]); otherwise each padding row is centered to (garbage - E[x])
            // and squared into the variance.
            if constexpr (has_row_mask) {
                dfb_x.wait_front(block_hw);
            }

            if (bcast_row_tiles > 0) {
                ckl::mul<
                    ckl::input(
                        dfb_x_id,
                        ckl::WaitPolicy::PerBlockSize,
                        ckl::PopPolicy::PerBlockSize,
                        ckl::InputTileMapping::Block,
                        ckl::DataFormatReconfig::Disabled),
                    ckl::input(
                        dfb_input_mask_id,
                        ckl::BroadcastDim::Row,
                        ckl::WaitPolicy::None,
                        ckl::PopPolicy::None,
                        ckl::InputTileMapping::Row,
                        ckl::DataFormatReconfig::Disabled),
                    ckl::output(
                        dfb_x_id,
                        ckl::ReservePolicy::PerBlockSize,
                        ckl::PushPolicy::PerBlockSize,
                        ckl::DataFormatReconfig::Disabled)>(
                    has_row_mask ? ckl::IterationShape::grid(bcast_row_tiles, block_w).block_size(subblock_w)
                                 : valid_group_shape,
                    dfb_x,
                    dfb_input_mask,
                    dfb_x);
            }

            // Peeled final row-tile: full-tile multiply with the composed mask.
            if constexpr (has_row_mask) {
                reconfig_data_format_srcb(dfb_input_mask_id, dfb_mask_last_id);
                ckl::mul<
                    ckl::input(
                        dfb_x_id,
                        ckl::WaitPolicy::PerBlockSize,
                        ckl::PopPolicy::PerBlockSize,
                        ckl::InputTileMapping::Block,
                        ckl::DataFormatReconfig::Disabled),
                    ckl::input(
                        dfb_mask_last_id,
                        ckl::WaitPolicy::None,
                        ckl::PopPolicy::None,
                        ckl::InputTileMapping::Row,
                        ckl::DataFormatReconfig::Disabled),
                    ckl::output(
                        dfb_x_id,
                        ckl::ReservePolicy::PerBlockSize,
                        ckl::PushPolicy::PerBlockSize,
                        ckl::DataFormatReconfig::Disabled)>(
                    ckl::IterationShape::grid(1, block_w).block_size(subblock_w), dfb_x, dfb_mask_last, dfb_x);
            }
            dfb_input_mask.pop_front(mask_tiles_per_group);
            if constexpr (has_row_mask) {
                dfb_mask_last.pop_front(block_w);
            }
            reconfig_data_format_srcb(has_row_mask ? dfb_mask_last_id : dfb_input_mask_id, dfb_x_id);

            // (x - E[x])^2
            dfb_x.wait_front(block_hw);
            ckl::eltwise_chain(
                valid_group_shape,
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Mul,
                    x_strided_block_input,
                    x_strided_block_input,
                    ckl::Dst::D0,
                    ckl::DestAccumulation::WholeShape>{
                    dfb_x,
                    dfb_x,
                    ckl::StridedTileRange{.base = 0, .row_stride = block_w},
                    ckl::StridedTileRange{.base = 0, .row_stride = block_w}},
                ckl::PackTile<ckl::output(
                    dfb_ex2pe_id,
                    ckl::ReservePolicy::OneUpfront,
                    ckl::PushPolicy::OneAtEnd,
                    ckl::DataFormatReconfig::Disabled,
                    ckl::TileAddressing::Direct,
                    ckl::DestAccumulation::WholeShape)>{dfb_ex2pe});

            // If modifying this code, see the long comment at the first REDUCE_SCALAR
            // pack into dfb_ex_partial earlier in this kernel.
            // The sharded reader's "single-tile-overwrite trick" depends on
            // this pack also clearing every non-result datum of dfb_ex_partial
            // to exact zero (documented packer behavior for REDUCE_SCALAR).
            compute_kernel_lib::
                reduce<PoolType::SUM, ReduceDim::REDUCE_SCALAR, dfb_ex2pe_id, dfb_scaler_id, dfb_ex_partial_id>(
                    dfb_ex2pe, dfb_scaler, dfb_ex_partial, compute_kernel_lib::ReduceInputBlockShape::single());

            if constexpr (is_mcast_sender and num_cores_per_mcast_group > 1) {
                compute_kernel_lib::reduce<
                    PoolType::SUM,
                    ReduceDim::REDUCE_SCALAR,
                    dfb_ex_external_id,
                    dfb_scaler_global_id,
                    dfb_ex_id,
                    compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile,
                    compute_kernel_lib::ReduceDataFormatReconfigMode::NONE>(
                    dfb_ex_external, dfb_scaler_global, *dfb_ex, compute_kernel_lib::ReduceInputBlockShape::single());
                // The sender reader fills dfb_ex_global from dfb_ex; see the mean reduce above.
            }

            // global reduce results
            dfb_eps.wait_front(1);

            // fp32: reset both srcs so bf16 eps isn't read through the (x-Ex)^2 fp32 format (else garbage var+eps).
            if constexpr (enable_fp32_reconfig) {
                reconfig_data_format_srca(dfb_ex_global_id);
                reconfig_data_format_srcb(dfb_eps_id);
            }
            // The row mask keeps the padding out of both sums, so this is already the variance over
            // the real rows; no back-correction needed.
            // (Var + eps)
            ckl::eltwise_chain(
                ckl::IterationShape::one_tile(),
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Add,
                    ckl::input(
                        dfb_ex_global_id,
                        ckl::WaitPolicy::PerTile,
                        ckl::PopPolicy::PerTile,
                        ckl::DataFormatReconfig::Disabled),
                    ckl::input(
                        dfb_eps_id, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::DataFormatReconfig::Disabled)>{
                    dfb_ex_global, dfb_eps},
                ckl::Rsqrt<ckl::Approx::Exact, ckl::Dst::D0>{},
                ckl::PackTile<ckl::output(
                    dfb_ex2pe_id,
                    ckl::ReservePolicy::PerTile,
                    ckl::PushPolicy::PerTile,
                    ckl::DataFormatReconfig::Disabled)>{dfb_ex2pe});
            //  (x - Ex) * 1/[sqrt(Var + eps)]
            // fp32: reset both srcs so fp32 x/rstd aren't read through the (var+eps) bf16 dfb_eps format.
            if constexpr (enable_fp32_reconfig) {
                reconfig_data_format_srca(dfb_x_id);
                reconfig_data_format_srcb(dfb_ex2pe_id);
            }
            ckl::mul<
                ckl::input(
                    dfb_x_id,
                    ckl::WaitPolicy::PerBlockSize,
                    ckl::PopPolicy::PerBlockSize,
                    ckl::InputTileMapping::Block,
                    ckl::DataFormatReconfig::Disabled),
                ckl::input(
                    dfb_ex2pe_id,
                    ckl::BroadcastDim::Scalar,
                    ckl::WaitPolicy::Upfront,
                    ckl::PopPolicy::AtEnd,
                    ckl::DataFormatReconfig::Disabled),
                ckl::output(
                    dfb_x_id,
                    ckl::ReservePolicy::PerBlockSize,
                    ckl::PushPolicy::PerBlockSize,
                    ckl::DataFormatReconfig::Disabled)>(valid_group_shape, dfb_x, dfb_ex2pe, dfb_x);
            dfb_x.wait_front(block_hw);
            //  add or copy with previous output results
            const uint32_t block_w_curr = index_g_offset == (per_core_N - block_w_last) ? block_w_last : block_w;

            // if we are using negative mask, we are overlapping tilized in and out, otherwise they are 2 separate
            // buffers.
#ifndef FUSE_NEGATIVE_MASK
#ifdef GN_SPLIT_GROUPS
            for (uint32_t w = 0; w < valid_block_w && index_g_offset + w < per_core_N; ++w) {
                const uint32_t t = index_g_offset + w;
                const ckl::StridedTileRange input_range{.base = w, .row_stride = block_w};
                const ckl::StridedTileRange output_range{.base = index_b_offset + t, .row_stride = per_core_N};
                if (((split_written_tiles >> t) & 1U) == 0) {
                    ckl::eltwise_chain(
                        ckl::IterationShape::col(block_h),
                        ckl::CopyTile<x_strided_col_input>{dfb_x, input_range},
                        ckl::PackTile<out_strided_output>{dfb_out, output_range});
                    split_written_tiles |= (1U << t);
                } else {
                    ckl::eltwise_chain(
                        ckl::IterationShape::col(block_h),
                        ckl::BinaryFpu<ckl::BinaryFpuOp::Add, out_strided_col_input, x_strided_col_input>{
                            dfb_out, dfb_x, output_range, input_range},
                        ckl::PackTile<out_strided_output>{dfb_out, output_range});
                }
            }
#else
            for (uint32_t w = 0; w < block_w_curr; ++w) {
                const ckl::StridedTileRange input_range{.base = w, .row_stride = block_w};
                const ckl::StridedTileRange output_range{
                    .base = index_b_offset + index_g_offset + w, .row_stride = per_core_N};
                if (copy_or_add) {
                    ckl::eltwise_chain(
                        ckl::IterationShape::col(block_h),
                        ckl::CopyTile<x_strided_col_input>{dfb_x, input_range},
                        ckl::PackTile<out_strided_output>{dfb_out, output_range});
                } else {
                    ckl::eltwise_chain(
                        ckl::IterationShape::col(block_h),
                        ckl::BinaryFpu<ckl::BinaryFpuOp::Add, out_strided_col_input, x_strided_col_input>{
                            dfb_out, dfb_x, output_range, input_range},
                        ckl::PackTile<out_strided_output>{dfb_out, output_range});
                }

                // update group tile offset
                if (index_block_w >= block_w_curr - 1) {
                    index_block_w = 0;

                    if (group_reset_index == num_groups_per_reset - 1) {
                        copy_or_add = true;

                        group_reset_index = 0;
                    } else {
                        copy_or_add = false;

                        group_reset_index += 1;
                    }
                } else {
                    copy_or_add = true;
                    index_block_w += 1;
                }
            }
#endif
#else
            // in = in * negative_mask + x in one chain: the masked tile stays in DEST, so dfb_in is never
            // unpacked while a pack to it may still be in flight. x is valid only for the current group.
            dfb_in_negative_mask.wait_front(block_w);
            const ckl::StridedTileRange output_range{.base = index_b_offset + index_g_offset, .row_stride = per_core_N};
#ifdef GN_SPLIT_GROUPS
            // The segment's own tiles; an empty padding segment has none and leaves dfb_in as it is.
            const uint32_t out_block_w = std::min(valid_block_w, per_core_N - index_g_offset);
#else
            const uint32_t out_block_w = block_w_curr;
#endif
            if (out_block_w > 0) {
                // srcB alternates between the mask and x, so both inputs reconfigure it and the op inits
                // re-run per block; blocking the group's row runs them once per row instead of per tile.
                ckl::eltwise_chain(
                    ckl::IterationShape::grid(block_h, out_block_w).block_size(out_block_w),
                    ckl::BinaryFpu<
                        ckl::BinaryFpuOp::Mul,
                        in_strided_block_input,
                        ckl::input(
                            dfb_in_negative_mask_id,
                            ckl::BroadcastDim::Row,
                            ckl::WaitPolicy::None,
                            ckl::PopPolicy::None,
                            ckl::InputTileMapping::Row,
                            ckl::DataFormatReconfig::Enabled)>{dfb_in, dfb_in_negative_mask, output_range},
                    ckl::DestReuseBinary<
                        ckl::BinaryFpuOp::Add,
                        ckl::input(
                            dfb_x_id,
                            ckl::WaitPolicy::None,
                            ckl::PopPolicy::None,
                            ckl::InputTileMapping::Block,
                            ckl::DataFormatReconfig::Enabled,
                            ckl::TileAddressing::Strided),
                        ckl::DestReuseType::DEST_TO_SRCA>{
                        dfb_x, ckl::StridedTileRange{.base = 0u, .row_stride = block_w}},
                    ckl::PackTile<in_strided_output>{dfb_in, output_range});
            }
            dfb_in_negative_mask.pop_front(block_w);
#endif

            dfb_x.pop_front(block_hw);

            if constexpr (GROUP_SIZE_IS_POWER_OF_2) {
                if (row_offset == tile_width) {
                    index_g_offset += block_w;
                    row_offset = num_cols_per_group;

                } else {
                    index_g_offset += block_w_minus_one;
                    row_offset += num_cols_per_group;
                }
            } else if constexpr (GROUP_SIZE_SMALLER_THAN_TILE_W) {
                if (row_offset == tile_width) {
                    index_g_offset += block_w_minus_one;
                    row_offset = num_cols_per_group;

                } else if (row_offset > tile_width) {
                    index_g_offset += block_w_minus_one;
                    row_offset = row_offset + group_row_offset;

                } else {
                    row_offset += num_cols_per_group;
                }
            } else {
                if (row_offset >= tile_width) {
                    index_g_offset += full_tiles_per_group + 1;
                    row_offset = row_offset - tile_w_minux_group_size;
                } else {
                    row_offset += num_cols_per_group;
                    index_g_offset += full_tiles_per_group;
                }
            }

            group_start_offset += group_start_stride;
            if (group_start_offset >= tile_width) {
                group_start_offset -= tile_width;
            }
        }
        index_b_offset += num_tiles_per_batch;
    }

#ifndef FUSE_NEGATIVE_MASK
    dfb_out.push_back(per_core_MN);
#ifdef TILIZE_IN
    // Only the tilize path fills dfb_in (and waits on it above); without TILIZE_IN nothing was
    // pushed, so a pop would over-acknowledge and break the later gamma/beta waits on this DFB.
    dfb_in.pop_front(per_core_MN);
#endif

#else
    // nothing, for the negative mask implementation, dfb_in_id is the only dfb in use, and it already has the data
    // required for the rest of kernel.
#endif

#ifdef FUSE_GAMMA
#ifndef FUSE_NEGATIVE_MASK
    // fp32: reset both srcs so bf16 gamma isn't read through the normalization loop's fp32 format.
    if constexpr (enable_fp32_reconfig) {
        reconfig_data_format_srca(dfb_out_id);
        reconfig_data_format_srcb(dfb_gamma_id);
    }
    // Compute is dfb_out's reader in every config that gets here (out0 only for tile output with both
    // gamma and beta, see the program factory); wait for the normalized block it pushed above.
    dfb_out.wait_front(per_core_MN);
    ckl::mul<
        ckl::input(
            dfb_out_id,
            ckl::WaitPolicy::None,
            ckl::PopPolicy::AtEnd,
            ckl::InputTileMapping::Block,
            ckl::DataFormatReconfig::Disabled),
        ckl::input(
            dfb_gamma_id,
            ckl::BroadcastDim::Row,
            ckl::WaitPolicy::Upfront,
            ckl::PopPolicy::None,
            ckl::InputTileMapping::Row,
            ckl::DataFormatReconfig::Disabled),
        ckl::output(
            dfb_outgamma_id, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd, ckl::DataFormatReconfig::Disabled)>(
        ckl::IterationShape::grid(per_core_M, per_core_N), dfb_out, dfb_gamma, dfb_outgamma);
    dfb_outgamma.wait_front(per_core_MN);
#else
    // dfb_in has data required for gamma, so we do it inplace
    // fp32: see non-negative-mask branch above.
    if constexpr (enable_fp32_reconfig) {
        reconfig_data_format_srca(dfb_in_id);
        reconfig_data_format_srcb(dfb_gamma_id);
    }
    ckl::mul<
        ckl::input(dfb_in_id, ckl::WaitPolicy::Upfront, ckl::PopPolicy::PerTile, ckl::DataFormatReconfig::Disabled),
        ckl::input(
            dfb_gamma_id,
            ckl::BroadcastDim::Row,
            ckl::WaitPolicy::Upfront,
            ckl::PopPolicy::None,
            ckl::InputTileMapping::Row,
            ckl::DataFormatReconfig::Disabled),
        ckl::output(
            dfb_in_id, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, ckl::DataFormatReconfig::Disabled)>(
        ckl::IterationShape::grid(per_core_M, per_core_N), dfb_in, dfb_gamma, dfb_in);
#endif
#endif

#ifdef FUSE_BETA
#ifndef FUSE_NEGATIVE_MASK
    // fp32: reset both srcs so bf16 beta isn't read as fp32 (matters especially when do_gamma=false).
    if constexpr (enable_fp32_reconfig) {
        reconfig_data_format_srca(dfb_inbeta_id);
        reconfig_data_format_srcb(dfb_beta_id);
    }
#ifndef FUSE_GAMMA
    // Beta reads the normalized block straight from dfb_out (the gamma step waits on its own output
    // otherwise); wait for it, as the gamma step does.
    dfb_inbeta.wait_front(per_core_MN);
#endif
    ckl::add<
        ckl::input(
            dfb_inbeta_id,
            ckl::WaitPolicy::None,
            ckl::PopPolicy::AtEnd,
            ckl::InputTileMapping::Block,
            ckl::DataFormatReconfig::Disabled),
        ckl::input(
            dfb_beta_id,
            ckl::BroadcastDim::Row,
            ckl::WaitPolicy::Upfront,
            ckl::PopPolicy::None,
            ckl::InputTileMapping::Row,
            ckl::DataFormatReconfig::Disabled),
        ckl::output(
            dfb_outbeta_id, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd, ckl::DataFormatReconfig::Disabled)>(
        ckl::IterationShape::grid(per_core_M, per_core_N), dfb_inbeta, dfb_beta, dfb_outbeta);
    dfb_outbeta.wait_front(per_core_MN);
#if !defined(UNTILIZE_OUT) and defined(FUSE_GAMMA)
    // dfb_outbeta is out0 here, and compute is its only reader (see the program factory): drain the final
    // block so out0 is left balanced. Quasar needs an unpacker op between a wait and its pop (TEN-4746).
    dummy_unpack(dfb_outbeta_id);
    dfb_outbeta.pop_front(per_core_MN);
#endif
#else
    // dfb_in_id has data required for beta, so we do it inplace
    // fp32: see non-negative-mask branch above.
    if constexpr (enable_fp32_reconfig) {
        reconfig_data_format_srca(dfb_in_id);
        reconfig_data_format_srcb(dfb_beta_id);
    }
    ckl::add<
        ckl::input(dfb_in_id, ckl::WaitPolicy::Upfront, ckl::PopPolicy::PerTile, ckl::DataFormatReconfig::Disabled),
        ckl::input(
            dfb_beta_id,
            ckl::BroadcastDim::Row,
            ckl::WaitPolicy::Upfront,
            ckl::PopPolicy::None,
            ckl::InputTileMapping::Row,
            ckl::DataFormatReconfig::Disabled),
        ckl::output(
            dfb_in_id, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, ckl::DataFormatReconfig::Disabled)>(
        ckl::IterationShape::grid(per_core_M, per_core_N), dfb_in, dfb_beta, dfb_in);
#endif
#endif

    // Buffers that hold a value reused for the whole core's work are waited once (or re-waited) and
    // never popped inside the loops above; pop them here so they are left balanced. This mirrors the
    // cleanup the Welford variant of this kernel performs. The scaler wait is not in this
    // file: compute_kernel_lib::reduce waits one page on the buffer it is given as the scaler and
    // leaves it unpopped so that one pushed tile serves all of this kernel's reduce calls. Popping
    // it is left to this kernel.
    dfb_scaler.pop_front(1);
    // The all-ones tile is one tile the writer generates once into ones and this kernel re-waits
    // inside the loops above, so pop that one tile here.
    dfb_ones.pop_front(1);
    // With a row mask this kernel waits one more single-use tile near the top, the row-validity
    // tile. Pop it here under the same condition that gated that wait.
    if constexpr (has_row_mask) {
        dfb_rowvalid.pop_front(1);
    }
    // The writer pushes one global-reduce scaler tile on every core, but only the global reductions
    // on an mcast sender with more than one core wait on it. Wait and pop it on every core so the
    // buffer is left balanced; otherwise the writer's exit drain on Quasar waits forever for the
    // unread tile.
    dfb_scaler_global.wait_front(1);
    // Quasar needs an unpacker op between a wait and its pop (TEN-4746); this reads nothing.
    dummy_unpack(dfb_scaler_global_id);
    dfb_scaler_global.pop_front(1);
    dfb_eps.pop_front(1);
#ifdef FUSE_BETA
    dfb_beta.pop_front(per_core_N);
#endif
#ifdef FUSE_GAMMA
    dfb_gamma.pop_front(per_core_N);
#endif

#ifdef UNTILIZE_OUT
    // untilize - DEST capacity auto-detected
    compute_kernel_lib::untilize<
        per_core_N,
        dfb_untilize_in_id,
        dfb_untilize_out_id,
        compute_kernel_lib::untilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::untilize_config::WaitMode::WaitUpfront,
        compute_kernel_lib::untilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(
        dfb_untilize_in, dfb_untilize_out, per_core_M);
#endif
}
