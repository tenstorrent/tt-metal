// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * @file layernorm_compute_utils.h
 * @brief Utility functions for the layernorm compute kernels (tilize/untilize).
 */

#pragma once

#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/operations/normalization/kernel_util/generic/blocked_range.h"

#ifdef TILIZE_IN
#include "api/compute/tilize.h"
#endif  // TILIZE_IN

#ifdef UNTILIZE_OUT
#include "api/compute/pack_untilize.h"
#endif  // UNTILIZE_OUT

#ifdef TILIZE_IN
/*
 * Read 1 row-major block from dfb_in_rm, tilize it and write to dfb_in
 */
template <typename Block, typename DFBInRm, typename DFBIn>
ALWI void tilize_row_major_block(DFBInRm& dfb_in_rm, DFBIn& dfb_in, const uint32_t block_size, const Block& block) {
    reconfig_data_format(dfb_in_rm.get_id(), dfb_in_rm.get_id());
    pack_reconfig_data_format(dfb_in.get_id());

    tilize_init(dfb_in_rm.get_id(), block_size, dfb_in.get_id());
    dfb_in_rm.wait_front(block.full_block_size());
    dfb_in.reserve_back(block.full_block_size());

    tilize_block(dfb_in_rm.get_id(), block.full_block_size(), dfb_in.get_id());
    dfb_in.push_back(block.full_block_size());
    dfb_in_rm.pop_front(block.full_block_size());

    tilize_uninit(dfb_in_rm.get_id(), dfb_in.get_id());
}

/*
 * Tilize all blocks of ROW_MAJOR input from dfb_in_rm into dfb_in (batch mode).
 * tilize_init and tilize_uninit wrap the full block loop; tilize_block is called per block.
 * Leaves SrcA/SrcB on dfb_in_rm and PACK on dfb_in. The caller sets both for its next op with
 * reconfig_data_format / pack_reconfig_data_format plus that op's short init.
 */
template <uint32_t block_size, typename DFBInRm, typename DFBIn>
ALWI void tilize_all_blocks_to_dfb(DFBInRm& dfb_in_rm, DFBIn& dfb_in, const uint32_t Wt) {
    reconfig_data_format(dfb_in_rm.get_id(), dfb_in_rm.get_id());
    pack_reconfig_data_format(dfb_in.get_id());
    tilize_init(dfb_in_rm.get_id(), block_size, dfb_in.get_id());
    for (auto block : norm::kernel_util::generic::blocks(Wt, block_size)) {
        dfb_in_rm.wait_front(block.full_block_size());
        dfb_in.reserve_back(block.full_block_size());
        tilize_block(dfb_in_rm.get_id(), block.full_block_size(), dfb_in.get_id());
        dfb_in.push_back(block.full_block_size());
        dfb_in_rm.pop_front(block.full_block_size());
    }
    tilize_uninit(dfb_in_rm.get_id(), dfb_in.get_id());
}
#endif

#ifdef UNTILIZE_OUT

/*
 * Read 1 tiled block from dfb_out, pack it and write to dfb_out_rm as row-major block
 */
template <typename Block, uint32_t block_size, typename DFBOut, typename DFBOutRm>
ALWI void untilize_row_major_block(DFBOut& dfb_out, DFBOutRm& dfb_out_rm, const Block& block) {
    reconfig_data_format(dfb_out.get_id(), dfb_out.get_id());  // Handle fp32_dest_acc_en=True cases

    pack_untilize_init<block_size, block_size>(dfb_out.get_id(), dfb_out_rm.get_id());
    dfb_out.wait_front(block.full_block_size());
    dfb_out_rm.reserve_back(block.full_block_size());
    pack_untilize_block<block_size, block_size>(dfb_out.get_id(), 1, dfb_out_rm.get_id());
    dfb_out_rm.push_back(block.full_block_size());
    dfb_out.pop_front(block.full_block_size());
    pack_untilize_uninit(dfb_out_rm.get_id());
}

/*
 * Pack-untilize all blocks from dfb_out into dfb_out_rm as row-major.
 */
template <uint32_t block_size, typename DFBOut, typename DFBOutRm>
ALWI void untilize_all_blocks_from_dfb(DFBOut& dfb_out, DFBOutRm& dfb_out_rm, const uint32_t Wt) {
    // If fp32_dest_acc_en=True and dtype == bfloat16, then intermediate buffers were set to float32 while output is set
    // to bfloat16. To prevent data corruption, we reconfig data format
    reconfig_data_format(dfb_out.get_id(), dfb_out.get_id());
    pack_untilize_init<block_size, block_size>(dfb_out.get_id(), dfb_out_rm.get_id());
    for (auto block : norm::kernel_util::generic::blocks(Wt, block_size)) {
        dfb_out.wait_front(block.full_block_size());
        dfb_out_rm.reserve_back(block.full_block_size());
        pack_untilize_block<block_size, block_size>(dfb_out.get_id(), 1, dfb_out_rm.get_id());
        dfb_out_rm.push_back(block.full_block_size());
        dfb_out.pop_front(block.full_block_size());
    }
    pack_untilize_uninit(dfb_out_rm.get_id());
}
#endif

#ifdef FP32_SFPU_AFFINE
#include "api/compute/sfpu_binary_bcast.h"

/*
 * Apply exact FP32 SFPU affine `(x * gamma + beta)` across `block_size` tiles from `src_dfb`
 * into `out_dfb`. Callers handle wait_front / reserve_back / pop_front / push_back and
 * pack_reconfig_data_format(out_dfb). `param_index(tile_in_block)` maps the local tile index
 * to the gamma/beta tile index (local for streaming large-tensor, global for row-cached compact).
 */
template <typename ParamIndexFn>
ALWI void apply_fp32_sfpu_gamma_beta_affine_block(
    uint32_t src_dfb,
    uint32_t gamma_dfb,
    uint32_t beta_dfb,
    uint32_t out_dfb,
    uint32_t block_size,
    ParamIndexFn&& param_index) {
    constexpr uint32_t data_dst = 0;
    constexpr uint32_t gamma_dst = 1;
    constexpr uint32_t beta_dst = 2;
    reconfig_data_format_srca(src_dfb);
    copy_init(src_dfb);
    sfpu_mul_bcast_row_init();
    for (uint32_t tile_in_block = 0; tile_in_block < block_size; ++tile_in_block) {
        const uint32_t param_tile = param_index(tile_in_block);
        tile_regs_acquire();
        copy_tile(src_dfb, tile_in_block, data_dst);
        reconfig_data_format_srca(src_dfb, gamma_dfb);
        copy_init(gamma_dfb);
        copy_tile(gamma_dfb, param_tile, gamma_dst);
        reconfig_data_format_srca(gamma_dfb, beta_dfb);
        copy_init(beta_dfb);
        copy_tile(beta_dfb, param_tile, beta_dst);
        sfpu_mul_bcast_row(data_dst, gamma_dst);
        sfpu_add_bcast_row(data_dst, beta_dst);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(data_dst, out_dfb);
        tile_regs_release();
        reconfig_data_format_srca(beta_dfb, src_dfb);
        copy_init(src_dfb);
    }
}

/*
 * Apply exact FP32 SFPU single-parameter affine (`x * gamma` when `IsGamma == true`, else
 * `x + beta`) two tiles at a time across `block_size` tiles from `src_dfb` into `out_dfb`.
 */
template <bool IsGamma, typename ParamIndexFn>
ALWI void apply_fp32_sfpu_single_affine_block(
    uint32_t src_dfb, uint32_t param_dfb, uint32_t out_dfb, uint32_t block_size, ParamIndexFn&& param_index) {
    constexpr uint32_t data0_dst = 0;
    constexpr uint32_t data1_dst = 1;
    constexpr uint32_t param0_dst = 2;
    constexpr uint32_t param1_dst = 3;
    reconfig_data_format_srca(src_dfb);
    copy_init(src_dfb);
    if constexpr (IsGamma) {
        sfpu_mul_bcast_row_init();
    } else {
        sfpu_add_bcast_row_init();
    }
    for (uint32_t tile_in_block = 0; tile_in_block < block_size; tile_in_block += 2) {
        const bool has_second_tile = tile_in_block + 1 < block_size;
        tile_regs_acquire();
        copy_tile(src_dfb, tile_in_block, data0_dst);
        if (has_second_tile) {
            copy_tile(src_dfb, tile_in_block + 1, data1_dst);
        }
        reconfig_data_format_srca(src_dfb, param_dfb);
        copy_init(param_dfb);
        copy_tile(param_dfb, param_index(tile_in_block), param0_dst);
        if (has_second_tile) {
            copy_tile(param_dfb, param_index(tile_in_block + 1), param1_dst);
        }
        if constexpr (IsGamma) {
            sfpu_mul_bcast_row(data0_dst, param0_dst);
            if (has_second_tile) {
                sfpu_mul_bcast_row(data1_dst, param1_dst);
            }
        } else {
            sfpu_add_bcast_row(data0_dst, param0_dst);
            if (has_second_tile) {
                sfpu_add_bcast_row(data1_dst, param1_dst);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(data0_dst, out_dfb);
        if (has_second_tile) {
            pack_tile(data1_dst, out_dfb);
        }
        tile_regs_release();
        reconfig_data_format_srca(param_dfb, src_dfb);
        copy_init(src_dfb);
    }
}
#endif
