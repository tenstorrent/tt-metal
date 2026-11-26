// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d_nhwc — compute kernel.
//
// Per unit (m_block, band, n_block):
//   for each K-block:  tilize_im2col_block  (tilize helper, run as matmul_block's PreKBlockFn)
//                      accumulate_matmul_block (matmul_block, LastBlockTarget::Interm, SubblockMajor,
//                                               InitMode::ShortAfterPreKBlock, KBlockInnerDimFn for
//                                               ragged tap groups / chunks / the bias block)
//   finish_output_block: reblock_and_untilize(cb_matmul_partials -> cb_output_rows)
//
// All CB lifecycles are owned by the helpers. cb_matmul_partials is passed as both the matmul's
// out_buf and interm_buf (share-buffer layout): its capacity is exactly one output block.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reblock_untilize_helpers.hpp"

namespace {

constexpr uint32_t cb_im2col_rows = get_named_compile_time_arg_val("cb_im2col_rows");
constexpr uint32_t cb_im2col_tiles = get_named_compile_time_arg_val("cb_im2col_tiles");
constexpr uint32_t cb_weight_tiles = get_named_compile_time_arg_val("cb_weight_tiles");
constexpr uint32_t cb_matmul_partials = get_named_compile_time_arg_val("cb_matmul_partials");
constexpr uint32_t cb_output_rows = get_named_compile_time_arg_val("cb_output_rows");

constexpr uint32_t block_m_tiles = get_named_compile_time_arg_val("block_m_tiles");
constexpr uint32_t block_n_tiles = get_named_compile_time_arg_val("block_n_tiles");
constexpr uint32_t block_k_tiles = get_named_compile_time_arg_val("block_k_tiles");
constexpr uint32_t k_block_taps = get_named_compile_time_arg_val("k_block_taps");
constexpr uint32_t k_block_chunk_tiles = get_named_compile_time_arg_val("k_block_chunk_tiles");
constexpr uint32_t num_taps = get_named_compile_time_arg_val("num_taps");
constexpr uint32_t tap_tiles = get_named_compile_time_arg_val("tap_tiles");
constexpr uint32_t chunks_per_tap = get_named_compile_time_arg_val("chunks_per_tap");
constexpr uint32_t num_tap_groups = get_named_compile_time_arg_val("num_tap_groups");
constexpr uint32_t num_k_blocks = get_named_compile_time_arg_val("num_k_blocks");
constexpr uint32_t out_subblock_h = get_named_compile_time_arg_val("out_subblock_h");
constexpr uint32_t out_subblock_w = get_named_compile_time_arg_val("out_subblock_w");
constexpr bool packer_l1_acc = get_named_compile_time_arg_val("packer_l1_acc") != 0;

constexpr uint32_t in0_num_subblocks = block_m_tiles / out_subblock_h;
constexpr uint32_t in1_num_subblocks = block_n_tiles / out_subblock_w;
constexpr uint32_t num_main_k_blocks = num_tap_groups * chunks_per_tap;

// tilize_im2col_block: block_m_tiles * k_block_taps panels of k_block_chunk_tiles tiles each, in
// (tile-row, tap) order, so the tilized K-block is tile-row-major with row stride block_k_tiles.
struct TilizeIm2colBlock {
    ALWI void operator()(uint32_t /*block*/, uint32_t /*num_blocks*/, bool /*is_last*/) const {
        compute_kernel_lib::tilize<k_block_chunk_tiles, cb_im2col_rows, cb_im2col_tiles>(block_m_tiles * k_block_taps);
    }
};

// Real FMA steps of K-block `block`: ragged last tap group / last chunk; 1 for the bias block.
struct ConvKBlockInnerDim {
    ALWI uint32_t operator()(uint32_t block, uint32_t /*block_k*/) const {
        if (block >= num_main_k_blocks) {
            return 1;  // bias K-block: ones column x bias tile-row
        }
        const uint32_t tap_group = block / chunks_per_tap;
        const uint32_t chunk = block - tap_group * chunks_per_tap;
        const uint32_t taps_left = num_taps - tap_group * k_block_taps;
        const uint32_t real_taps = taps_left < k_block_taps ? taps_left : k_block_taps;
        const uint32_t chunk_left = tap_tiles - chunk * k_block_chunk_tiles;
        const uint32_t real_chunk = chunk_left < k_block_chunk_tiles ? chunk_left : k_block_chunk_tiles;
        return real_taps * real_chunk;
    }
};

}  // namespace

void kernel_main() {
    const uint32_t num_units = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_im2col_tiles, cb_weight_tiles, cb_matmul_partials);

    CircularBuffer im2col_tiles_buf(cb_im2col_tiles);
    CircularBuffer weight_buf(cb_weight_tiles);
    CircularBuffer partials_buf(cb_matmul_partials);
    CircularBuffer output_rows_buf(cb_output_rows);

    using namespace compute_kernel_lib;
    constexpr auto shape = MatmulBlockShape::of(
        in0_num_subblocks, in1_num_subblocks, out_subblock_h, out_subblock_w, block_k_tiles, num_k_blocks);

    for (uint32_t unit = 0; unit < num_units; ++unit) {
        matmul_block<
            /*transpose=*/false,
            packer_l1_acc,
            LastBlockTarget::Interm,
            OutputCBLayout::SubblockMajor,
            matmul_config::InitMode::ShortAfterPreKBlock,
            InputPolicy::WaitAndPopPerKBlock,
            InputPolicy::WaitAndPopPerKBlock,
            NoPostCompute,
            TilizeIm2colBlock,
            NoPostKBlock,
            0,
            ConvKBlockInnerDim>(
            im2col_tiles_buf,
            weight_buf,
            partials_buf,
            partials_buf,
            shape,
            NoPostCompute{},
            TilizeIm2colBlock{},
            block_n_tiles,
            0,
            NoPostKBlock{},
            ConvKBlockInnerDim{});

        reblock_and_untilize<out_subblock_w, block_n_tiles>(
            in0_num_subblocks,
            in1_num_subblocks,
            out_subblock_h * out_subblock_w,
            out_subblock_h,
            partials_buf,
            output_rows_buf);
    }
}
