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
// RM output: cb_matmul_partials is passed as both the matmul's out_buf and interm_buf (share-buffer
// layout, capacity one output block), then reblock_and_untilize -> cb_output_rows.
// TILE output: LastBlockTarget::Out + TileRowMajor straight into cb_output_rows (tile pages, output
// format), cb_matmul_partials stays the spill/reload interm; no untilize.
// TILE input (R12): on a unit that refills the R1 window, the K-block-0 pre-hook first untilizes
// the fill's input tile-blocks (cb_input_tiles -> cb_input_rows, window format) for the reader to
// place into the window; the block count comes from conv2d_nhwc_common.hpp (shared with the reader).
// Packer L1 accumulation (lamp L1, PACKER_L1_ACC): K-blocks accumulate in place in
// cb_matmul_partials (fp32 under fp32 DEST) instead of spill + reload; the helper arms the packer's
// L1 acc only at its own packs and never disarms it, so the pre-K-block hook and the unit tail
// disarm it before any non-matmul pack (tilize / untilize / reblock_and_untilize).
// ReLU: packer ReLU on the final pack only — the K-block spills, the input untilize and the im2col
// tilize must not be clamped, so it is not LastBlockTarget::OutWithRelu (which arms the packer ReLU
// before the last K-block's pre-hook tilize and never disarms it). TILE out: armed from the
// last-block post-compute hook (just before each output pack), disarmed after the unit. RM out:
// armed around reblock_and_untilize. All CB lifecycles are owned by the helpers.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reblock_untilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/fullk_row_stream/op/kernels/conv2d_nhwc_common.hpp"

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
constexpr bool in_tiled = get_named_compile_time_arg_val("in_tiled") != 0;
constexpr bool out_tiled = get_named_compile_time_arg_val("out_tiled") != 0;
constexpr bool fuse_relu = get_named_compile_time_arg_val("fuse_relu") != 0;
constexpr uint32_t cb_input_tiles = get_named_compile_time_arg_val("cb_input_tiles");
constexpr uint32_t cb_input_rows = get_named_compile_time_arg_val("cb_input_rows");
constexpr uint32_t in_ct_block = get_named_compile_time_arg_val("in_ct_block");
// Tile-direct (host regime "tiles"): the reader delivers the A tiles themselves; no untilize / tilize.
constexpr bool tile_direct = get_named_compile_time_arg_val("tile_direct") != 0;

// fullk_row_stream: one matmul block = m_sub_tiles tile-rows of the unit; m_subs blocks per unit.
constexpr uint32_t m_sub_tiles = get_named_compile_time_arg_val("m_sub_tiles");
constexpr uint32_t m_subs = block_m_tiles / m_sub_tiles;
static_assert(m_subs * m_sub_tiles == block_m_tiles && m_sub_tiles % out_subblock_h == 0, "m_sub_tiles");
constexpr uint32_t in0_num_subblocks = m_sub_tiles / out_subblock_h;
constexpr bool weight_once = get_named_compile_time_arg_val("weight_resident") != 0 && num_k_blocks == 1;  // see reader
constexpr auto in1_policy = weight_once ? compute_kernel_lib::InputPolicy::WaitAndRetainOnLastBlock
                                        : compute_kernel_lib::InputPolicy::WaitAndPopPerKBlock;
constexpr uint32_t im2col_rows_depth = get_named_compile_time_arg_val("im2col_rows_depth");
constexpr uint32_t steps_per_unit = m_subs * num_k_blocks;
// Steps of the unit still ahead when the next fill is untilized (host knob, <= im2col_rows_depth).
constexpr uint32_t lookahead_steps = get_named_compile_time_arg_val("lookahead_steps");
static_assert(lookahead_steps <= im2col_rows_depth, "the reader must be able to push the unit's tail");
constexpr uint32_t lookahead_step = steps_per_unit > lookahead_steps ? steps_per_unit - lookahead_steps : 0;
constexpr uint32_t in1_num_subblocks = block_n_tiles / out_subblock_w;
constexpr uint32_t num_main_k_blocks = num_tap_groups * chunks_per_tap;

// tilize_im2col_block: block_m_tiles * k_block_taps panels of k_block_chunk_tiles tiles each, in
// (tile-row, tap) order, so the tilized K-block is tile-row-major with row stride block_k_tiles.
// With TILE input, K-block 0 of a window-refilling unit first runs untilize_window_tiles.
// Lookahead: the fill of the NEXT unit is untilized before this unit's last K-block (the reader issues
// that fill right after pushing this unit's last gather, so its placement and the next unit's first
// gather then overlap this unit's last matmul instead of following it).
struct TilizeIm2colBlock {
    uint32_t window_tile_blocks = 0;  // this unit's own fill (first unit of the core only)
    uint32_t next_tile_blocks = 0;    // the next unit's fill, untilized before the last K-block
    bool first_sub = true;            // matmul block 0 of the unit (its K-block 0 takes the fill)
    uint32_t sub = 0;                 // matmul block index within the unit
    ALWI void operator()(uint32_t block, uint32_t /*num_blocks*/, bool /*is_last*/) const {
        if constexpr (packer_l1_acc) {
            // The helper leaves the packer's L1 accumulation armed after a K-block's spill (it
            // only re-sets it at its own packs), so the tilize / untilize packs below would add
            // onto stale CB contents. Disarm it; the helper re-arms it for the next spill.
            pack_reconfig_l1_acc(0);
        }
        if constexpr (in_tiled && !tile_direct) {
            if (first_sub && block == 0 && window_tile_blocks > 0) {
                MaybeDeviceZoneScope("c_untilize_fill");
                compute_kernel_lib::untilize<in_ct_block, cb_input_tiles, cb_input_rows>(window_tile_blocks);
            }
            // Earliest legal point: the reader can push the unit's last A block (and then start the
            // next fill) once compute has popped all but im2col_rows_depth of the unit's A blocks.
            if (sub * num_k_blocks + block == lookahead_step && next_tile_blocks > 0) {
                MaybeDeviceZoneScope("c_untilize_fill");
                compute_kernel_lib::untilize<in_ct_block, cb_input_tiles, cb_input_rows>(next_tile_blocks);
            }
        }
        if constexpr (!tile_direct) {
            MaybeDeviceZoneScope("c_tilize");
            compute_kernel_lib::tilize<k_block_chunk_tiles, cb_im2col_rows, cb_im2col_tiles>(
                m_sub_tiles * k_block_taps);
        }
    }
};

// Last-K-block hook (runs before each output-subblock pack; the PACK() bodies execute in order on
// the packer thread). TILE output only: arms the packer ReLU, and with a 16-bit DEST re-points the
// packer at the output format — the helper's last-block swap from the interm format to out_buf's
// is gated on fp32 DEST / L1 acc, and here out (e.g. bfloat8_b) may differ from the bf16 partials.
struct TileOutputPackPrep {
    ALWI void operator()(uint32_t /*out_subblock_num_tiles*/) const {
        if constexpr (!compute_kernel_lib::get_fp32_dest_acc_enabled()) {
            pack_reconfig_data_format(cb_output_rows);
        }
        if constexpr (fuse_relu) {
            pack_relu_config(ReluConfig::zero());
        }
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
    [[maybe_unused]] const uint32_t first_unit = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_im2col_tiles, cb_weight_tiles, cb_matmul_partials);

    CircularBuffer im2col_tiles_buf(cb_im2col_tiles);
    CircularBuffer weight_buf(cb_weight_tiles);
    CircularBuffer partials_buf(cb_matmul_partials);
    CircularBuffer output_rows_buf(cb_output_rows);

    using namespace compute_kernel_lib;
    constexpr auto shape = MatmulBlockShape::of(
        in0_num_subblocks, in1_num_subblocks, out_subblock_h, out_subblock_w, block_k_tiles, num_k_blocks);

    for (uint32_t us = 0; us < num_units * m_subs; ++us) {
        const uint32_t u = us / m_subs;
        const uint32_t sub = us - u * m_subs;
        MaybeDeviceZoneScope("c_unit");
        TilizeIm2colBlock pre_k_block{};
        pre_k_block.first_sub = sub == 0;
        pre_k_block.sub = sub;
        if constexpr (in_tiled && !tile_direct) {
            auto fill_blocks = [&](uint32_t local) -> uint32_t {
                const uint32_t unit = first_unit + local;
                if (local >= num_units || !conv2d_nhwc::unit_fills_window(unit, local)) {
                    return 0;
                }
                const auto mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(unit));
                return conv2d_nhwc::fill_tiles(conv2d_nhwc::fill_extent(mb)).count;
            };
            if (u == 0) {
                pre_k_block.window_tile_blocks = fill_blocks(0);
            }
            pre_k_block.next_tile_blocks = fill_blocks(u + 1);
        }
        if constexpr (out_tiled) {
            matmul_block<
                /*transpose=*/false,
                packer_l1_acc,
                LastBlockTarget::Out,
                OutputCBLayout::TileRowMajor,
                matmul_config::InitMode::ShortAfterPreKBlock,
                InputPolicy::WaitAndPopPerKBlock,
                in1_policy,
                TileOutputPackPrep,
                TilizeIm2colBlock,
                NoPostKBlock,
                0,
                ConvKBlockInnerDim>(
                im2col_tiles_buf,
                weight_buf,
                output_rows_buf,
                partials_buf,
                shape,
                TileOutputPackPrep{},
                pre_k_block,
                block_n_tiles,
                0,
                NoPostKBlock{},
                ConvKBlockInnerDim{});
            if constexpr (packer_l1_acc) {
                pack_reconfig_l1_acc(0);
            }
            if constexpr (fuse_relu) {
                pack_relu_config(ReluConfig::none());
            }
        } else {
            matmul_block<
                /*transpose=*/false,
                packer_l1_acc,
                LastBlockTarget::Interm,
                OutputCBLayout::SubblockMajor,
                matmul_config::InitMode::ShortAfterPreKBlock,
                InputPolicy::WaitAndPopPerKBlock,
                in1_policy,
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
                pre_k_block,
                block_n_tiles,
                0,
                NoPostKBlock{},
                ConvKBlockInnerDim{});
            if constexpr (packer_l1_acc) {
                pack_reconfig_l1_acc(0);
            }

            if constexpr (fuse_relu) {
                pack_relu_config(ReluConfig::zero());
            }
            reblock_and_untilize<out_subblock_w, block_n_tiles>(
                in0_num_subblocks,
                in1_num_subblocks,
                out_subblock_h * out_subblock_w,
                out_subblock_h,
                partials_buf,
                output_rows_buf);
            if constexpr (fuse_relu) {
                pack_relu_config(ReluConfig::none());
            }
        }
    }
    if constexpr (weight_once) {
        if (num_units > 0) {
            cb_pop_front(cb_weight_tiles, block_k_tiles * block_n_tiles);  // the retained resident weights
        }
    }
}
