// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// per_token_cast_back: out = cast(input_e4m3) * scale, where scale is one fp32
// scalar per token (row) per 128-wide block. A 128-element block spans
// 4 consecutive 32x32 tiles; within any tile the scale is a per-row scalar (constant across columns),
// so we broadcast it with mul_tiles_bcast_cols (BroadcastType::COL = filled column 0, per notes §6).
//
// The reader builds one bcast operand tile in scale_bcast_fp32 with column 0 = scale[:, block_idx]
// (face-aware). There is no in-kernel column-shift LLK on Blackhole (notes §6), so the per-block
// column selection lives in the reader's data layout, not a shift here.
//
// DFB naming: *_fp32 buffers always hold fp32, *_bf16 buffers always hold bf16; buffers whose format
// follows the datapath/output (in_tile, out) carry no suffix and are reused across both paths.
//
// Per block = tile_h rows x 128 cols = 4 tiles for default 32-wide tiles.
// fp32 datapath:
//   Phase 1: cast fp8 (e4m3) rm -> fp32 rm
//   Phase 2: tilize fp32 rm -> fp32 tiles
//   Phase 3: multiply by fp32 broadcast scale and untilize to output
// bf16 datapath (NARROW_SCALES_TO_BF16 define):
//   Phase 1: tilize casts fp8 (e4m3) rm -> bf16 tiles
//   Phase 2: cast fp32 scale -> bf16 (packer) so SrcB matches the bf16 SrcA
//   Phase 3: multiply by bf16 broadcast scale and untilize to output
//
// num_blocks source (TOKEN_COUNT_AWARE define):
//   * plain             : passed as a runtime arg.
//   * token_count_aware : delivered by the reader via the loop_count mailbox (read_tile_value
//                         distributes the UNPACK read to MATH/PACK so all three threads agree).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/bcast.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    DataflowBuffer dfb_input_e4m3(dfb::input_e4m3);
    // reused: tilized input feeding the multiply; format follows the datapath (fp32 or bf16).
    DataflowBuffer dfb_in_tile(dfb::in_tile);
    // fp32: raw scale (column 0) from the reader, always fp32.
    DataflowBuffer dfb_scale_bcast_fp32(dfb::scale_bcast_fp32);
    // reused: row-major output; format follows output_dtype (bf16 or fp32).
    DataflowBuffer dfb_out(dfb::out);
    // Tile dims from the tensor's tile spec.
    constexpr uint32_t tile_h = get_arg(args::tile_h);
    constexpr uint32_t tile_w = get_arg(args::tile_w);
#ifdef NARROW_SCALES_TO_BF16
    // The datapath runs in bf16 (HiFi2): tilize decodes e4m3 straight into bf16 tiles and the fp32
    // scale is narrowed to bf16 (packer -> scale_bcast_bf16) so the multiply's SrcB matches SrcA.
    DataflowBuffer dfb_scale_bcast_bf16(dfb::scale_bcast_bf16);
    // The multiply reads whichever scale matches the datapath format.
    constexpr uint32_t scale_mul_dfb = dfb::scale_bcast_bf16;
#else
    // copy-decoded e4m3 -> fp32 row-major block (fp32 datapath only).
    DataflowBuffer dfb_in_rm_fp32(dfb::in_rm_fp32);
    constexpr uint32_t scale_mul_dfb = dfb::scale_bcast_fp32;
#endif
    constexpr uint32_t block_w = 128;                // BlockW
    constexpr uint32_t block_wt = block_w / tile_w;  // BlockWt
    constexpr uint32_t block_ht = 1;                 // BlockHt
    constexpr uint32_t tiles_per_block = block_ht * block_wt;

    constexpr uint32_t IDST0 = 0;

    compute_kernel_hw_startup(dfb::input_e4m3, dfb::out);

#ifdef TOKEN_COUNT_AWARE
    // num_blocks is computed by the reader and delivered via the loop-count mailbox.
    DataflowBuffer dfb_loop_count(dfb::loop_count);
    dfb_loop_count.wait_front(1);
    uint32_t num_blocks = dfb_loop_count.read_tile_value(0, 0);
    dfb_loop_count.pop_front(1);
#else
    uint32_t num_blocks = get_arg(args::num_blocks);  // tile_h x 128 blocks for this core
#endif

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        {
#ifdef NARROW_SCALES_TO_BF16
            // ----- Phase 1 (bf16): tilize casts e4m3 straight into bf16 tiles -----
            compute_kernel_lib::tilize<tiles_per_block, dfb::input_e4m3, dfb::in_tile>(
                dfb_input_e4m3, dfb_in_tile, block_ht);

            // ----- Phase 2 (bf16): cast fp32 scale -> bf16 -----
            // Packer narrows the fp32 scale to bf16 so the multiply's SrcB matches SrcA.
            reconfig_data_format_srca(dfb::scale_bcast_fp32);
            pack_reconfig_data_format(dfb::scale_bcast_bf16);
            copy_init(dfb::scale_bcast_fp32);
            dfb_scale_bcast_fp32.wait_front(block_ht);
            dfb_scale_bcast_bf16.reserve_back(block_ht);
            tile_regs_acquire();
            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
            copy_tile(dfb::scale_bcast_fp32, 0, IDST0);
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(IDST0, dfb::scale_bcast_bf16);
            tile_regs_release();
            dfb_scale_bcast_bf16.push_back(block_ht);
            dfb_scale_bcast_fp32.pop_front(block_ht);
#else
            // ----- Phase 1: cast e4m3 -> fp32 -----
            // tilize cannot cast e4m3 into a fp32 rm as done for bf16 datapath
            reconfig_data_format_srca(dfb::input_e4m3);
            pack_reconfig_data_format(dfb::in_rm_fp32);
            copy_init(dfb::input_e4m3);
            // One input_e4m3 page is one 32x32 row-major tile. A 128-wide block contains
            // tiles_per_block such pages.
            for (uint32_t s = 0; s < tiles_per_block; ++s) {
                dfb_input_e4m3.wait_front(1);
                dfb_in_rm_fp32.reserve_back(1);
                tile_regs_acquire();
                tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
                copy_tile(dfb::input_e4m3, 0, IDST0);
                tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(IDST0, dfb::in_rm_fp32);
                tile_regs_release();
                dfb_in_rm_fp32.push_back(1);
                dfb_input_e4m3.pop_front(1);
            }

            // ----- Phase 2: tilize -----
            compute_kernel_lib::tilize<tiles_per_block, dfb::in_rm_fp32, dfb::in_tile>(
                dfb_in_rm_fp32, dfb_in_tile, block_ht);
#endif

            // ----- Phase 3: multiply by broadcast scale and untilize to output -----
            // mul writes all tiles_per_block(=4) tiles into DEST, and pack_untilize_dest untilizes them
            // to the row-major output in the packer, avoiding a separate output-tile L1 round-trip. In
            // 32-bit DEST (fp32_dest_acc), the half-sync pack-untilize block cap is 4 tiles = one block.
            reconfig_data_format(dfb::in_tile, scale_mul_dfb);
            mul_bcast_cols_init(dfb::in_tile, scale_mul_dfb);
            pack_untilize_dest_init<tiles_per_block, tiles_per_block>(dfb::out);
            dfb_in_tile.wait_front(tiles_per_block);
#ifdef NARROW_SCALES_TO_BF16
            dfb_scale_bcast_bf16.wait_front(block_ht);
#else
            dfb_scale_bcast_fp32.wait_front(block_ht);
#endif
            dfb_out.reserve_back(tiles_per_block);
            tile_regs_acquire();
            for (uint32_t k = 0; k < block_wt; ++k) {
                mul_tiles_bcast_cols(dfb::in_tile, scale_mul_dfb, k, 0, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<tiles_per_block>(dfb::out);
            tile_regs_release();
            dfb_out.push_back(tiles_per_block);
            dfb_in_tile.pop_front(tiles_per_block);
#ifdef NARROW_SCALES_TO_BF16
            dfb_scale_bcast_bf16.pop_front(block_ht);
#else
            dfb_scale_bcast_fp32.pop_front(block_ht);
#endif
            pack_untilize_uninit(dfb::out);
        }
    }
}
