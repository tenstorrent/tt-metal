// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// per_token_cast_to_fp8, step 5: out = cast(input / scale) to e4m3, scale = clamp(amax,1e-4)/448
// per 128-element block.
//
// Per block = tile_h rows x 128 cols = 4 tiles for default 32-wide tiles:
//   Phase 1: cb_in -> cb_tile: tilize (ROW_MAJOR input) or copy (INPUT_TILE_LAYOUT: input already tiled).
//   Phase 2: compute per-row amax over the 128-element block, clamp(>=1e-4), multiply by 1/448
//            -> scale (col 0) -> cb_scale_tiles. recip(scale) -> 1/scale -> cb_inv_scale_tiles.
//   Phase 3: divide (cb_tile * bcast_col(cb_inv_scale_tiles)) into DST, round to e4m3 precision (nearest
//            even) in DST, then pack_untilize_dest straight to cb_output_e4m3 -- fused divide+untilize, no
//            cb_out_tile round-trip. The packer truncates fp32 -> e4m3 toward zero, so the rounding must
//            happen before it: truncation shrinks every magnitude by ~4% on average, a one-sided bias.
// The writer extracts column 0 of cb_scale_tiles into the scale output [..., M, H/128].
//
// fp32_dest_acc_en=True (required for e4m3 on Blackhole; also gives fp32 reduce/divide precision).

#include "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/per_token_cast_to_fp8/device/kernels/compute/fp8_block_quant.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_in_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_tile_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(2);
    CircularBuffer cb_scaler(cb_scaler_id);
    constexpr uint32_t cb_abs_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_scale_tiles_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_inv_scale_tiles_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_output_e4m3_id = get_compile_time_arg_val(6);
    constexpr uint32_t clamp_min_bits = get_compile_time_arg_val(7);
    constexpr uint32_t clamp_max_bits = get_compile_time_arg_val(8);
    constexpr uint32_t inv_448_bits = get_compile_time_arg_val(9);

    // Tile width from the tensor's tile spec.
    constexpr uint32_t block_w = 128;  // BlockW
    constexpr uint32_t tile_w = get_compile_time_arg_val(10);
    constexpr bool round_scale_to_power_of_two = get_compile_time_arg_val(11) != 0;
    constexpr uint32_t block_wt = block_w / tile_w;  // BlockWt (BlockHt = 1)

    uint32_t num_blocks = get_arg_val<uint32_t>(0);  // tile_h x 128 blocks for this core

    // Configure the unpacker hw on the fp32 reduce/abs operand so num_faces / tile dims are full
    // (4 faces). Configuring on a bf16 cb_in instead leaves the fp32 reduce reading only 2 faces
    // (within-tile column reduce sees cols 0-15) for bf16 input; tilize_init re-inits for cb_in.
    compute_kernel_hw_startup(cb_abs_id, cb_output_e4m3_id);
    cb_scaler.wait_front(1);  // reader-filled 1.0 scaler, reused for every reduce

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        // ----- Phase 1: get input tiles into fp32 cb_tile -----
#ifdef INPUT_TILE_LAYOUT
        // TILE input is already tiled, so copy instead of tilize.
        fp8_block_quant::copy_block_to_fp32<cb_in_id, cb_tile_id, block_wt>();
#else
        // ROW_MAJOR input: tilize the row-major block into tiles.
        compute_kernel_lib::tilize<block_wt, cb_in_id, cb_tile_id>(1);
#endif
        // ----- Phases 2-3: scale, divide, round, untilize to e4m3 -----
        fp8_block_quant::quantize_block<
            cb_tile_id,
            cb_scaler_id,
            cb_abs_id,
            cb_scale_tiles_id,
            cb_inv_scale_tiles_id,
            cb_output_e4m3_id,
            block_wt,
            clamp_min_bits,
            clamp_max_bits,
            inv_448_bits,
            round_scale_to_power_of_two>();
    }
}
