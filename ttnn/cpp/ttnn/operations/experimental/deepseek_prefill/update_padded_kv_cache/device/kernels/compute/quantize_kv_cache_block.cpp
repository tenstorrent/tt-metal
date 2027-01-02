// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quantizing scaled-FP8 cache write. A work unit is one 32-token tile row by one 128-wide latent block:
// copy the BF16 latent tiles to fp32, quantize them to e4m3 rows plus a scale tile (fp8_block_quant.hpp),
// and on the row's first block untilize any BF16 RoPE tiles. The writer places the fields
// into the packed cache rows.

#include <cstdint>

#include "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/per_token_cast_to_fp8/device/kernels/compute/fp8_block_quant.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_in_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_tile_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_abs_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_scale_tiles_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_inv_scale_tiles_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_output_e4m3_id = get_compile_time_arg_val(6);
    constexpr uint32_t cb_rope_id = get_compile_time_arg_val(7);
    constexpr uint32_t cb_rope_out_id = get_compile_time_arg_val(8);
    constexpr uint32_t clamp_min_bits = get_compile_time_arg_val(9);
    constexpr uint32_t clamp_max_bits = get_compile_time_arg_val(10);
    constexpr uint32_t inv_448_bits = get_compile_time_arg_val(11);
    constexpr uint32_t block_wt = get_compile_time_arg_val(12);        // tiles per 128-wide block
    constexpr uint32_t blocks_per_row = get_compile_time_arg_val(13);  // latent width / 128
    constexpr uint32_t rope_wt = get_compile_time_arg_val(14);

    const uint32_t num_units = get_arg_val<uint32_t>(0);
    const uint32_t first_unit = get_arg_val<uint32_t>(1);
    if (num_units == 0) {
        return;
    }

    // Start up on the fp32 operand so the reduce sees all four faces (see fp8_block_quant.hpp).
    compute_kernel_hw_startup(cb_abs_id, cb_output_e4m3_id);
    CircularBuffer cb_scaler(cb_scaler_id);
    cb_scaler.wait_front(1);

    for (uint32_t unit = first_unit; unit < first_unit + num_units; ++unit) {
        fp8_block_quant::copy_block_to_fp32<cb_in_id, cb_tile_id, block_wt>();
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
            /*round_scale_to_power_of_two=*/true>();
        if constexpr (rope_wt != 0) {
            if (unit % blocks_per_row == 0) {
                compute_kernel_lib::untilize<rope_wt, cb_rope_id, cb_rope_out_id>(1);
            }
        }
    }
}
