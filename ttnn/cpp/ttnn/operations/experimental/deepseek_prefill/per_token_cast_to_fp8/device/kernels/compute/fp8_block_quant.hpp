// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Per-block FP8 quantization shared by per_token_cast_to_fp8 and update_padded_kv_cache's quantizing write.
// A block is one tile row (tile_h rows) by 128 columns, i.e. block_wt fp32 tiles in cb_tile. For each row:
// scale = clamp(amax, clamp_min) / 448 (optionally rounded up to a power of two), out = round_e4m3(x / scale).
// The e4m3 block is pack-untilized to cb_output_e4m3 as tile_h rows of 128 bytes; column 0 of the fp32 tile
// pushed to cb_scale_tiles holds the tile_h scales. The caller runs compute_kernel_hw_startup on an fp32
// operand, fills cb_scaler with the reduce scaler, and enables fp32_dest_acc_en.

#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"  // abs_tile / abs_tile_init
#include "api/compute/binary_max_min.h"
#include "api/compute/bcast.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// The input is positive and normal because the amax is clamped before this
// helper runs. Preserve an exact power of two; otherwise increment its biased
// exponent and clear the mantissa.
template <int ITERATIONS = 8>
inline void calculate_ceil_power_of_two() {
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat value = sfpi::dst_reg[0];
        sfpi::vInt exponent = sfpi::exexp(value, sfpi::ExponentMode::Biased);
        sfpi::vFloat mantissa = sfpi::setexp(value, 127);
        sfpi::vFloat result = sfpi::setexp(sfpi::vFloat(1.0f), exponent);
        v_if(mantissa != 1.0f) { result = sfpi::setexp(sfpi::vFloat(1.0f), exponent + 1); }
        v_endif;
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu

inline void ceil_power_of_two_tile(uint32_t idst) {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_ceil_power_of_two, (8 /* ITERATIONS */), idst, VectorMode::RC);
}

namespace ckernel::sfpu {

// Round an fp32 value to e4m3's 3 mantissa bits, nearest even, so the truncating fp32 -> e4m3 packer
// that follows is exact for normal e4m3 values. Same "add 0x7ffff + lsb, clear the low 20 bits" trick
// as float32_to_bf16_rne. A device amax a hair below the true amax can leave |x/scale| just above 448,
// which would now round to 480 (0x7F, NaN in e4m3fn), so saturate to 448 as the truncating pack did.
template <int ITERATIONS = 8>
inline void calculate_round_to_e4m3_rne() {
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat value = sfpi::dst_reg[0];
        sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(value);
        bits = bits + 0x7ffffU + ((bits >> 20) & 1);
        bits = bits & 0xfff00000U;
        sfpi::vFloat result = sfpi::as<sfpi::vFloat>(bits);
        v_if(sfpi::abs(result) > 448.0f) { result = sfpi::copysgn(sfpi::vFloat(448.0f), value); }
        v_endif;
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu

inline void round_to_e4m3_rne_tile(uint32_t idst) {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_round_to_e4m3_rne, (8 /* ITERATIONS */), idst, VectorMode::RC);
}
#endif

namespace fp8_block_quant {

// Copy block_wt tiles from cb_in (BF16 or FP32) into fp32 cb_tile. The fp32 copy is what makes BF16 correct:
// reading BF16 cb_in into the reduce would expose only 2 faces (cols 0-15) and corrupt the per-128 amax.
template <uint32_t cb_in_id, uint32_t cb_tile_id, uint32_t block_wt>
inline void copy_block_to_fp32() {
    constexpr uint32_t IDST0 = 0;
    CircularBuffer cb_in(cb_in_id);
    CircularBuffer cb_tile(cb_tile_id);
    reconfig_data_format_srca(cb_in_id);
    pack_reconfig_data_format(cb_tile_id);
    copy_init(cb_in_id);
    cb_in.wait_front(block_wt);
    cb_tile.reserve_back(block_wt);
    for (uint32_t k = 0; k < block_wt; ++k) {
        tile_regs_acquire();
        copy_tile(cb_in_id, k, IDST0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(IDST0, cb_tile_id);
        tile_regs_release();
    }
    cb_tile.push_back(block_wt);
    cb_in.pop_front(block_wt);
}

// Quantize the block_wt fp32 tiles at the front of cb_tile (popped here) into cb_output_e4m3 and cb_scale_tiles.
template <
    uint32_t cb_tile_id,
    uint32_t cb_scaler_id,
    uint32_t cb_abs_id,
    uint32_t cb_scale_tiles_id,
    uint32_t cb_inv_scale_tiles_id,
    uint32_t cb_output_e4m3_id,
    uint32_t block_wt,
    uint32_t clamp_min_bits,
    uint32_t clamp_max_bits,
    uint32_t inv_448_bits,
    bool round_scale_to_power_of_two>
inline void quantize_block() {
    constexpr uint32_t IDST0 = 0;
    constexpr uint32_t IDST1 = 1;
    CircularBuffer cb_tile(cb_tile_id);
    CircularBuffer cb_abs(cb_abs_id);
    CircularBuffer cb_scale_tiles(cb_scale_tiles_id);
    CircularBuffer cb_inv_scale_tiles(cb_inv_scale_tiles_id);
    CircularBuffer cb_output_e4m3(cb_output_e4m3_id);

    // ----- Block amax -> scale (col 0) and 1/scale (col 0) -----
    cb_tile.wait_front(block_wt);  // read by index; popped after the divide
    // Abs the tiles into cb_abs. reconfig_full_operand_srca reprograms the SrcA tile/face geometry for cb_tile
    // too (not just the format): after a BF16 tilize or untilize the fp32 cb_tile would otherwise be read with a
    // stale geometry and copy_tile would misread it.
    reconfig_full_operand_srca(cb_tile_id);
    pack_reconfig_data_format(cb_abs_id);
    copy_init(cb_tile_id);
    cb_abs.reserve_back(block_wt);
    abs_tile_init();
    for (uint32_t k = 0; k < block_wt; ++k) {
        tile_regs_acquire();
        copy_tile(cb_tile_id, k, IDST0);
        abs_tile(IDST0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(IDST0, cb_abs_id);
        tile_regs_release();
    }
    cb_abs.push_back(block_wt);

    // reduce -> per-row max (col 0), accumulate, clamp, *1/448 -> scale (slot 0); copy to slot 1 and recip ->
    // 1/scale (slot 1). One acquire produces both, so each row's 1/scale is its own scale.
    cb_abs.wait_front(block_wt);
    cb_scale_tiles.reserve_back(1);
    cb_inv_scale_tiles.reserve_back(1);
    tile_regs_acquire();
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_abs_id, cb_scaler_id, cb_scale_tiles_id);
    for (uint32_t k = 0; k < block_wt; ++k) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_abs_id, cb_scaler_id, k, 0, k);
    }
    reduce_uninit();

    binary_max_tile_init();
    for (uint32_t i = 1; i < block_wt; i++) {
        binary_max_tile(IDST0, i, IDST0);  // slot 0 = amax
    }

    clamp_tile_init();
    clamp_tile(IDST0, clamp_min_bits, clamp_max_bits);  // slot 0 = clamp(amax)
    binop_with_scalar_tile_init();
    mul_unary_tile(IDST0, inv_448_bits);  // slot 0 = scale = clamp(amax)/448
    if constexpr (round_scale_to_power_of_two) {
        // UE8M0-style scale: 2^ceil(log2(scale)), formed directly from the float32 exponent and mantissa so
        // power-of-two boundaries are exact.
        MATH((ceil_power_of_two_tile(IDST0)));
    }
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(IDST0, IDST1);  // slot 1 = scale
    recip_tile_init();
    recip_tile(IDST1);  // slot 1 = 1/scale (col 0 valid; other cols = 1/0 = inf, unused by bcast)
    tile_regs_commit();

    tile_regs_wait();
    pack_tile(IDST0, cb_scale_tiles_id);      // scale output
    pack_tile(IDST1, cb_inv_scale_tiles_id);  // 1/scale for the divide (same fp32 format)
    tile_regs_release();

    cb_scale_tiles.push_back(1);
    cb_inv_scale_tiles.push_back(1);
    cb_abs.pop_front(block_wt);

    // ----- Divide (cb_tile * bcast_col(1/scale)) into DST, then pack_untilize straight to e4m3. In 32-bit DST
    // (fp32_dest_acc) the half-sync pack-untilize cap is 4 tiles = one block. -----
    reconfig_data_format(cb_tile_id, cb_inv_scale_tiles_id);
    mul_bcast_cols_init(cb_tile_id, cb_inv_scale_tiles_id);
    pack_untilize_dest_init<block_wt, block_wt>(cb_output_e4m3_id);
    cb_inv_scale_tiles.wait_front(1);
    cb_output_e4m3.reserve_back(block_wt);
    tile_regs_acquire();
    for (uint32_t k = 0; k < block_wt; ++k) {
        mul_tiles_bcast_cols(cb_tile_id, cb_inv_scale_tiles_id, k, 0, k);
    }
    // Round to nearest even at e4m3 precision before the truncating pack: truncation would shrink every
    // magnitude by ~4% on average, a one-sided bias.
    MATH_WORK((SFPU_UNARY_INIT(unused)));
    for (uint32_t i = 0; i < block_wt; ++i) {
        MATH((round_to_e4m3_rne_tile(i)));
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_untilize_dest<block_wt>(cb_output_e4m3_id);
    tile_regs_release();
    cb_output_e4m3.push_back(block_wt);
    cb_tile.pop_front(block_wt);
    cb_inv_scale_tiles.pop_front(1);
    pack_untilize_uninit(cb_output_e4m3_id);
}

}  // namespace fp8_block_quant
