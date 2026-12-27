// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// per_token_cast_to_fp8, step 5: out = cast(input / scale) to e4m3, scale = clamp(amax,1e-4)/448
// per 128-element block.
//
// Per block = tile_h rows x 128 cols = 4 tiles for default 32-wide tiles:
//   Phase 1: dfb_in -> dfb_tile: tilize (ROW_MAJOR input) or copy (INPUT_TILE_LAYOUT: input already tiled).
//   Phase 2: compute per-row amax over the 128-element block, clamp(>=1e-4), multiply by 1/448
//            -> scale (col 0) -> dfb_scale_tiles. recip(scale) -> 1/scale -> dfb_inv_scale_tiles.
//   Phase 3: divide (dfb_tile * bcast_col(dfb_inv_scale_tiles)) into DST, then pack_untilize_dest straight
//            to dfb_output_e4m3 (scaled, cast to e4m3) -- fused divide+untilize, no cb_out_tile round-trip.
// The writer extracts column 0 of dfb_scale_tiles into the scale output [..., M, H/128].
//
// fp32_dest_acc_en=True (required for e4m3 on Blackhole; also gives fp32 reduce/divide precision).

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
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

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
#endif

void kernel_main() {
    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_tile(dfb::tile);
    DataflowBuffer dfb_scaler(dfb::scaler);
    DataflowBuffer dfb_abs(dfb::abs);
    DataflowBuffer dfb_scale_tiles(dfb::scale_tiles);
    DataflowBuffer dfb_inv_scale_tiles(dfb::inv_scale_tiles);
    DataflowBuffer dfb_output_e4m3(dfb::output_e4m3);
    constexpr uint32_t clamp_min_bits = get_arg(args::clamp_min_bits);
    constexpr uint32_t clamp_max_bits = get_arg(args::clamp_max_bits);
    constexpr uint32_t inv_448_bits = get_arg(args::inv_448_bits);

    // Tile width from the tensor's tile spec.
    constexpr uint32_t block_w = 128;  // BlockW
    constexpr uint32_t tile_w = get_arg(args::tile_w);
    constexpr bool round_scale_to_power_of_two = get_arg(args::round_scale_to_power_of_two) != 0;
    constexpr uint32_t block_wt = block_w / tile_w;  // BlockWt
    constexpr uint32_t block_ht = 1;                 // BlockHt
    constexpr uint32_t tiles_per_block = block_ht * block_wt;

    constexpr uint32_t IDST0 = 0;
    constexpr uint32_t IDST1 = 1;

    uint32_t num_blocks = get_arg(args::num_blocks);  // tile_h x 128 blocks for this core

    // Configure the unpacker hw on the fp32 reduce/abs operand so num_faces / tile dims are full
    // (4 faces). Configuring on a bf16 dfb_in instead leaves the fp32 reduce reading only 2 faces
    // (within-tile column reduce sees cols 0-15) for bf16 input; tilize_init re-inits for dfb_in.
    compute_kernel_hw_startup(dfb::abs, dfb::output_e4m3);
    dfb_scaler.wait_front(1);  // reader-filled 1.0 scaler, reused for every reduce

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        {
            // ----- Phase 1: get input tiles into fp32 dfb_tile -----
#ifdef INPUT_TILE_LAYOUT
            // TILE input is already tiled, so copy instead of tilize. The fp32 copy is also what makes
            // bf16 correct: reading bf16 dfb_in into the reduce would expose only 2 faces (cols 0-15)
            // and corrupt the per-128 amax.
            reconfig_data_format_srca(dfb::in);
            pack_reconfig_data_format(dfb::tile);
            copy_init(dfb::in);
            dfb_in.wait_front(tiles_per_block);
            dfb_tile.reserve_back(tiles_per_block);
            for (uint32_t k = 0; k < tiles_per_block; ++k) {
                tile_regs_acquire();
                copy_tile(dfb::in, k, IDST0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(IDST0, dfb::tile);
                tile_regs_release();
            }
            dfb_tile.push_back(tiles_per_block);
            dfb_in.pop_front(tiles_per_block);
#else
            // ROW_MAJOR input: tilize the row-major block into tiles.
            compute_kernel_lib::tilize<tiles_per_block, dfb::in, dfb::tile>(dfb_in, dfb_tile, block_ht);
#endif

            // ----- Phase 2: block amax -> scale (col 0) and 1/scale (col 0) -----
            dfb_tile.wait_front(tiles_per_block);  // read by index; popped after the divide
            for (uint32_t block_h_idx = 0; block_h_idx < block_ht; ++block_h_idx) {
                // Abs the block row's tiles into dfb_abs. Use reconfig_full_operand_srca so the SrcA tile/face
                // geometry is reprogrammed for dfb_tile too (not just the format): after a bf16 tilize the fp32
                // dfb_tile would otherwise be read with a stale geometry and copy_tile would misread it
                // (corrupting the amax for bf16 input).
                reconfig_full_operand_srca(dfb::tile);
                pack_reconfig_data_format(dfb::abs);
                copy_init(dfb::tile);
                dfb_abs.reserve_back(block_wt);
                abs_tile_init();
                for (uint32_t k = 0; k < block_wt; ++k) {
                    tile_regs_acquire();
                    copy_tile(dfb::tile, block_h_idx * block_wt + k, IDST0);
                    abs_tile(IDST0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(IDST0, dfb::abs);
                    tile_regs_release();
                }
                dfb_abs.push_back(block_wt);

                // reduce -> per-row max (col 0), accumulate, clamp, *1/448 -> scale (slot 0);
                // copy to slot 1 and recip -> 1/scale (slot 1). One acquire produces both, so each
                // block row's 1/scale is its own scale (no CB reload, which would always read row 0).
                dfb_abs.wait_front(block_wt);
                dfb_scale_tiles.reserve_back(1);
                dfb_inv_scale_tiles.reserve_back(1);
                tile_regs_acquire();
                reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(dfb::abs, dfb::scaler, dfb::scale_tiles);
                for (uint32_t k = 0; k < block_wt; ++k) {
                    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(dfb::abs, dfb::scaler, k, 0, k);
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
                    // UE8M0-style scale: 2^ceil(log2(scale)), formed directly from the
                    // float32 exponent and mantissa so power-of-two boundaries are exact.
                    MATH((ceil_power_of_two_tile(IDST0)));
                }
                copy_dest_values_init();
                copy_dest_values<DataFormat::Float32>(IDST0, IDST1);  // slot 1 = scale
                recip_tile_init();
                recip_tile(IDST1);  // slot 1 = 1/scale (col 0 valid; other cols = 1/0 = inf, unused by bcast)
                tile_regs_commit();

                tile_regs_wait();
                pack_tile(IDST0, dfb::scale_tiles);      // scale output
                pack_tile(IDST1, dfb::inv_scale_tiles);  // 1/scale for the divide (same fp32 format)
                tile_regs_release();

                dfb_scale_tiles.push_back(1);
                dfb_inv_scale_tiles.push_back(1);

                dfb_abs.pop_front(block_wt);
            }

            // ----- Phase 3: divide (dfb_tile * bcast_col(1/scale)) into DST, then pack_untilize straight
            // to e4m3 -- fused divide+untilize, no cb_out_tile L1 round-trip and no separate untilize pass.
            // In 32-bit DST (fp32_dest_acc) the half-sync pack-untilize cap is 4 tiles = one block. -----
            reconfig_data_format(dfb::tile, dfb::inv_scale_tiles);
            mul_bcast_cols_init(dfb::tile, dfb::inv_scale_tiles);
            pack_untilize_dest_init<tiles_per_block, tiles_per_block>(dfb::output_e4m3);
            dfb_inv_scale_tiles.wait_front(block_ht);
            dfb_output_e4m3.reserve_back(tiles_per_block);
            tile_regs_acquire();
            for (uint32_t block_h_idx = 0; block_h_idx < block_ht; ++block_h_idx) {
                for (uint32_t k = 0; k < block_wt; ++k) {
                    mul_tiles_bcast_cols(
                        dfb::tile,
                        dfb::inv_scale_tiles,
                        block_h_idx * block_wt + k,
                        block_h_idx,
                        block_h_idx * block_wt + k);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<tiles_per_block>(dfb::output_e4m3);
            tile_regs_release();
            dfb_output_e4m3.push_back(tiles_per_block);
            dfb_tile.pop_front(tiles_per_block);
            dfb_inv_scale_tiles.pop_front(block_ht);
            pack_untilize_uninit(dfb::output_e4m3);
        }
    }
    // The scaler tile is waited once and reused for every block; pop it so the buffer is left balanced
    // (Quasar's kernel exit waits for every bound DFB to drain).
    dfb_scaler.pop_front(1);
}
