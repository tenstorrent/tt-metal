// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "tt-train/sources/ttml/metal/common/compute_utils.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"

namespace ckernel {

// When fp32_dest_acc_en is set, unpack/math must be explicitly reconfigured between ops.
ALWI void mul_tiles_init_with_dt(uint32_t icb0, uint32_t icb1) {
    reconfig_data_format(icb0, icb1);
    mul_init(icb0, icb1);
}

// The same for a multiply that broadcasts column 0 of icb1 and accumulates into DST.
ALWI void mul_bcast_cols_acc_init_with_dt(uint32_t icb0, uint32_t icb1) {
    reconfig_data_format(icb0, icb1);
    mul_bcast_cols_init(icb0, icb1, /*acc_to_dest=*/true);
}

}  // namespace ckernel

constexpr uint32_t DST_REG_ID = 0;
constexpr uint32_t ONE_TILE = 1;
// Pass 2 keeps this many tiles in DST at once, so its two inits run once per group of tiles.
constexpr uint32_t kDstTiles = compute_kernel_lib::DEST_AUTO_LIMIT;

// Stream y * grad through the row, mul-accumulating elementwise into DST[0].
// `mul_init` programs ELWMUL with acc_to_dest=true, so within a single
// tile_regs_acquire/commit window each `mul_tiles(y, grad, i, i, 0)` performs
//   DST[0] += y[i] * grad[i]
// (FP32 in DST when fp32_dest_acc_en). After all tiles, DST[0] holds 32 column
// partials per row: column j = sum over k of input[k*32 + j]. The caller collapses
// those 32 partials into a per-row scalar with a single matmul.
//
// `RetainInputs` mirrors the reader contract: when the row fits in L1 the inputs
// are kept for pass 2, otherwise they are popped block-by-block as we consume them.
template <bool RetainInputs>
ALWI void mul_accumulate_row_to_dst(
    uint32_t y_cb_id,
    uint32_t grad_cb_id,
    uint32_t partial_cb_id,
    uint32_t num_tiles_per_row,
    uint32_t tiles_per_block) {
    ckernel::mul_tiles_init_with_dt(y_cb_id, grad_cb_id);

    tile_regs_acquire();
    for (uint32_t block_start = 0; block_start < num_tiles_per_row; block_start += tiles_per_block) {
        cb_wait_front(y_cb_id, tiles_per_block);
        cb_wait_front(grad_cb_id, tiles_per_block);
        for (uint32_t i = 0; i < tiles_per_block; ++i) {
            mul_tiles(y_cb_id, grad_cb_id, i, i, DST_REG_ID);
        }
        if constexpr (!RetainInputs) {
            cb_pop_front(y_cb_id, tiles_per_block);
            cb_pop_front(grad_cb_id, tiles_per_block);
        }
    }
    tile_regs_commit();
    pack_and_push(DST_REG_ID, partial_cb_id);
}

// Collapse the 32 column partials per row in `partial_cb_id` into a per-row scalar in `neg_sum_cb_id` with one matmul
// against the reduce tile. Its column 0 holds -1, so the result is -sum(y * grad), in column 0.
ALWI void reduce_partial_to_neg_sum(uint32_t partial_cb_id, uint32_t reduce_cb_id, uint32_t neg_sum_cb_id) {
    tile_regs_acquire();
    ckernel::reconfig_data_format(reduce_cb_id, partial_cb_id);
    matmul_init(partial_cb_id, reduce_cb_id, /*transpose*/ 0);

    cb_wait_front(partial_cb_id, ONE_TILE);
    matmul_tiles(partial_cb_id, reduce_cb_id, 0, 0, DST_REG_ID);
    tile_regs_commit();

    cb_pop_front(partial_cb_id, ONE_TILE);
    pack_and_push(DST_REG_ID, neg_sum_cb_id);
}

// output = y * grad + y * (-sum) for `num_tiles` tiles from `first_tile`, both products accumulated in the FP32 DST.
// y * (grad - sum) would round grad - sum on its way back into a source register.
ALWI void y_times_grad_minus_sum(
    uint32_t y_cb_id,
    uint32_t grad_cb_id,
    uint32_t neg_sum_cb_id,
    uint32_t out_cb_id,
    uint32_t first_tile,
    uint32_t num_tiles) {
    tile_regs_acquire();
    ckernel::mul_tiles_init_with_dt(y_cb_id, grad_cb_id);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        mul_tiles(y_cb_id, grad_cb_id, first_tile + i, first_tile + i, i);
    }
    ckernel::mul_bcast_cols_acc_init_with_dt(y_cb_id, neg_sum_cb_id);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        mul_tiles_bcast_cols(y_cb_id, neg_sum_cb_id, first_tile + i, 0, i);
    }
    tile_regs_commit();
    pack_and_push_block(out_cb_id, num_tiles);
}

void kernel_main() {
    // Compile time args
    constexpr uint32_t y_cb_id = get_compile_time_arg_val(0);        // softmax_output (y)
    constexpr uint32_t grad_cb_id = get_compile_time_arg_val(1);     // upstream_grad (grad)
    constexpr uint32_t out_cb_id = get_compile_time_arg_val(2);      // output
    constexpr uint32_t neg_sum_cb_id = get_compile_time_arg_val(3);  // per-row scalar -sum(y * grad), FP32
    constexpr uint32_t reduce_cb_id = get_compile_time_arg_val(4);   // -1 column for the matmul reduction, FP32
    constexpr uint32_t partial_cb_id = get_compile_time_arg_val(5);  // 1-tile partial (32 col-partials per row), FP32
    constexpr uint32_t num_tiles_per_row = get_compile_time_arg_val(6);  // width in tiles
    constexpr uint32_t tiles_per_block = get_compile_time_arg_val(7);  // block size - must match reader/writer kernels
    constexpr bool full_row_in_l1 = (num_tiles_per_row == tiles_per_block);  // skip second read when full row fits

    // Runtime args
    const uint32_t num_rows = get_arg_val<uint32_t>(0);  // Number of rows to process

    // Initialize compute operations
    compute_kernel_hw_startup(y_cb_id, grad_cb_id, out_cb_id);
    cb_wait_front(reduce_cb_id, ONE_TILE);

    // Two-pass streaming algorithm for minimal L1 memory
    for (uint32_t row = 0; row < num_rows; ++row) {
        // === PASS 1: -sum(y * grad) per row ===
        // Reorder accumulation as (a_0 + a_32 + ...) + (a_1 + a_33 + ...) + ... :
        // mul-accumulate elementwise into DST[0] across all tiles in the row, then a single
        // matmul collapses the 32 column partials into a per-row scalar.
        // Avoids the per-block reduce/pack/unpack/add round trips
        // and keeps the running accumulator in FP32 DST throughout the row.
        mul_accumulate_row_to_dst<full_row_in_l1>(
            y_cb_id, grad_cb_id, partial_cb_id, num_tiles_per_row, tiles_per_block);
        reduce_partial_to_neg_sum(partial_cb_id, reduce_cb_id, neg_sum_cb_id);

        // === PASS 2: Compute final output (reuse data when full row in L1, else fresh read) ===
        cb_wait_front(neg_sum_cb_id, ONE_TILE);

        for (uint32_t block_start = 0; block_start < num_tiles_per_row; block_start += tiles_per_block) {
            if constexpr (!full_row_in_l1) {
                cb_wait_front(y_cb_id, tiles_per_block);
                cb_wait_front(grad_cb_id, tiles_per_block);
            }

            // y * (grad - sum), kDstTiles tiles at a time (tile indices relative to the block)
            for (uint32_t i = 0; i < tiles_per_block; i += kDstTiles) {
                const uint32_t num_tiles = (tiles_per_block - i < kDstTiles) ? tiles_per_block - i : kDstTiles;
                y_times_grad_minus_sum(y_cb_id, grad_cb_id, neg_sum_cb_id, out_cb_id, i, num_tiles);
            }

            cb_pop_front(y_cb_id, tiles_per_block);
            cb_pop_front(grad_cb_id, tiles_per_block);
        }

        // Pop -sum for this row
        cb_pop_front(neg_sum_cb_id, ONE_TILE);
    }
}
