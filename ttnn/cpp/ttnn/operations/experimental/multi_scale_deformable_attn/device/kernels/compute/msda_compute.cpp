// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute kernel for fused multi-scale deformable attention.
//
// Per output block (up to 32 queries packed vertically, one per row,
// spanning n_d_tiles tiles side by side for D > 32):
//   For each of REDUCTION_SIZE (= 4 * P) (input_tiles, scalar_tile) groups:
//     for each d-tile k:
//       dest[h, w] = input_tile_k[h, w] * scalar_tile[h, 0]   (COL broadcast)
//       pack into output_cb slot k with L1 accumulate (after first group)
// The scalar tile is shared across all d-tiles of a group: the combined
// (attn * bilinear) weight is per query row, independent of D.
//
// Reader contract:
//   * input_tile: only rows that are both in-range (r < v_rows) AND have an
//     in-bounds corner are written. Tail / OOB rows are left untouched
//     (stale CB bytes).
//   * scalar_tile: col 0 of TL/BL is explicitly written for all 32 rows,
//     with bf16 0 for tail / OOB-corner rows. Non-col-0 lanes are not
//     written.
// We rely on mul_tiles_bcast<COL>'s clear_fp32_dst_acc=true to zero DST so
// that only col-0 broadcasts contribute, and on scalar=0 to zero out the
// contribution of any stale input row.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

constexpr uint32_t reduction_size = get_arg(args::reduction_size);  // = 4 * P
constexpr uint32_t n_d_tiles = get_arg(args::n_d_tiles);            // = ceil(D / 32)

void kernel_main() {
    const uint32_t num_output_tiles = get_arg(args::num_output_tiles);

    DataflowBuffer input_cb(dfb::input_tile);
    DataflowBuffer scalar_cb(dfb::scalar_tile);
    DataflowBuffer output_cb(dfb::output_tile);

    compute_kernel_hw_startup(dfb::input_tile, dfb::scalar_tile, dfb::output_tile);
    bcast_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(dfb::input_tile, dfb::scalar_tile);

    for (uint32_t out = 0; out < num_output_tiles; ++out) {
        // Reserve the block's output tiles; we accumulate into them via L1 acc.
        output_cb.reserve_back(n_d_tiles);

        for (uint32_t i = 0; i < reduction_size; ++i) {
            if (i == 0) {
                pack_reconfig_l1_acc(0);  // first group: overwrite L1
            } else if (i == 1) {
                pack_reconfig_l1_acc(1);  // subsequent: accumulate into L1
            }

            input_cb.wait_front(n_d_tiles);
            scalar_cb.wait_front(1);

            for (uint32_t k = 0; k < n_d_tiles; ++k) {
                tile_regs_acquire();
                mul_tiles_bcast<BroadcastType::COL>(dfb::input_tile, dfb::scalar_tile, k, 0, 0);
                tile_regs_commit();

                tile_regs_wait();
                // out_of_order_output=true so every iteration packs to an
                // explicit tile slot (= k). The L1-acc mode
                // (pack_reconfig_l1_acc) then decides between overwrite and
                // accumulate. Default (=false) would auto-advance the write
                // pointer and clobber out-of-range L1 after the first group.
                pack_tile<true>(0, dfb::output_tile, k);
                tile_regs_release();
            }

            input_cb.pop_front(n_d_tiles);
            scalar_cb.pop_front(1);
        }

        // Reset L1-acc mode for the next output block.
        pack_reconfig_l1_acc(0);
        output_cb.push_back(n_d_tiles);
    }
}
