// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Causal mask stamping for sdpa_fw: the mask tiles are added onto the QK^T scores already in L1 by the
// packer with L1 accumulate, so the scores never come back through DST for the mask. Adapted from ttnn's
// apply_causal_mask_lightweight (ttnn/.../transformer/sdpa/device/kernels/compute/compute_common.hpp),
// with row_base added for the stacked heads' query bands and the chunked-prefill straddle path dropped.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

namespace ttml::sdpa_fw {

// Stamp one tile onto count consecutive positions of out_cb, starting at out_offset, dst_batch tiles per
// DST cycle. The caller has run copy_init and turned packer L1 accumulate on. With StampCopy, the same
// positions of copy_cb (same format and layout as out_cb) get the same stamps from the same DST cycle.
template <uint32_t dst_batch, bool StampCopy = false>
void stamp_tile_range_l1_acc(
    uint32_t src_cb,
    uint32_t src_tile_idx,
    uint32_t out_cb,
    uint32_t out_offset,
    uint32_t count,
    [[maybe_unused]] uint32_t copy_cb = 0U) {
    for (uint32_t base = 0; base < count; base += dst_batch) {
        const uint32_t batch = (count - base < dst_batch) ? (count - base) : dst_batch;
        tile_regs_acquire();
        for (uint32_t i = 0; i < batch; i++) {
            copy_tile(src_cb, src_tile_idx, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < batch; i++) {
            pack_tile<true>(i, out_cb, out_offset + base + i);
            if constexpr (StampCopy) {
                pack_tile<true>(i, copy_cb, out_offset + base + i);
            }
        }
        tile_regs_release();
    }
}

// Stamp the causal mask onto one query band of the score CB (num_rows x num_cols tiles, row-major, band
// starting at tile-row row_base). For Q tile-row i against the K step starting at k_start_tile,
// diag_col = q_start_tile + i - k_start_tile:
//   diag_col < 0:              the whole row is above the diagonal -> neginf on every column
//   0 <= diag_col < num_cols:  diagonal tile at diag_col, neginf on the columns to its right
//   diag_col >= num_cols:      the whole row is below the diagonal -> nothing to stamp
// Sets the packer format to out_cb itself. With StampCopy, copy_cb (same format and layout as out_cb) gets
// the same stamps in the same pass.
template <uint32_t dst_batch, bool StampCopy = false>
void apply_causal_mask_l1_acc(
    uint32_t mask_cb,
    uint32_t neginf_idx,
    uint32_t diag_idx,
    uint32_t out_cb,
    uint32_t q_start_tile,
    uint32_t k_start_tile,
    uint32_t num_rows,
    uint32_t num_cols,
    uint32_t row_base,
    [[maybe_unused]] uint32_t copy_cb = 0U) {
    reconfig_data_format_srca(mask_cb);
    pack_reconfig_data_format(out_cb);
    copy_init(mask_cb);
    PACK((llk_pack_reconfig_l1_acc(1)));

    for (uint32_t row = 0; row < num_rows; row++) {
        const uint32_t row_offset = (row_base + row) * num_cols;
        const int32_t diag_col = static_cast<int32_t>(q_start_tile + row) - static_cast<int32_t>(k_start_tile);
        if (diag_col < 0) {
            stamp_tile_range_l1_acc<dst_batch, StampCopy>(mask_cb, neginf_idx, out_cb, row_offset, num_cols, copy_cb);
        } else if (static_cast<uint32_t>(diag_col) < num_cols) {
            tile_regs_acquire();
            copy_tile(mask_cb, diag_idx, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, out_cb, row_offset + static_cast<uint32_t>(diag_col));
            if constexpr (StampCopy) {
                pack_tile<true>(0, copy_cb, row_offset + static_cast<uint32_t>(diag_col));
            }
            tile_regs_release();

            const uint32_t neginf_start = static_cast<uint32_t>(diag_col) + 1;
            if (neginf_start < num_cols) {
                stamp_tile_range_l1_acc<dst_batch, StampCopy>(
                    mask_cb, neginf_idx, out_cb, row_offset + neginf_start, num_cols - neginf_start, copy_cb);
            }
        }
    }

    PACK((llk_pack_reconfig_l1_acc(0)));
}

}  // namespace ttml::sdpa_fw
