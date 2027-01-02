// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Compute for the swigluoai activation of a block of tiles:
//   h = (clamp(up, -limit, limit) + 1) * g * sigmoid(alpha * g),   g = min(gate, limit)
//
// One SFPU pass (swigluoai_fw_tile, swigluoai_fw_sfpu.h) computes h from gate and up in DEST, in fp32, and rounds
// it to BF16 once. It reads two DEST tiles per tile of the block and needs a BF16 DEST, so the program runs with
// fp32_dest_acc_en = false and a block goes through DEST four tiles at a time.
//
// KERNEL-SIDE ONLY: include this from a compute kernel .cpp; it pulls in the LLK compute API.

#pragma once

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "tt-train/sources/ttml/metal/common/glu/swigluoai_fw_sfpu.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"

// Compute one block of the swigluoai activation. `Constants` gives alpha and limit (see swigluoai_fw_sfpu.h).
// The caller must have already waited `block_size` tiles on cb_gate and cb_up; this function leaves cb_out
// pushed. Input CBs are popped by the caller.
template <class Constants, uint32_t cb_gate, uint32_t cb_up, uint32_t cb_out, uint32_t block_size>
inline void swigluoai_fw_block() {
    // gate and up of one tile take DEST tiles 2k and 2k + 1.
    constexpr uint32_t tiles_per_pass = compute_kernel_lib::DEST_AUTO_LIMIT / 2U;
    static_assert(tiles_per_pass >= 1U, "swigluoai_fw_tile needs two DEST tiles");

    for (uint32_t first = 0; first < block_size; first += tiles_per_pass) {
        const uint32_t n = block_size - first < tiles_per_pass ? block_size - first : tiles_per_pass;

        tile_regs_acquire();
        copy_init(cb_gate);
        for (uint32_t k = 0; k < n; ++k) {
            copy_tile(cb_gate, first + k, 2U * k);
        }
        copy_init(cb_up);
        for (uint32_t k = 0; k < n; ++k) {
            copy_tile(cb_up, first + k, 2U * k + 1U);
        }
        swigluoai_fw_tile_init<Constants>();
        for (uint32_t k = 0; k < n; ++k) {
            swigluoai_fw_tile<Constants>(2U * k);
        }
        tile_regs_commit();

        cb_reserve_back(cb_out, n);
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        for (uint32_t k = 0; k < n; ++k) {
            pack_tile(2U * k, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, n);
    }
}
