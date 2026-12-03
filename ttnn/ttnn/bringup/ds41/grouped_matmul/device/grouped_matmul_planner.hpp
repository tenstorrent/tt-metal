// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace ttnn::operations::bringup::ds41::grouped_matmul {

// grouped_matmul.py L1_BUDGET: the bytes of CBs a core may take (the planner's own budget, not a device query).
constexpr uint32_t kL1Budget = 1024 * 1024;

// The block widths tried, widest first, when the caller gives no block_w.
constexpr uint32_t kBlockWidths[] = {32, 16, 8, 4, 2, 1};

// (CU.2, deepseek_v41_flash_d_p: the interleaved plan - InterleavedPlanInputs, InterleavedPlan, column_split,
// solve_interleaved_plan - was removed with the interleaved path; the Python plan() in grouped_matmul_ttnn stays.)

// bank_block_w(): the bank path's K block, 0 when nothing fits L1. mt = M / 32, kt / pn_max from the layout.
uint32_t solve_bank_block_w(
    uint32_t mt,
    uint32_t kt,
    uint32_t pn_max,
    uint32_t a_tile_bytes,
    uint32_t b_tile_bytes,
    uint32_t o_tile_bytes,
    uint32_t f32_tile_bytes,
    uint32_t block_w);

// bank_n_sub() (FIX.42): the bank path's column sub-block width. 0: none needed (rt x pn_max within DEST, full
// sync allowed: the kernel's path before FIX.42); kBankNSubNone: rt alone over DEST (refused); else the widest
// sub-block (DEST / rt tiles) the compute kernel cuts a core's columns into (GMM_N_SUB).
constexpr uint32_t kBankNSubNone = 0xFFFFFFFFu;
inline uint32_t bank_n_sub(bool fp32_dest_acc_en, uint32_t rt, uint32_t pn_max) {
    const uint32_t dst = fp32_dest_acc_en ? 8u : 16u;  // full-sync DEST tiles (half-sync: half of it)
    if (rt * pn_max <= dst) {
        return 0;
    }
    return rt <= dst ? dst / rt : kBankNSubNone;
}

}  // namespace ttnn::operations::bringup::ds41::grouped_matmul
