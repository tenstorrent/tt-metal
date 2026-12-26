// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The GR down matmul as a compute phase (down_streams_compute.cpp's step 1): the u row (k_tiles tiles = one stream of
// branch_k_tiles per branch) times the core's weight column, K tile k accumulated into dest tile k / branch_k_tiles so
// the branches' partials P_b stay apart (fp32 dest, no spill), packed fp32 into the interm CB (branches tiles).
// The caller has run compute_kernel_hw_startup.

#pragma once

#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"

template <
    uint32_t k_tiles,
    uint32_t block_tiles,
    uint32_t branch_k_tiles,
    uint32_t c_in0,
    uint32_t c_in1,
    uint32_t c_interm,
    uint32_t branches>
FORCE_INLINE void gr_down_phase() {
    static_assert(
        k_tiles % block_tiles == 0 && k_tiles == branches * branch_k_tiles && branches <= 8,
        "K tiles split into one stream of branch_k_tiles per branch, pushed block_tiles at a time");
    matmul_block_init(c_in0, c_in1, 0, 1, 1, 1);
    DataflowBuffer in0(c_in0);
    DataflowBuffer in1(c_in1);
    DataflowBuffer interm(c_interm);
    {
        in0.wait_front(k_tiles);
        tile_regs_acquire();
        for (uint32_t k = 0; k < k_tiles; k += block_tiles) {
            in1.wait_front(block_tiles);
            for (uint32_t kk = 0; kk < block_tiles; ++kk) {
                matmul_block(c_in0, c_in1, k + kk, kk, (k + kk) / branch_k_tiles, 0, 1, 1, 1);
            }
            in1.pop_front(block_tiles);
        }
        tile_regs_commit();
        interm.reserve_back(branches);
        tile_regs_wait();
        pack_reconfig_data_format(c_interm);
        for (uint32_t b = 0; b < branches; ++b) {
            pack_tile(b, c_interm);
        }
        tile_regs_release();
        interm.push_back(branches);
        in0.pop_front(k_tiles);
    }
}
