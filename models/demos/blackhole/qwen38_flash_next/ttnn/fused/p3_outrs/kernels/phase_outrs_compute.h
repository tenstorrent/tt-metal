// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The out-projection + reduce-scatter P3 phases, compute (phase_outrs.h has the roles, CBs and data movement).
// worker(): gated row (W_IN0, KB tiles per push) x this reader's weight columns (W_W, KB x NC tiles per push), fp32
// dest,
//   NC output tiles packed BF16 into W_OUT (gdn_out's worker compute with the row streamed instead of resident).
// sum(): per output tile, the four devices' pieces added in rank order into fp32 dest (each with the zero tile as the
//   second operand, as gdn_out's rs_sum), packed BF16 into S_OUT.
// Each function re-initialises its formats (P3's combo_compute runs other phases' compute between calls).

#pragma once

#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"

#include "phase_outrs_cbs.h"

namespace outrs_phase_compute {

using namespace outrs_phase;
constexpr uint32_t KB = 8, NC = 2, SUM_TILES = 5, DEVICES = 4;
static_assert(NC <= 4 && NC <= OUT_PUSH, "at most four fp32 dest tiles");

// k_tiles: K of this layer's out-projection (the data movement pushes the same blocks and the same ring padding).
FORCE_INLINE void worker(uint32_t k_tiles) {
    reconfig_data_format(W_W, W_IN0);  // matmul: in1 unpacks to SrcA, in0 to SrcB
    pack_reconfig_data_format(W_OUT);
    matmul_init(W_IN0, W_W);
    DataflowBuffer in0(W_IN0);
    DataflowBuffer in1(W_W);
    DataflowBuffer out(W_OUT);
    tile_regs_acquire();
    for (uint32_t k = 0; k < k_tiles; k += KB) {
        const uint32_t n = k_tiles - k < KB ? k_tiles - k : KB;
        in0.wait_front(n);
        in1.wait_front(n * NC);
        for (uint32_t kk = 0; kk < n; ++kk) {
            for (uint32_t j = 0; j < NC; ++j) {
                matmul_tiles(W_IN0, W_W, kk, kk * NC + j, j);
            }
        }
        in1.pop_front(n * NC);
        in0.pop_front(n);
    }
    tile_regs_commit();
    out.reserve_back(OUT_PUSH);
    tile_regs_wait();
    for (uint32_t j = 0; j < NC; ++j) {
        pack_tile(j, W_OUT);
    }
    tile_regs_release();
    out.push_back(OUT_PUSH);
    // the rings' padding (pushed unread by the data movement)
    if (W_PAGES > k_tiles * NC) {
        in1.wait_front(W_PAGES - k_tiles * NC);
        in1.pop_front(W_PAGES - k_tiles * NC);
    }
    if (IN0_PAGES > k_tiles) {
        in0.wait_front(IN0_PAGES - k_tiles);
        in0.pop_front(IN0_PAGES - k_tiles);
    }
}

FORCE_INLINE void sum() {
    DataflowBuffer pieces(S_PIECES);
    DataflowBuffer zero(S_ZERO);
    DataflowBuffer out(S_OUT);
    zero.wait_front(1);  // pushed once per launch, never popped
    pieces.wait_front(SUM_TILES * DEVICES);
    reconfig_data_format(S_PIECES, S_ZERO);
    pack_reconfig_data_format(S_OUT);
    add_init(S_PIECES, S_ZERO, true);
    for (uint32_t j = 0; j < SUM_TILES; ++j) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < DEVICES; ++d) {
            add_tiles(S_PIECES, S_ZERO, j * DEVICES + d, 0, 0);
        }
        tile_regs_commit();
        out.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, S_OUT);
        tile_regs_release();
        out.push_back(1);
    }
    pieces.pop_front(SUM_TILES * DEVICES);
}

}  // namespace outrs_phase_compute
