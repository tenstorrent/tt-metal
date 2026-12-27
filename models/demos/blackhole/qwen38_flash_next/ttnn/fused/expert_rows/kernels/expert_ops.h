// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows compute: h = silu(gate) * up * weight on faces 0 and 1 (the rows' faces), four rows per two iterations.
#pragma once
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "expert_rows.h"

namespace expert_ops {

// The unpackers' operands. The rows' 16 x 32 tiles have the weights' face height; 8 x 32 ones change the tile shape
// with the format.
ALWI void operands(uint32_t srca, uint32_t srcb) {
    if constexpr (TILE_ROWS == 16) {
        reconfig_data_format(srca, srcb);
    } else {
        reconfig_full_operand(srca, srcb);
    }
}
ALWI void operand_a(uint32_t srca) {
    if constexpr (TILE_ROWS == 16) {
        reconfig_data_format_srca(srca);
    } else {
        reconfig_full_operand_srca(srca);
    }
}

template <int iterations>
ALWI void silu_rows(uint32_t dst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, iterations), dst, VectorMode::R));
}

template <int iterations>
ALWI void mul_rows(uint32_t a, uint32_t b, uint32_t out) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_mul,
        (APPROX, ckernel::BinaryOp::MUL, iterations, DST_ACCUM_MODE),
        a,
        b,
        out,
        VectorMode::R)));
}

// gu_cb: (gate, up) tile pairs of `columns` columns; score_cb: one tile, row r = row r's weight.  Both tile buffers go
// round whole (`most` columns, the unused pages skipped), so a tile index never crosses a buffer's end.
template <uint32_t rows, uint32_t most>
ALWI void intermediate(uint32_t gu_cb, uint32_t columns, uint32_t score_cb, uint32_t h_cb) {
    constexpr int iterations = 2 * ((rows + 3) / 4);
    cb_reserve_back(gu_cb, 2 * (most - columns));
    cb_push_back(gu_cb, 2 * (most - columns));
    cb_wait_front(gu_cb, 2 * most);
    cb_reserve_back(h_cb, most);
    operand_a(gu_cb);
    pack_reconfig_data_format(h_cb);
    for (uint32_t done = 0; done < columns;) {
        // the products of up to three columns, then the weights beside them: these may still be on their way
        const uint32_t left = columns - done, batch = left < 3 ? left : 3;
        tile_regs_acquire();
        copy_init(gu_cb);
        silu_tile_init();
        mul_binary_tile_init();
        for (uint32_t j = 0; j < batch; ++j) {
            copy_tile(gu_cb, 2 * (done + j), j);
            copy_tile(gu_cb, 2 * (done + j) + 1, j + 1);
            silu_rows<iterations>(j);
            mul_rows<iterations>(j, j + 1, j);
        }
        cb_wait_front(score_cb, 1);
        copy_init(score_cb);
        copy_tile(score_cb, 0, batch);
        for (uint32_t j = 0; j < batch; ++j) {
            mul_rows<iterations>(j, batch, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < batch; ++j) {
            pack_tile(j, h_cb);
        }
        tile_regs_release();
        done += batch;
    }
    cb_push_back(h_cb, most);
    cb_pop_front(gu_cb, 2 * most);
    cb_pop_front(score_cb, 1);
}

}  // namespace expert_ops
