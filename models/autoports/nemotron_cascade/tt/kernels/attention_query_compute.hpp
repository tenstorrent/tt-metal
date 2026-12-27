// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_query.hpp"

namespace cascade_query {
// Four Q tiles and the transposed K page contribute one 1x4 score
// block. Keep the accumulator live for the residual before computing
// maxima. There is no extra K/V read or materialized partial product.
template <uint32_t rows>
ALWI void product(uint32_t q, uint32_t k, uint32_t row, uint32_t dst) {
    matmul_block_k<true>(q, k, row * 4, 0, dst, true, 4, 1, 4, 4, 4);
#ifdef SPLIT_QUERY
    matmul_block_k<true>(q, k, (rows + row) * 4, 0, dst, true, 4, 1, 4, 4, 4);
#ifdef SPLIT_KEY
    // Both first-order corrections enter the same FP32 accumulator.
    matmul_block_k<true>(q, k, row * 4, 16, dst, true, 4, 1, 4, 4, 4);
#ifdef GQA_KEY_BITS
    // A shared K grid makes both low components large enough to matter.
    matmul_block_k<true>(q, k, (rows + row) * 4, 16, dst, true, 4, 1, 4, 4, 4);
#endif
#endif
#endif
}

template <uint32_t rows>
ALWI void materialize(uint32_t q, uint32_t k, uint32_t scores) {
#ifdef SPLIT_QUERY
    cb_wait_front(k, cascade_query::key_tiles);
    cb_reserve_back(scores, rows * 4);
    matmul_block_init<true>(q, k, true, 4, 1, 4);
    for (uint32_t h = 0; h < rows; ++h) {
        tile_regs_acquire();
        product<rows>(q, k, h, 0);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) {
            pack_tile(i, scores);
        }
        tile_regs_release();
    }
    cb_pop_front(k, cascade_query::key_tiles);
    cb_push_back(scores, rows * 4);
#else
    matmul_blocks(q, k, scores, rows, 4, 4, rows, 1, 4, 1, 4, true);
#endif
}
}  // namespace cascade_query
