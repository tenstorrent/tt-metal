// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"

#ifdef INK_ALTERNATE_X
#include "../attention/half.hpp"
#endif

namespace ink {
// One N tile per worker. The input stays local while streamed weight blocks are consumed.
template <uint32_t X, uint32_t W, uint32_t Y, uint32_t K, uint32_t Block>
inline void project() {
    static_assert(K % Block == 0);
    DataflowBuffer x(X), w(W), y(Y);
#ifdef INK_DECODE_BLOCK_K
    // Both projections have full tiles, even when only one row is live.
    // The controller has its own potentially compressed tile layout.
    constexpr bool blocked = (X == 0 && W == 48 && K == 72) || (X == 3 && W == 1 && K == 24);
#else
    constexpr bool blocked = false;
#endif
    matmul_block_init<blocked>(X, W, 0, 1, 1, 1);
#ifdef INK_ALTERNATE_X
    if constexpr (X == 0 && W == 48 && K == 72) {
        attn::half_inputs<false>();
    }
#endif
    tile_regs_acquire();
    for (uint32_t k = 0; k < K; k += Block) {
        x.wait_front(k + Block);
        w.wait_front(Block);
        if constexpr (blocked) {
            matmul_block_k<true>(X, W, k, 0, 0, 0, 1, 1, 1, Block, 1);
        } else {
            for (uint32_t j = 0; j < Block; ++j) {
                matmul_block(X, W, k + j, j, 0, 0, 1, 1, 1);
            }
        }
        w.pop_front(Block);
    }
    tile_regs_commit();
    x.pop_front(K);
    y.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, Y);
    tile_regs_release();
    y.push_back(1);
}
}  // namespace ink
