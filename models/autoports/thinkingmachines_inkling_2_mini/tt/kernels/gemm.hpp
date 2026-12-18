// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"

namespace ink {
// One N tile per worker. The input stays local while streamed weight blocks are consumed.
template <uint32_t X, uint32_t W, uint32_t Y, uint32_t K, uint32_t Block>
inline void project() {
    static_assert(K % Block == 0);
    DataflowBuffer x(X), w(W), y(Y);
    matmul_block_init(X, W, 0, 1, 1, 1);
    tile_regs_acquire();
    for (uint32_t k = 0; k < K; k += Block) {
        x.wait_front(k + Block);
        w.wait_front(Block);
        for (uint32_t j = 0; j < Block; ++j) {
            matmul_block(X, W, k + j, j, 0, 0, 1, 1, 1);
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
