// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/gemm.hpp"

namespace ink::control {
// The same activation tile contains the high and low terms in separate
// rows. Stream each masked weight bank once and keep both sums in FP32
// DEST across passes. The caller combines the two terms after packing.
template <unsigned X, unsigned W, unsigned Y, unsigned K, unsigned Block, unsigned Planes>
inline void split_project() {
    static_assert(Planes == 2 || Planes == 4 || Planes == 8);
    static_assert(K % Block == 0);
    DataflowBuffer x(X), w(W), y(Y);
    x.wait_front(K);
    matmul_block_init(X, W);
    tile_regs_acquire();
    for (unsigned p = 0; p < Planes; ++p) {
        for (unsigned k = 0; k < K; k += Block) {
            w.wait_front(Block);
            for (unsigned j = 0; j < Block; ++j) {
                matmul_block(X, W, k + j, j, 0, 0, 1, 1, 1);
            }
            w.pop_front(Block);
        }
    }
    tile_regs_commit();
    x.pop_front(K);
    y.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, Y);
    tile_regs_release();
    y.push_back(1);
}
}  // namespace ink::control
