// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Owner of a row or two, compute: scores[a][b] = unary[b] + sum over r of pred[a][r] g[r] succ[b][r], a, b < 16. A tile of T holds pred in its rows
// 0-15 and succ in its rows 16-31, so the product with T^T has the scores in its columns 16-31.
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/compute.hpp"
namespace {
void score(uint32_t at) {  // the row's buffers: from tile `at` on, of 2048 B
    const uint32_t t = at + d::OWN_T / 2048, pg = 2 * at + d::OWN_PG / 1024;
    c::take(d::T_EV);
    for (uint32_t b = 0; b < 8; b += 4) {
        tile_regs_acquire();
        c::from(d::T16);
        for (uint32_t i = 0; i < 4; ++i) {
            copy_tile(d::T16, t + b + i, i);
        }
        c::from(d::O32);
        for (uint32_t i = 0; i < 4; ++i) {
            copy_tile(d::O32, at + d::OWN_G / 2048 + b + i, 4 + i);
        }
        sfpu_mul_bcast_row_init();
        for (uint32_t i = 0; i < 4; ++i) {
            sfpu_mul_bcast_row(i, 4 + i);
        }
        c::begin_pack();
        c::put(d::O16, pg + b, 4);
        tile_regs_release();
    }
    c::fence();
    tile_regs_acquire();
    c::fine_init(d::O16, d::T16, 1, 1);
    for (uint32_t i = 0; i < 8; ++i) {
        c::fine(d::O16, d::T16, pg + i, t + i, 0, 1);
    }
    c::from(d::O32);
    copy_tile(d::O32, at + d::OWN_U / 2048, 1);
    sfpu_add_bcast_row_init();
    sfpu_add_bcast_row(0, 1);
    c::begin_pack();
    c::put(d::O32, at + d::OWN_S / 2048, 1);
    tile_regs_release();
    c::push(d::T_OUT);
}
}  // namespace
void kernel_main() {
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(d::O16, d::T16, d::O16);
    const uint32_t n = d::launch();
    if (r0 >= ROWS) {
        return;
    }
    d::await_inputs(n);
    for (uint32_t r = r0; r < r0 + (d::TWO ? 2 : 1); ++r) {
        if (!d::is_leader(r)) {
            score(d::own(r) / 2048);
        }
    }
}
