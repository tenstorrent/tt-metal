// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// RoPE core compute: cos, sin of 1024 a + b by angle addition; [set][cos x 2, sin x 2]
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/compute.hpp"
void kernel_main() {
    compute_kernel_hw_startup(d::F32, d::F32, d::F32);
    copy_init(d::F32);
    for (uint32_t s = STAGE_A ? 0 : 1; s < 1 + STAGE_B; ++s) {
        c::take(d::T_EV);
        for (uint32_t j = 0; j < 2 * d::PIECES; ++j) {
            const uint32_t i = j / d::PIECES, p = j % d::PIECES;
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; ++k) {  // cos A, sin A, cos B, sin B
                copy_tile(d::F32, d::R_TAB / 2 + 8 * (s * d::PIECES + p) + 2 * k + i, k);
            }
            c::mul(0, 2, 4);
            c::mul(1, 3, 5);
            c::sub(4, 5, 4);
            c::mul(1, 2, 5);
            c::mul(0, 3, 6);
            c::add(5, 6, 5);
            c::begin_pack();
            c::put(d::F32, d::R_OUT / 2 + d::PIECES * (4 * s + i) + p, 2, 4, 2 * d::PIECES);
            tile_regs_release();
        }
        c::push(d::T_OUT);
    }
}
