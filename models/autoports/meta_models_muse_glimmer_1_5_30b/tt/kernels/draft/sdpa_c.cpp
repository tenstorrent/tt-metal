// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// SDPA core i of KV head x, compute: per q head e = exp(q @ k^T), 0 where masked, over its blocks, e @ v and the row sums of the same rounded e.
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/compute.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/mask.hpp"
void kernel_main() {
    const uint32_t x = get_arg_val<uint32_t>(0), i = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(d::A16, d::KV, d::A16);
    d::await_inputs(d::launch());
    const uint32_t nb = d::blocks_on(i);
    if (!nb) {
        return;
    }
    for (uint32_t l = 0; l < LAYERS; ++l) {
        c::take(d::T_EV);  // the layer's blocks are complete
        for (uint32_t h = 0; h < 4; ++h) {
            const uint32_t q = d::Q + 16 * x + 4 * h;
            c::take(d::T_EV);
            for (uint32_t b = 0; b < nb; ++b) {
                reconfig_full_operand<SrcOrder::Reverse>(d::A16, d::KV);
                matmul_block_init(d::A16, d::KV, 1, 4, 1, 4);
                tile_regs_acquire();
                for (uint32_t t = 0; t < 4; ++t) {
                    matmul_block(d::A16, d::KV, q + t, d::slot(l, b) * 32 + 4 * t, 0, 1, 4, 1, 4);
                }
                exp_tile_init<false>();
                for (uint32_t t = 0; t < 4; ++t) {
                    exp_tile<false>(t, c::TOP);
                }
                c::from(d::A16);
                for (uint32_t t = 0; t < 4; ++t) {
                    copy_tile(d::A16, d::S_MASK + 4 * b + t, 4 + t);
                }
                apply_mask_init();
                for (uint32_t t = 0; t < 4; ++t) {
                    apply_mask(t, 4);
                }
                c::begin_pack();
                c::put(d::A16, d::S_E + 4 * b, 4);
                tile_regs_release();
            }
            c::fence();
            tile_regs_acquire();
            reconfig_full_operand<SrcOrder::Reverse>(d::A16, d::KV);
            matmul_block_init(d::A16, d::KV, 0, 4, 1, 4);
            for (uint32_t b = 0; b < nb; ++b) {
                for (uint32_t t = 0; t < 4; ++t) {
                    matmul_block(d::A16, d::KV, d::S_E + 4 * b + t, d::slot(l, b) * 32 + 16 + 4 * t, 0, 0, 4, 1, 4);
                }
            }
            reconfig_full_operand(d::A16, d::A16);
            add_init(d::A16, d::A16, true);
            for (uint32_t t = 0; t < 2 * nb; ++t) {
                add_tiles(d::A16, d::A16, d::S_E + 2 * t, d::S_E + 2 * t + 1, 4);
            }
            c::sum_rows(4);
            c::begin_pack();
            c::put(d::A16, d::S_OUT + 5 * h, 5);
            tile_regs_release();
            c::push(d::T_OUT);
        }
    }
}
