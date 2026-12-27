// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Prep core of q head h, compute: norm, gains and RoPE of q and of the block's k; attention inside the block; sum of all parts, division.
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/compute.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/clear_rows.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/mask.hpp"
void kernel_main() {
    const uint32_t h = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(d::A16, d::T16, d::A16);
    d::await_inputs(d::launch());
    uint32_t part[d::PIECES][d::NS + 1], np[d::PIECES];
    // The rounding of the sum depends on which parts are added in pairs. With more than 4 groups, and with 32 rows, cores 2 k and 2 k + 1
    // are a pair, zeros where one has no block, so that a group's sum does not depend on the others; else it can, in the last bits.
    for (uint32_t p = 0; p < d::PIECES; ++p) {
        uint32_t n = 0;
        for (uint32_t i = 0; i < d::NS; ++i) {
            if (d::blocks_on(i, p)) {
                part[p][n++] = d::P_SLOT + 5 * (d::PIECES * i + p);
            } else if ((d::crowded[p] || d::TWO) && d::blocks_on(i ^ 1, p)) {
                part[p][n++] = d::P_Z;
            }
        }
        part[p][n++] = d::P_SLOT + 5 * (d::PIECES * d::NS + p);  // the block itself
        np[p] = n;
    }
    const auto tile = [&](uint32_t p, uint32_t i, uint32_t t) { return i < np[p] && part[p][i] != d::P_Z ? part[p][i] + t : d::P_Z; };
    const uint32_t q = d::QP + 4 * d::PIECES * h, v32 = d::P_V32 * d::TP16 / 2048, k32 = d::P_K32 * d::TP16 / 2048;
    c::take(d::T_EV);
    for (uint32_t l = 0; l < LAYERS; ++l) {
        for (uint32_t k = 0; k < 2; ++k) {
            c::take(d::T_EV);
            for (uint32_t p = 0; p < d::PIECES; ++p) {
                tile_regs_acquire();
                c::from(d::A16);
                for (uint32_t i = 0; i < 4; ++i) {
                    copy_tile(d::A16, (k ? d::P_K : d::P_Q) + d::PIECES * i + p, i);
                }
                c::norm_rope(d::P_GAIN / 2 + 8 * l + 4 * k, d::P_ROPE / 2 + p, d::PIECES);
                if (k && ROWS < 16) {  // keys no query may see
                    clear_rows_init();
                    for (uint32_t i = 0; i < 4; ++i) {
                        clear_rows(i);
                    }
                }
                c::begin_pack();
                if (k) {
                    if constexpr (ROWS >= 16) {  // the upper halves of 32-row tiles; prep_n.cpp has zeroed the lower ones
                        c::put(d::A16, d::P_K32 + 8 * p, 4, 0, 2);
                    } else {  // whole 32-row tiles, all but rows 0-7 cleared (clear_rows.hpp); the packer's loop needs an init, a format change keeps it
                        pack_init(d::T16);
                        c::put(d::T16, k32, 4);
                        pack_init(d::A16);
                    }
                } else {
                    c::put(d::A16, q + 4 * p, 4);
                }
                tile_regs_release();
            }
            k ? c::fence() : c::push(d::T_OUT);
        }
        for (uint32_t p = 0; p < d::PIECES; ++p) {
            reconfig_full_operand<SrcOrder::Reverse>(d::A16, d::T16);
            matmul_block_init(d::A16, d::T16, 1, 1, 1, 1);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                matmul_block(d::A16, d::T16, q + 4 * p + i, k32 + 4 * p + i, 0, 1, 1, 1, 1);
            }
            exp_tile_init<false>();
            exp_tile<false>(0, c::TOP);
            c::from(d::A16);
            copy_tile(d::A16, d::P_GM + p, 1);
            apply_mask_init();
            apply_mask(0, 1);
            c::begin_pack();
            c::put(d::A16, d::P_E, 1);
            tile_regs_release();
            c::fence();
            reconfig_full_operand<SrcOrder::Reverse>(d::A16, d::T16);
            matmul_block_init(d::A16, d::T16, 0, 4, 1, 1);
            tile_regs_acquire();
            matmul_block(d::A16, d::T16, d::P_E, v32 + 4 * p, 0, 0, 4, 1, 1);
            c::from(d::A16);
            copy_tile(d::A16, d::P_E, 4);
            c::sum_rows(4);
            c::begin_pack();
            c::put(d::A16, d::P_SLOT + 5 * (d::PIECES * d::NS + p), 5);
            tile_regs_release();
        }
        c::fence();

        c::take(d::T_EV);
        for (uint32_t p = 0; p < d::PIECES; ++p) {
            tile_regs_acquire();
            reconfig_full_operand(d::A16, d::A16);
            for (uint32_t i = 0; i < np[p]; i += 2) {
                add_init(d::A16, d::A16, i > 0);
                for (uint32_t t = 0; t < 5; ++t) {
                    add_tiles(d::A16, d::A16, tile(p, i, t), tile(p, i + 1, t), t);
                }
            }
            recip_tile_init();
            recip_tile(4, c::TOP);
            sfpu_mul_bcast_col_init();
            for (uint32_t i = 0; i < 4; ++i) {
                sfpu_mul_bcast_col(i, 4, c::TOP);
            }
            c::begin_pack();
            c::put(d::A16, d::P_OUT + p, 4, 0, d::PIECES);
            tile_regs_release();
        }
        c::push(d::T_OUT);
    }
}
