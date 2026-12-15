// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Subsampler Stage 2 Compute (dw1: 3x3 stride 2 depthwise, packs 2 consecutive h3 rows per output tile).

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t num_pairs = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_in = tt::CBIndex::c_0;      // 40 tiles (5 rows x 8 ct)
    constexpr uint32_t cb_dw1_w = tt::CBIndex::c_1;   // 72 tiles
    constexpr uint32_t cb_dw1_b = tt::CBIndex::c_2;   // 8 tiles
    constexpr uint32_t cb_shift = tt::CBIndex::c_3;   // 6 tiles (0..2 = S_top, 3..5 = S_bot)
    constexpr uint32_t cb_out = tt::CBIndex::c_16;    // 16 tiles (double-buffered 8 tiles)
    constexpr uint32_t cb_sliced = tt::CBIndex::c_24; // 36 tiles (9 taps x 4 ct)

    compute_kernel_hw_startup(cb_in, cb_shift, cb_out);

    cb_wait_front(cb_dw1_w, 72);
    cb_wait_front(cb_dw1_b, 8);
    cb_wait_front(cb_shift, 6);

    for (uint32_t i = 0; i < num_pairs; ++i) {
        cb_wait_front(cb_in, 40);

        for (uint32_t ct0 = 0; ct0 < 8; ct0 += 4) {
            // 1. Compute 9 combined (top h3_a + bot h3_b) sliced taps into cb_sliced[0..35]
            // Note: matmul_tiles(in0, in1) unpacks in1 -> SrcA, in0 -> SrcB!
            reconfig_data_format(cb_in, cb_shift);
            pack_reconfig_data_format(cb_sliced);
            matmul_init(cb_shift, cb_in);
            cb_reserve_back(cb_sliced, 36);
            for (uint32_t kh = 0; kh < 3; ++kh) {
                for (uint32_t kw = 0; kw < 3; ++kw) {
                    const uint32_t tap = kh * 3 + kw;
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < 4; ++j) {
                        matmul_tiles(cb_shift, cb_in, kw, kh * 8 + ct0 + j, j);
                        matmul_tiles(cb_shift, cb_in, 3 + kw, (kh + 2) * 8 + ct0 + j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < 4; ++j) {
                        pack_tile<true>(j, cb_sliced, tap * 4 + j);
                    }
                    tile_regs_release();
                }
            }
            cb_push_back(cb_sliced, 36);

            // 2. Accumulate dw1_b + sum_{tap=0..8} sliced[tap] * dw1_w[tap] in FP32 DST[0..3]
            cb_wait_front(cb_sliced, 36);
            cb_reserve_back(cb_out, 4);
            reconfig_data_format(cb_sliced, cb_dw1_w);
            pack_reconfig_data_format(cb_out);

            tile_regs_acquire();
            copy_init(cb_dw1_b);
            for (uint32_t j = 0; j < 4; ++j) {
                copy_tile(cb_dw1_b, ct0 + j, j);
            }
            mul_init(cb_sliced, cb_dw1_w, true);
            for (uint32_t tap = 0; tap < 9; ++tap) {
                for (uint32_t j = 0; j < 4; ++j) {
                    mul_tiles(cb_sliced, cb_dw1_w, tap * 4 + j, tap * 8 + ct0 + j, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();

            cb_pop_front(cb_sliced, 36);
            cb_push_back(cb_out, 4);
        }

        cb_pop_front(cb_in, 40);
    }

    cb_pop_front(cb_dw1_w, 72);
    cb_pop_front(cb_dw1_b, 8);
    cb_pop_front(cb_shift, 6);
}
