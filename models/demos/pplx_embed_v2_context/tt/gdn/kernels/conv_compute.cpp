// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN causal conv + SiLU, compute, per batch of n <= G rows (r0 + t) of one column tile c:
//   step 1, per row: xs_d = S_d @ x_t + P_d @ x_{t-1}  (d = 1..3: rows shifted down by d, the top d rows from the
//           previous row tile: x_{-1} = the reader's prev tile; the P_d terms skipped at a sequence start = zero
//           history). Exact: 0/1 matrices, one non-zero term per element, fp32 dest. Packed to cb_xs (3 per row).
//   step 2, per row: out = silu(x_t @ D_0 + sum_d xs_d @ D_d),  D_d = diag(tap 3-d of the 32 channels of c).
// Batching keeps the pack -> unpack round trip of step 1 off the per-row critical path (dest double buffering
// overlaps row t's pack with row t+1's math). Matmul operands: in0 -> srcB, in1 -> srcA; all bf16.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t mt = get_compile_time_arg_val(1);
    constexpr uint32_t G = get_compile_time_arg_val(2);
    constexpr uint32_t MODE = get_compile_time_arg_val(3);  // debug: 1 = no math (dataflow floor)
    const uint32_t l_start = get_arg_val<uint32_t>(0);
    const uint32_t l_count = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_x = 0, cb_s = 1, cb_w = 3, cb_xs = 4, cb_sp = 6, cb_out = 16;

    compute_kernel_hw_startup(cb_s, cb_x, cb_xs);
    cb_wait_front(cb_s, 6);  // [S1, S2, S3, P1, P2, P3]
    uint32_t L = l_start;
    const uint32_t end = l_start + l_count;
    while (L < end) {
        const uint32_t r = L % R;
        const uint32_t seg = (end - L < R - r) ? end - L : R - r;
        cb_wait_front(cb_w, 4);
        for (uint32_t j = 0; j < seg; j += G) {
            const uint32_t r0 = r + j;
            const uint32_t n = (seg - j < G) ? seg - j : G;
            cb_wait_front(cb_sp, 1);
            cb_wait_front(cb_x, G);
            cb_reserve_back(cb_xs, 3 * G);
            for (uint32_t t = 0; t < (MODE == 1 ? 0 : n); t++) {
                matmul_init(cb_s, cb_x);
                tile_regs_acquire();
                for (uint32_t d = 0; d < 3; d++) {
                    matmul_tiles(cb_s, cb_x, d, t, d);
                }
                if ((r0 + t) % mt != 0) {
                    if (t == 0) {
                        matmul_init(cb_s, cb_sp);
                        for (uint32_t d = 0; d < 3; d++) {
                            matmul_tiles(cb_s, cb_sp, 3 + d, 0, d);
                        }
                    } else {
                        for (uint32_t d = 0; d < 3; d++) {
                            matmul_tiles(cb_s, cb_x, 3 + d, t - 1, d);
                        }
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < 3; d++) {
                    pack_tile(d, cb_xs);
                }
                tile_regs_release();
            }
            cb_push_back(cb_xs, 3 * G);
            cb_wait_front(cb_xs, 3 * G);
            matmul_init(cb_x, cb_w);
            for (uint32_t t = 0; t < n; t++) {
                cb_reserve_back(cb_out, 1);
                if constexpr (MODE == 1) {
                    cb_push_back(cb_out, 1);
                    continue;
                }
                tile_regs_acquire();
                matmul_tiles(cb_x, cb_w, t, 0, 0);
                for (uint32_t d = 0; d < 3; d++) {
                    matmul_tiles(cb_xs, cb_w, 3 * t + d, d + 1, 0);
                }
                silu_tile_init();
                silu_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, 1);
                matmul_init(cb_x, cb_w);
            }
            cb_pop_front(cb_xs, 3 * G);
            cb_pop_front(cb_x, G);
            cb_pop_front(cb_sp, 1);
        }
        cb_pop_front(cb_w, 4);
        L += seg;
    }
}
