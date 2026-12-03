// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// causal_conv1d_silu compute (op.py). Per input tile x[t] (CB_X) and its shifted tiles x[t-1], x[t-2], x[t-3] (CB_S,
// in that order), with the tap tiles w0..w3 of the unit's channel tile (CB_W):
//   acc = x[t-3] * w0; acc = acc + x[t-2] * w1; acc = acc + x[t-1] * w2; acc = acc + x[t] * w3; out = silu(acc)
// Every operand is copied into DST unpacked to fp32 (exact) and every step is the SFPU op stock binary_ng / unary run
// for fp32 operands, in the stock order, so the result matches GatedDeltaNet.causal_conv_silu bit for bit.
// Compile-time: St, B, BATCH. Runtime: first unit, unit count.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

namespace {

constexpr uint32_t CB_X = 0;
constexpr uint32_t CB_S = 1;
constexpr uint32_t CB_W = 2;
constexpr uint32_t CB_OUT = 16;

FORCE_INLINE void load(uint32_t cb, uint32_t i, uint32_t d) {
    copy_init(cb);
    copy_tile(cb, i, d);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t B = get_compile_time_arg_val(1);
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    if (n == 0) {
        return;
    }
    compute_kernel_hw_startup(CB_X, CB_OUT);
    uint32_t cur_ct = 0xFFFFFFFFu;
    for (uint32_t u = u0; u < u0 + n; ++u) {
        const uint32_t ct = u / B;
        if (ct != cur_ct) {
            if (cur_ct != 0xFFFFFFFFu) {
                cb_pop_front(CB_W, 4);
            }
            cur_ct = ct;
            cb_wait_front(CB_W, 4);
        }
        for (uint32_t st = 0; st < St; ++st) {
            cb_wait_front(CB_X, 1);
            cb_wait_front(CB_S, 3);
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();
            load(CB_S, 2, 0);  // x[t-3]
            load(CB_W, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            for (uint32_t j = 1; j < 4; ++j) {
                if (j < 3) {
                    load(CB_S, 2 - j, 1);  // x[t-3+j]
                } else {
                    load(CB_X, 0, 1);  // x[t]
                }
                load(CB_W, j, 2);
                mul_binary_tile_init();
                mul_binary_tile(1, 2, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            silu_tile_init();
            silu_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_OUT);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
            cb_pop_front(CB_S, 3);
            cb_pop_front(CB_X, 1);
        }
    }
    cb_pop_front(CB_W, 4);
}
