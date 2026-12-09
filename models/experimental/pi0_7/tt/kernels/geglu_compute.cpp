// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused geglu: compute. Phase 1: g = gelu_tanh(gate) for the core's n tiles; phase 2: out = up * g (FPU).
// Each init runs once per phase. Runtime args: n
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_up = 0, cb_gate = 1, cb_out = 16, cb_g = 24;
    init_sfpu(cb_gate, cb_g);
    cb_wait_front(cb_gate, n);
    cb_reserve_back(cb_g, n);
    copy_tile_init(cb_gate);
    gelu_tanh_tile_init();
    for (uint32_t t = 0; t < n; ++t) {
        tile_regs_acquire();
        copy_tile(cb_gate, t, 0);
        gelu_tanh_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_g);
        tile_regs_release();
    }
    cb_push_back(cb_g, n);
    cb_pop_front(cb_gate, n);
    cb_wait_front(cb_g, n);
    cb_wait_front(cb_up, n);
    binary_op_init_common(cb_up, cb_g, cb_out);
    mul_tiles_init(cb_up, cb_g);
    for (uint32_t t = 0; t < n; ++t) {
        tile_regs_acquire();
        mul_tiles(cb_up, cb_g, t, t, 0);
        tile_regs_commit();
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
    cb_pop_front(cb_up, n);
    cb_pop_front(cb_g, n);
}
