// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_SWIGLU_GLUE (tt/fused_swiglu_glue.py). Same kernel as the ttsim bench case swiglu_glue (bit-exact vs the
// stock chain on the simulator). Fused SwiGLU glue, compute: act = silu(min(g, L)) * max(min(u, L), -L), one tile at a
// time, in the order the stock binary_ng SFPU path uses for ttnn.multiply with input activations, so the result can be
// bit-exact with the unfused chain:
//   preprocess LHS/RHS: copy to DST, activation chain, pack to a bf16 CB   (binary_ng
//   .../compute/eltwise_utils_sfpu.hpp:18-52) binary: copy both activated tiles to DST 0/1, mul_binary_tile, pack
//   (.../compute/eltwise_binary_sfpu_no_bcast.cpp:45-88)
// The activation calls are what unary_op_utils.cpp:586-623 (MAXIMUM / MINIMUM) and :917 (SILU) generate.
//
// Compile-time args: 0 cb_gate, 1 cb_up, 2 cb_out, 3 cb_gate_act, 4 cb_up_act, 5 fp32 bits of +L, 6 fp32 bits of -L
// Runtime args:      0 tiles of this core
// SG_BROKEN_MATH:    deliberately broken variant: silu skipped, so S2 must fail.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_gate = get_compile_time_arg_val(0);
    constexpr uint32_t cb_up = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gate_act = get_compile_time_arg_val(3);
    constexpr uint32_t cb_up_act = get_compile_time_arg_val(4);
    constexpr uint32_t lim = get_compile_time_arg_val(5);
    constexpr uint32_t neg_lim = get_compile_time_arg_val(6);

    compute_kernel_hw_startup(cb_gate_act, cb_out);
    copy_init(cb_gate_act);

    for (uint32_t t = 0; t < n; ++t) {
        // gate: min(x, L), silu -> cb_gate_act (bf16)
        reconfig_data_format_srca(cb_gate_act, cb_gate);
        pack_reconfig_data_format(cb_out, cb_gate_act);
        cb_wait_front(cb_gate, 1);
        cb_reserve_back(cb_gate_act, 1);
        tile_regs_acquire();
        copy_init(cb_gate);
        copy_tile(cb_gate, 0, 0);
        unary_min_tile_init();
        unary_min_tile(0, lim);
#ifndef SG_BROKEN_MATH
        silu_tile_init();
        silu_tile(0);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_gate_act);
        tile_regs_release();
        cb_pop_front(cb_gate, 1);
        cb_push_back(cb_gate_act, 1);
        reconfig_data_format_srca(cb_gate, cb_gate_act);
        pack_reconfig_data_format(cb_gate_act, cb_out);

        // up: min(x, L), max(x, -L) -> cb_up_act (bf16)
        reconfig_data_format_srca(cb_gate_act, cb_up);
        pack_reconfig_data_format(cb_out, cb_up_act);
        cb_wait_front(cb_up, 1);
        cb_reserve_back(cb_up_act, 1);
        tile_regs_acquire();
        copy_init(cb_up);
        copy_tile(cb_up, 0, 0);
        unary_min_tile_init();
        unary_min_tile(0, lim);
        unary_max_tile_init();
        unary_max_tile(0, neg_lim);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_up_act);
        tile_regs_release();
        cb_pop_front(cb_up, 1);
        cb_push_back(cb_up_act, 1);
        reconfig_data_format_srca(cb_up, cb_gate_act);
        pack_reconfig_data_format(cb_up_act, cb_out);

        // product: both activated tiles to DST 0 / 1, SFPU multiply into DST 0 -> cb_out
        cb_wait_front(cb_gate_act, 1);
        cb_wait_front(cb_up_act, 1);
        cb_reserve_back(cb_out, 1);
        mul_binary_tile_init();
        tile_regs_acquire();
        copy_init(cb_gate_act);
        copy_tile(cb_gate_act, 0, 0);
        reconfig_data_format_srca(cb_gate_act, cb_up_act);
        copy_init(cb_up_act);
        copy_tile(cb_up_act, 0, 1);
        mul_binary_tile(0, 1, 0);
        reconfig_data_format_srca(cb_up_act, cb_gate_act);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_gate_act, 1);
        cb_pop_front(cb_up_act, 1);
    }
}
