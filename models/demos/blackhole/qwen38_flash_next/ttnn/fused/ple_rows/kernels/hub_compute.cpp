// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ple_rows hub, compute (HiFi4, fp32 dest): the statistics summed over the mesh's workers (row i of a tile is worker
// i's run; tile = quantity x DEVICES + device), then per (row, branch), in row 0 of a tile:
//   gate = D rsqrt(K / n + eps) rsqrt(Q / n + eps) n^-1/2,  coefficient c = sigmoid(sign(gate) sqrt(max(|gate|, 1e-6))),
//   the gated value's reciprocal rms rsqrt(c^2 V / n + eps).
// Compile-time args: 0 1 / n, 1 eps, 2 n^-1/2 (float bits).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "ple_rows.h"

using namespace ple_rows;

ALWI void rms_reciprocal(uint32_t dst) {  // of a sum
    binop_with_scalar_tile_init();
    mul_unary_tile<DST_ACCUM_MODE, 2>(dst, get_compile_time_arg_val(0), VectorMode::R);
    add_unary_tile<DST_ACCUM_MODE, 2>(dst, get_compile_time_arg_val(1), VectorMode::R);
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Default, DST_ACCUM_MODE, 2>(dst, VectorMode::R);
}

ALWI void pack_out(uint32_t cb, uint32_t n) {
    tile_regs_commit();
    cb_reserve_back(cb, n);
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i, cb);
    }
    tile_regs_release();
    cb_push_back(cb, n);
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_ONES, CB_STATS, CB_TOTAL);
    matmul_block_init(CB_ONES, CB_STATS, 0, 1, 1, 1);
    cb_wait_front(CB_ONES, 1);
    cb_wait_front(CB_STATS, QUANTITIES * DEVICES);
    tile_regs_acquire();
    for (uint32_t q = 0; q < QUANTITIES; ++q) {
        for (uint32_t d = 0; d < DEVICES; ++d) {
            matmul_block(CB_ONES, CB_STATS, 0, q * DEVICES + d, q, 0, 1, 1, 1);
        }
    }
    pack_out(CB_TOTAL, QUANTITIES);

    cb_wait_front(CB_TOTAL, QUANTITIES);
    copy_init(CB_TOTAL);
    tile_regs_acquire();
    copy_tile(CB_TOTAL, 0, 0);
    copy_tile(CB_TOTAL, 1, 1);
    copy_tile(CB_TOTAL, 2, 2);
    rms_reciprocal(0);
    rms_reciprocal(1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(0, 2, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile<DST_ACCUM_MODE, 2>(0, get_compile_time_arg_val(2), VectorMode::R);
    pack_out(CB_GATE, 1);

    cb_wait_front(CB_GATE, 1);
    copy_init(CB_GATE);
    tile_regs_acquire();
    copy_tile(CB_GATE, 0, 0);
    copy_tile(CB_GATE, 0, 1);
    abs_tile_init();
    abs_tile(0);
    clamp_tile_init();
    clamp_tile(0, 0x358637bdu, 0x7f7fffffu);  // 1e-6, the largest float
    sqrt_tile_init();
    sqrt_tile(0);
    sign_tile_init();
    sign_tile(1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    sigmoid_tile_init();
    sigmoid_tile(0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 1);
    copy_init(CB_TOTAL);
    copy_tile(CB_TOTAL, 3, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    rms_reciprocal(1);
    pack_out(CB_SCALES, 2);
    cb_pop_front(CB_GATE, 1);
    cb_pop_front(CB_TOTAL, QUANTITIES);
    cb_pop_front(CB_STATS, QUANTITIES * DEVICES);
    cb_pop_front(CB_ONES, 1);
}
