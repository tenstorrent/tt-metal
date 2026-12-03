// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LAB E7 compute: fused RMS norm over H, a core's (nrow x ncol) tiles of x.
//   per row tile r: S = sum_j x_j * x_j (ELWMUL accumulates into DEST, fp32)
//       XCH 0: S -> cb_part (fp32 4 KB, multicast whole to the group)
//       XCH 1: S -> cb_s; V = J x S^T (matmul, in1 transposed: every row of V = the 32 row sums) -> cb_part;
//              the movers send only row c of V (2 x 64 B) to the group: the gather tile G' has row c = core c's sums
//   x_j * g_j (row bcast) -> cb_xg (bf16, resident)
//   per row tile r (scale):
//       XCH 0: REDUCE_ROW over the C gathered tiles (scaler 1/H) -> mean(x^2) in column 0
//       XCH 1: transpose G' -> cb_tmp (fp32); REDUCE_ROW (scaler 1/H) -> mean(x^2) in column 0
//     + eps, rsqrt (SFPU) -> cb_scale (fp32); y_j = xg_j * scale (col bcast) -> cb_out (resident, never popped)
//   PIPE 1: the scale/apply of row tile r runs right after its partial and x*g (y of r leaves while later rows load).
#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"

constexpr uint32_t DH = 4;  // fp32 DEST half

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_g = get_compile_time_arg_val(1);
constexpr uint32_t cb_scaler = get_compile_time_arg_val(2);
constexpr uint32_t cb_part = get_compile_time_arg_val(3);
constexpr uint32_t cb_gath = get_compile_time_arg_val(4);
constexpr uint32_t cb_scale = get_compile_time_arg_val(5);
constexpr uint32_t cb_xg = get_compile_time_arg_val(6);
constexpr uint32_t cb_out = get_compile_time_arg_val(7);
constexpr uint32_t eps_bits = get_compile_time_arg_val(8);
constexpr uint32_t DBG = get_compile_time_arg_val(9);
constexpr uint32_t XCH = get_compile_time_arg_val(10) ? 1 : 0;  // 1 and 2 differ only in the movers
constexpr uint32_t cb_ones = get_compile_time_arg_val(11);
constexpr uint32_t cb_s = get_compile_time_arg_val(12);
constexpr uint32_t cb_tmp = get_compile_time_arg_val(13);
constexpr uint32_t PIPE = get_compile_time_arg_val(14);

inline void pack_one(uint32_t cb) {
    tile_regs_commit();
    cb_reserve_back(cb, 1);
    tile_regs_wait();
    pack_tile(0, cb);
    tile_regs_release();
    cb_push_back(cb, 1);
}

inline void partial_and_xg(uint32_t r, uint32_t ncol) {
    const uint32_t base = r * ncol;
    // partial sum of squares, element-wise, accumulated in one DEST tile
    reconfig_data_format(cb_x, cb_x);
    pack_reconfig_data_format(XCH ? cb_s : cb_part);
    mul_init(cb_x, cb_x);
    tile_regs_acquire();
    for (uint32_t j = 0; j < ncol; ++j) {
        cb_wait_front(cb_x, base + j + 1);
        mul_tiles(cb_x, cb_x, base + j, base + j, 0);
    }
    if constexpr (XCH == 0) {
        pack_one(cb_part);
    } else {
        pack_one(cb_s);
        // V = J x S^T: row i of V = (sum_k S[r][k])_r for every i
        cb_wait_front(cb_s, 1);
        reconfig_data_format(cb_s, cb_ones);  // matmul: in1 (S) -> srcA, in0 (J) -> srcB
        pack_reconfig_data_format(cb_part);
        matmul_init(cb_ones, cb_s, 1);
        tile_regs_acquire();
        matmul_tiles(cb_ones, cb_s, 0, 0, 0);
        pack_one(cb_part);
        cb_pop_front(cb_s, 1);
    }

    // x * g
    reconfig_data_format(cb_x, cb_g);
    pack_reconfig_data_format(cb_xg);
    mul_bcast_rows_init(cb_x, cb_g);
    for (uint32_t j0 = 0; j0 < ncol; j0 += DH) {
        const uint32_t n = (ncol - j0) < DH ? (ncol - j0) : DH;
        tile_regs_acquire();
        for (uint32_t k = 0; k < n; ++k) {
            mul_tiles_bcast_rows(cb_x, cb_g, base + j0 + k, j0 + k, k);
        }
        tile_regs_commit();
        cb_reserve_back(cb_xg, n);
        tile_regs_wait();
        for (uint32_t k = 0; k < n; ++k) {
            pack_tile(k, cb_xg);
        }
        tile_regs_release();
        cb_push_back(cb_xg, n);
    }
}

inline void scale_and_apply(uint32_t ncol, uint32_t C) {
    DeviceZoneScopedN("E7_CP_APPLY");
    const uint32_t ng = XCH ? 1 : C;
    {
        DeviceZoneScopedN("E7_CP_GWAIT");
        cb_wait_front(cb_gath, ng);
    }
    uint32_t cb_red = cb_gath;
    if constexpr (XCH == 1) {
        // G'[c][r] -> G[r][c]
        reconfig_data_format_srca(cb_gath);
        pack_reconfig_data_format(cb_tmp);
        transpose_init(cb_gath);
        tile_regs_acquire();
        transpose_tile(cb_gath, 0, 0);
        pack_one(cb_tmp);
        cb_wait_front(cb_tmp, 1);
        cb_red = cb_tmp;
    }
    // scale = rsqrt(rowsum / H + eps), in column 0
    reconfig_data_format(cb_scaler, cb_red);
    pack_reconfig_data_format(cb_scale);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_red, cb_scaler, cb_scale);
    tile_regs_acquire();
    const uint32_t nred = XCH ? 1 : C;
    for (uint32_t c = 0; c < nred; ++c) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_red, cb_scaler, c, 0, 0);
    }
    reduce_uninit();
    binop_with_scalar_tile_init();
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    pack_one(cb_scale);
    cb_pop_front(cb_gath, ng);
    if constexpr (XCH == 1) {
        cb_pop_front(cb_tmp, 1);
    }

    // y = xg * scale (column bcast)
    cb_wait_front(cb_scale, 1);
    cb_wait_front(cb_xg, ncol);
    reconfig_data_format(cb_xg, cb_scale);
    pack_reconfig_data_format(cb_out);
    if constexpr (DBG == 1) {
        copy_init(cb_xg);
    } else {
        mul_bcast_cols_init(cb_xg, cb_scale);
    }
    for (uint32_t j0 = 0; j0 < ncol; j0 += DH) {
        const uint32_t n = (ncol - j0) < DH ? (ncol - j0) : DH;
        tile_regs_acquire();
        for (uint32_t k = 0; k < n; ++k) {
            if constexpr (DBG == 1) {
                copy_tile(cb_xg, j0 + k, k);
            } else {
                mul_tiles_bcast_cols(cb_xg, cb_scale, j0 + k, 0, k);
            }
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, n);
        tile_regs_wait();
        for (uint32_t k = 0; k < n; ++k) {
            pack_tile(k, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, n);
    }
    cb_pop_front(cb_xg, ncol);
    cb_pop_front(cb_scale, 1);
}

void kernel_main() {
    const uint32_t nrow = get_arg_val<uint32_t>(0);
    const uint32_t ncol = get_arg_val<uint32_t>(1);
    const uint32_t C = get_arg_val<uint32_t>(2);

    compute_kernel_hw_startup(cb_x, cb_x, cb_part);
    cb_wait_front(cb_g, ncol);
    if constexpr (XCH == 1) {
        cb_wait_front(cb_ones, 1);
    }
    if constexpr (PIPE) {
        cb_wait_front(cb_scaler, 1);
        for (uint32_t r = 0; r < nrow; ++r) {
            partial_and_xg(r, ncol);
            scale_and_apply(ncol, C);
        }
    } else {
        for (uint32_t r = 0; r < nrow; ++r) {
            partial_and_xg(r, ncol);
        }
        cb_wait_front(cb_scaler, 1);
        for (uint32_t r = 0; r < nrow; ++r) {
            scale_and_apply(ncol, C);
        }
    }
    cb_pop_front(cb_x, nrow * ncol);
    cb_pop_front(cb_g, ncol);
    cb_pop_front(cb_scaler, 1);
}
