// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused head split + q/k RMSNorm + RoPE: compute. Per (head, tile row) unit of Ht tiles (one or more per core):
//   q / k (mode 0 / 1): xn = x * rsqrt(mean(x^2) + eps) * w ;  out_j = xn_j * cos_j + xn_{(j + Ht/2) % Ht} * sin'_j
//     (split-half RoPE; sin' is sin with its first half negated on the host, so rotate_half becomes a tile swap)
//   v (mode 2): copy
// Compile-time args: Ht, inv_d bits (1 / head_dim), eps bits. Runtime args: n_units, then one mode per unit
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

template <EltwiseBinaryType op>
FORCE_INLINE void row_bcast_reuse_init(uint32_t cb) {
    UNPACK((llk_unpack_A_init<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, cb)));
    MATH((llk_math_eltwise_binary_init<op, BroadcastType::ROW, MATH_FIDELITY, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
        cb, cb, false)));
}

template <EltwiseBinaryType op>
FORCE_INLINE void row_bcast_reuse_tile(uint32_t cb, uint32_t itile, uint32_t idst) {
    UNPACK((llk_unpack_A<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb, itile)));
    MATH((llk_math_eltwise_binary<
          op,
          BroadcastType::ROW,
          DST_ACCUM_MODE,
          MATH_FIDELITY,
          EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb, cb, idst, true)));
}

// one (head, tile row) unit; a core may run several in turn (runtime args: n_units, then one mode per unit)
FORCE_INLINE void unit(const uint32_t mode) {
    constexpr uint32_t Ht = get_compile_time_arg_val(0);
    constexpr uint32_t inv_d_bits = get_compile_time_arg_val(1);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(2);
    constexpr uint32_t BLK = 4;  // fp32 DST holds 4 tiles
    constexpr uint32_t HALF = Ht / 2;

    constexpr uint32_t cb_x = 0, cb_w = 1, cb_cos = 2, cb_sin = 3, cb_scaler = 4;
    constexpr uint32_t cb_sq = 24, cb_rstd = 25, cb_xn = 26;
    const uint32_t cb_out = mode == 0 ? 16 : 17;  // q / k, v (k, v in the K/V buffer's dtype, e.g. bf8)

    cb_wait_front(cb_x, Ht);

    if (mode == 2) {
        pack_reconfig_data_format(cb_out);
        copy_tile_init(cb_x);
        for (uint32_t j = 0; j < Ht; ++j) {
            tile_regs_acquire();
            copy_tile(cb_x, j, 0);
            tile_regs_commit();
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_x, Ht);
        return;
    }

    // x^2
    pack_reconfig_data_format(cb_sq);  // a previous unit may have packed bf8 k / v
    cb_reserve_back(cb_sq, Ht);
    mul_tiles_init(cb_x, cb_x);
    for (uint32_t k = 0; k < Ht; k += BLK) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < BLK; ++j) {
            mul_tiles(cb_x, cb_x, k + j, k + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < BLK; ++j) {
            pack_tile(j, cb_sq);
        }
        tile_regs_release();
    }
    cb_push_back(cb_sq, Ht);
    cb_wait_front(cb_sq, Ht);

    // rstd = (sum(x^2) / d + eps)^-1/2, one column per row
    cb_wait_front(cb_scaler, 1);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, cb_rstd);
    for (uint32_t k = 0; k < Ht; ++k) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, k, 0, 0);
    }
    reduce_uninit();
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_d_bits);
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_pop_front(cb_sq, Ht);
    cb_reserve_back(cb_rstd, 1);
    tile_regs_wait();
    pack_tile(0, cb_rstd);
    tile_regs_release();
    cb_push_back(cb_rstd, 1);
    cb_wait_front(cb_rstd, 1);

    // xn = x * rstd (column broadcast) * w (row broadcast)
    cb_wait_front(cb_w, Ht);
    cb_reserve_back(cb_xn, Ht);
    for (uint32_t k = 0; k < Ht; k += BLK) {
        tile_regs_acquire();
        mul_bcast_cols_init_short(cb_x, cb_rstd);
        for (uint32_t j = 0; j < BLK; ++j) {
            mul_tiles_bcast_cols(cb_x, cb_rstd, k + j, 0, j);
        }
        row_bcast_reuse_init<EltwiseBinaryType::ELWMUL>(cb_w);
        for (uint32_t j = 0; j < BLK; ++j) {
            row_bcast_reuse_tile<EltwiseBinaryType::ELWMUL>(cb_w, k + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < BLK; ++j) {
            pack_tile(j, cb_xn);
        }
        tile_regs_release();
    }
    cb_push_back(cb_xn, Ht);
    cb_wait_front(cb_xn, Ht);
    cb_pop_front(cb_x, Ht);
    cb_pop_front(cb_rstd, 1);
    cb_pop_front(cb_w, Ht);

    // RoPE: out_j = xn_j * cos_j + xn_{(j + HALF) % Ht} * sin'_j
    cb_wait_front(cb_cos, Ht);
    cb_wait_front(cb_sin, Ht);
    pack_reconfig_data_format(cb_out);
    constexpr uint32_t RB = 2;  // tiles per block: DST 0..RB-1 = xn * cos, RB..2RB-1 = swapped xn * sin'
    for (uint32_t j0 = 0; j0 < Ht; j0 += RB) {
        tile_regs_acquire();
        mul_tiles_init(cb_xn, cb_cos);
        for (uint32_t j = 0; j < RB; ++j) {
            mul_tiles(cb_xn, cb_cos, j0 + j, j0 + j, j);
        }
        mul_tiles_init(cb_xn, cb_sin);
        for (uint32_t j = 0; j < RB; ++j) {
            mul_tiles(cb_xn, cb_sin, (j0 + j + HALF) % Ht, j0 + j, RB + j);
        }
        add_binary_tile_init();
        for (uint32_t j = 0; j < RB; ++j) {
            add_binary_tile(j, RB + j, j);
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, RB);
        tile_regs_wait();
        for (uint32_t j = 0; j < RB; ++j) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, RB);
    }
    cb_pop_front(cb_xn, Ht);
    cb_pop_front(cb_cos, Ht);
    cb_pop_front(cb_sin, Ht);
}

void kernel_main() {
    compute_kernel_hw_startup(0, 0, 24);  // cb_x, cb_x, cb_sq
    const uint32_t n_units = get_arg_val<uint32_t>(0);
    for (uint32_t u = 0; u < n_units; ++u) {
        unit(get_arg_val<uint32_t>(1 + u));
    }
}
