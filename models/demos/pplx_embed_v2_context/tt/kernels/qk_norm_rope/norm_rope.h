// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// RMSNorm (with scale gamma) and RoPE of one tile row of one q or k head (Dt tiles), for the case that a core has several heads of a
// row: gamma goes into the rotary table once per row,
//   c[t] = cos[t] gamma[t],  s[t] = sin_signed[t] gamma[(t + Dt / 2) % Dt]
// and every head is then
//   z[t] = x[t] c[t] + x[(t + Dt / 2) % Dt] s[t]     accumulating multiplies
//   out  = z * rsqrt(mean(x^2) + eps)
// The squares of the Dt tiles are summed up in one DEST tile, so one tile is packed and reduced.
// fp32 DEST (4 tiles). The rounding differs from norm, scale and rotary one after the other.

#pragma once

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"
#include "api/dataflow/circular_buffer.h"

namespace norm_rope {

constexpr uint32_t BLK = 4;

// c[Dt], s[Dt] -> tiles `to`.. of the reserved space of t_cb; from: first tile of the row in cos_cb and sin_cb
template <uint32_t Dt>
ALWI void tables(uint32_t cos_cb, uint32_t sin_cb, uint32_t g_cb, uint32_t from, uint32_t t_cb, uint32_t to) {
    reconfig_data_format(cos_cb, g_cb);  // sin has the format of cos
    pack_reconfig_data_format(t_cb);
    mul_init(cos_cb, g_cb);
    for (uint32_t t0 = 0; t0 < 2 * Dt; t0 += BLK) {
        const bool s = t0 >= Dt;
        tile_regs_acquire();
        for (uint32_t d = 0; d < BLK; ++d) {
            const uint32_t t = (t0 + d) % Dt;
            mul_tiles(s ? sin_cb : cos_cb, g_cb, from + t, s ? (t + Dt / 2) % Dt : t, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < BLK; ++d) {
            pack_tile<true>(d, t_cb, to + t0 + d);
        }
        tile_regs_release();
    }
}

// Tiles x.. of x_cb and the tables at t.. of t_cb -> Dt tiles pushed to o_cb. sq_cb, rstd_cb (fp32), z_cb (bf16): scratch.
template <uint32_t Dt>
ALWI void apply(
    uint32_t x_cb, uint32_t x, uint32_t t_cb, uint32_t t, uint32_t scaler_cb, uint32_t sq_cb, uint32_t rstd_cb, uint32_t z_cb,
    uint32_t o_cb, uint32_t inv_w, uint32_t eps) {
    CircularBuffer cb_sq(sq_cb), cb_rstd(rstd_cb), cb_z(z_cb), cb_o(o_cb);
    reconfig_data_format(x_cb, x_cb);
    pack_reconfig_data_format(sq_cb);
    mul_init(x_cb, x_cb);
    cb_sq.reserve_back(1);
    tile_regs_acquire();
    for (uint32_t j = 0; j < Dt; ++j) {
        mul_tiles(x_cb, x_cb, x + j, x + j, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, sq_cb);
    tile_regs_release();
    cb_sq.push_back(1);

    // z, while the reduction has not started: same formats but for the table
    reconfig_data_format_srcb(t_cb);
    pack_reconfig_data_format(z_cb);
    cb_z.reserve_back(Dt);
    for (uint32_t t0 = 0; t0 < Dt; t0 += BLK) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < BLK; ++d) {
            mul_tiles(x_cb, t_cb, x + t0 + d, t + t0 + d, d);
            mul_tiles(x_cb, t_cb, x + (t0 + d + Dt / 2) % Dt, t + Dt + t0 + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < BLK; ++d) {
            pack_tile<true>(d, z_cb, t0 + d);
        }
        tile_regs_release();
    }
    cb_z.push_back(Dt);

    // rsqrt(sum(x^2) / W + eps) in column 0
    cb_sq.wait_front(1);
    reconfig_data_format(scaler_cb, sq_cb);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(sq_cb, scaler_cb, rstd_cb);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(sq_cb, scaler_cb, 0, 0, 0);
    reduce_uninit();
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_w);
    add_unary_tile(0, eps);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_sq.pop_front(1);
    cb_rstd.reserve_back(1);
    pack_reconfig_data_format(rstd_cb);
    tile_regs_wait();
    pack_tile(0, rstd_cb);
    tile_regs_release();
    cb_rstd.push_back(1);

    cb_rstd.wait_front(1);
    cb_z.wait_front(Dt);
    reconfig_data_format(z_cb, rstd_cb);
    pack_reconfig_data_format(o_cb);
    mul_bcast_cols_init(z_cb, rstd_cb);
    for (uint32_t t0 = 0; t0 < Dt; t0 += BLK) {
        cb_o.reserve_back(BLK);
        tile_regs_acquire();
        for (uint32_t d = 0; d < BLK; ++d) {
            mul_tiles_bcast_cols(z_cb, rstd_cb, t0 + d, 0, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < BLK; ++d) {
            pack_tile(d, o_cb);
        }
        tile_regs_release();
        cb_o.push_back(BLK);
    }
    cb_rstd.pop_front(1);
    cb_z.pop_front(Dt);
}

}  // namespace norm_rope
