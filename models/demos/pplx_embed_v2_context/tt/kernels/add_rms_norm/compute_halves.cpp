// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Split add + RMSNorm: y = a + b, n = y * gamma * rsqrt(sum(y^2) / W + eps) over the flattened tile range [t0, t1); a row shared
// with a neighbour gets its sum from both partials. Every tile is packed once per result:
//   y (kept in y_cb until the end, also the writer's source), S += y * y over the segment in one DST tile, z = y * gamma (row
//   broadcast), then one reduce of S per row and n = z * rstd (column broadcast).
// A core-local a or y stays where it is: tile t of the range lies at its address + (t - t0) tiles, and the unpacker / packer are
// pointed there. b comes in blocks of 4 from two CBs in turn. z is made before the partial sums are needed, so the wait for the neighbour is hidden behind it.
// Compile-time args: Wt, eps (fp32 bits), a_local, y_local. Runtime args: t0, t1, a, y.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0), eps = get_compile_time_arg_val(1), BLK = 4;
    constexpr bool a_local = get_compile_time_arg_val(2) != 0, y_local = get_compile_time_arg_val(3) != 0;
    const uint32_t t0 = get_arg_val<uint32_t>(0), t1 = get_arg_val<uint32_t>(1);
    constexpr uint32_t a_cb = 0, b0_cb = 1, b1_cb = 4, scaler_cb = 2, gamma_cb = 3, n_cb = 17, y_cb = 24, sq_cb = 25, rstd_cb = 26,
                       send_cb = 27, own_cb = 28, ml_cb = 29, mr_cb = 30, z_cb = 31;
    const uint32_t r_last = (t1 - 1) / Wt, c_head = t0 % Wt, c_tail = t1 - r_last * Wt;
    const uint32_t len_head = c_head ? Wt - c_head : 0, len_tail = c_tail != Wt ? c_tail : 0;

    [[maybe_unused]] uint32_t y_base = 0, y_page = 0;
    compute_kernel_hw_startup(a_cb, b0_cb, y_cb);
    // position in the schedule -> place in the range
    auto slot = [&](uint32_t p) {
        return p < len_head ? p : p < len_head + len_tail ? t1 - t0 - len_tail + (p - len_head) : p - len_tail;
    };
    if constexpr (a_local) {
        UNPACK((get_local_cb_interface(a_cb).fifo_rd_ptr = get_arg_val<uint32_t>(2) >> cb_addr_shift));
    }
    if constexpr (y_local) {
        UNPACK((get_local_cb_interface(y_cb).fifo_rd_ptr = get_arg_val<uint32_t>(3) >> cb_addr_shift));
        PACK((get_local_cb_interface(y_cb).fifo_wr_ptr = get_arg_val<uint32_t>(3) >> cb_addr_shift));
    }
    PACK((y_base = get_local_cb_interface(y_cb).fifo_wr_ptr));
    PACK((y_page = get_local_cb_interface(y_cb).fifo_page_size));
    uint32_t block = 0;

    // tiles [p, p + L) of the schedule: y and S
    auto add_sq = [&](uint32_t p, uint32_t L) {
        const uint32_t at = slot(p);
        reconfig_data_format(a_cb, b0_cb);
        pack_reconfig_data_format(y_cb);
        add_init(a_cb, b0_cb);
        for (uint32_t j = 0; j < L; j += BLK) {
            const uint32_t b_cb = block++ & 1 ? b1_cb : b0_cb;
            if constexpr (!a_local) {
                cb_wait_front(a_cb, BLK);
            }
            cb_wait_front(b_cb, BLK);
            cb_reserve_back(y_cb, BLK);
            tile_regs_acquire();
            for (uint32_t d = 0; d < BLK; ++d) {
                add_tiles(a_cb, b_cb, a_local ? at + j + d : d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            PACK((get_local_cb_interface(y_cb).fifo_wr_ptr = y_base + (at + j) * y_page));
            for (uint32_t d = 0; d < BLK; ++d) {
                pack_tile(d, y_cb);
            }
            tile_regs_release();
            if constexpr (!a_local) {
                cb_pop_front(a_cb, BLK);
            }
            cb_pop_front(b_cb, BLK);
            cb_push_back(y_cb, BLK);
        }
        reconfig_data_format(y_cb, y_cb);
        mul_init(y_cb, y_cb);
        cb_reserve_back(sq_cb, 1);
        tile_regs_acquire();
        for (uint32_t j = 0; j < L; j += BLK) {
            cb_wait_front(y_cb, p + j + BLK);
            for (uint32_t d = 0; d < BLK; ++d) {
                mul_tiles(y_cb, y_cb, at + j + d, at + j + d, 0);
            }
        }
        tile_regs_commit();
        pack_reconfig_data_format(sq_cb);
        tile_regs_wait();
        pack_tile(0, sq_cb);
        tile_regs_release();
        cb_push_back(sq_cb, 1);
    };
    auto scale = [&](uint32_t p, uint32_t col, uint32_t L) {  // z of the segment whose first column is `col`
        cb_wait_front(gamma_cb, Wt);
        reconfig_data_format(y_cb, gamma_cb);
        pack_reconfig_data_format(z_cb);
        mul_bcast_rows_init(y_cb, gamma_cb);
        const uint32_t at = slot(p);
        for (uint32_t j = 0; j < L; j += BLK) {
            cb_reserve_back(z_cb, BLK);
            tile_regs_acquire();
            for (uint32_t d = 0; d < BLK; ++d) {
                mul_tiles_bcast_rows(y_cb, gamma_cb, at + j + d, col + j + d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < BLK; ++d) {
                pack_tile(d, z_cb);
            }
            tile_regs_release();
            cb_push_back(z_cb, BLK);
        }
    };
    auto reduce = [&]() {  // sum over the row into column 0 of DST 0; the scaler holds 1 / W
        cb_wait_front(scaler_cb, 1);
        cb_wait_front(sq_cb, 1);
        reconfig_data_format(scaler_cb, sq_cb);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(sq_cb, scaler_cb, rstd_cb);
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(sq_cb, scaler_cb, 0, 0, 0);
        reduce_uninit();
        cb_pop_front(sq_cb, 1);
    };
    auto finish = [&]() {  // DST 0 -> rstd
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps, VectorMode::C);
        rsqrt_tile_init();
        rsqrt_tile(0, VectorMode::C);
        tile_regs_commit();
        cb_reserve_back(rstd_cb, 1);
        pack_reconfig_data_format(rstd_cb);
        tile_regs_wait();
        pack_tile(0, rstd_cb);
        tile_regs_release();
        cb_push_back(rstd_cb, 1);
    };
    auto partial = [&]() {
        tile_regs_acquire();
        reduce();
        tile_regs_commit();
        cb_reserve_back(send_cb, 1);
        cb_reserve_back(own_cb, 1);
        pack_reconfig_data_format(send_cb);
        tile_regs_wait();
        pack_tile(0, send_cb);
        pack_tile(0, own_cb);
        tile_regs_release();
        cb_push_back(send_cb, 1);
        cb_push_back(own_cb, 1);
    };
    auto combine = [&](uint32_t mb_cb) {
        cb_wait_front(own_cb, 1);
        cb_wait_front(mb_cb, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(own_cb);
        copy_init(own_cb);
        copy_tile(own_cb, 0, 0);
        copy_init(mb_cb);
        copy_tile(mb_cb, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        cb_pop_front(own_cb, 1);
        cb_pop_front(mb_cb, 1);
        finish();
    };
    auto normalize = [&](uint32_t p, uint32_t L) {
        cb_wait_front(rstd_cb, 1);
        cb_wait_front(z_cb, p + L);
        reconfig_data_format(z_cb, rstd_cb);
        pack_reconfig_data_format(n_cb);
        mul_bcast_cols_init(z_cb, rstd_cb);
        for (uint32_t j = 0; j < L; j += BLK) {
            cb_reserve_back(n_cb, BLK);
            tile_regs_acquire();
            for (uint32_t d = 0; d < BLK; ++d) {
                mul_tiles_bcast_cols(z_cb, rstd_cb, p + j + d, 0, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < BLK; ++d) {
                pack_tile(d, n_cb);
            }
            tile_regs_release();
            cb_push_back(n_cb, BLK);
        }
        cb_pop_front(rstd_cb, 1);
    };

    const uint32_t shared = len_head + len_tail;
    if (len_head) {
        add_sq(0, len_head);
        partial();
    }
    if (len_tail) {
        add_sq(len_head, len_tail);
        partial();
    }
    if (len_head) {
        scale(0, c_head, len_head);
    }
    if (len_tail) {
        scale(len_head, 0, len_tail);
    }
    for (uint32_t p = shared; p < t1 - t0; p += Wt) {
        add_sq(p, Wt);
        scale(p, 0, Wt);
        tile_regs_acquire();
        reduce();
        finish();
        normalize(p, Wt);
    }
    if (len_head) {
        combine(ml_cb);
        normalize(0, len_head);
    }
    if (len_tail) {
        combine(mr_cb);
        normalize(len_head, len_tail);
    }
}
