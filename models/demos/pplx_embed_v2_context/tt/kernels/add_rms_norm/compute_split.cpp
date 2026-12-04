// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// SPLIT variant of compute.cpp (fused add, FPU add path only): y = a + b, n = y * rsqrt(mean(y^2) + eps) *
// gamma over the flattened tile range [t0, t1) of this core (see reader_split.cpp). A row shared with a neighbour
// (head / tail segment) gets its sum(y^2) as own partial + the neighbour's partial (exchanged via c_27 -> the
// neighbour's mailbox c_29 / c_30, unpacked to DST in fp32). Schedule: head add + partial, tail add + partial, full rows
// (as compute.cpp), then head / tail normalize. y stays in c_24 until the end (indexed by schedule offset).
// Compile-time args: Wt, blk, inv_w (fp32 bits), eps (fp32 bits), fuse_add, use_gamma, fpu_add, fast.  RTAs: t0, t1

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
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t blk = get_compile_time_arg_val(1);
    constexpr uint32_t inv_w = get_compile_time_arg_val(2);
    constexpr uint32_t eps = get_compile_time_arg_val(3);
    constexpr bool use_gamma = get_compile_time_arg_val(5) != 0;
    // FAST (as compute.cpp's FAST): add/mul inits once per segment instead of per block, normalize
    // in 4-tile blocks (segments are SPLIT_U = 4-tile aligned). Same per-tile math.
    constexpr bool FAST = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t blk3 = FAST ? 4 : blk;
    const uint32_t t0 = get_arg_val<uint32_t>(0);
    const uint32_t t1 = get_arg_val<uint32_t>(1);

    constexpr uint32_t a_cb = tt::CBIndex::c_0;
    constexpr uint32_t b_cb = tt::CBIndex::c_1;
    constexpr uint32_t scaler_cb = tt::CBIndex::c_2;
    constexpr uint32_t gamma_cb = tt::CBIndex::c_3;
    constexpr uint32_t y_out_cb = tt::CBIndex::c_16;
    constexpr uint32_t n_out_cb = tt::CBIndex::c_17;
    constexpr uint32_t y_cb = tt::CBIndex::c_24;
    constexpr uint32_t sq_cb = tt::CBIndex::c_25;
    constexpr uint32_t rstd_cb = tt::CBIndex::c_26;
    constexpr uint32_t send_cb = tt::CBIndex::c_27;
    constexpr uint32_t own_cb = tt::CBIndex::c_28;
    constexpr uint32_t ml_cb = tt::CBIndex::c_29;
    constexpr uint32_t mr_cb = tt::CBIndex::c_30;

    CircularBuffer cb_a(a_cb);
    CircularBuffer cb_b(b_cb);
    CircularBuffer cb_scaler(scaler_cb);
    CircularBuffer cb_gamma(gamma_cb);
    CircularBuffer cb_y_out(y_out_cb);
    CircularBuffer cb_n_out(n_out_cb);
    CircularBuffer cb_y(y_cb);
    CircularBuffer cb_sq(sq_cb);
    CircularBuffer cb_rstd(rstd_cb);
    CircularBuffer cb_send(send_cb);
    CircularBuffer cb_own(own_cb);
    CircularBuffer cb_ml(ml_cb);
    CircularBuffer cb_mr(mr_cb);

    const uint32_t r_first = t0 / Wt, c_head = t0 - r_first * Wt;
    const uint32_t r_last = (t1 - 1) / Wt, c_tail = t1 - r_last * Wt;
    const bool has_head = c_head != 0, has_tail = c_tail != Wt;
    const uint32_t len_head = has_head ? Wt - c_head : 0;
    const uint32_t len_tail = has_tail ? c_tail : 0;

    compute_kernel_hw_startup(a_cb, b_cb, y_cb);
    cb_scaler.wait_front(1);

    // y = a + b (FPU, fp32 DST), y^2 (SFPU) for L tiles: y -> y_out (writer) and y_cb (kept), y^2 -> sq_cb
    auto add_sq = [&](uint32_t L) {
        pack_reconfig_data_format(y_cb);
        if constexpr (FAST) {
            reconfig_data_format(a_cb, b_cb);
            add_init(a_cb, b_cb);
            mul_binary_tile_init();
        }
        for (uint32_t j0 = 0; j0 < L; j0 += blk) {
            cb_a.wait_front(blk);
            cb_b.wait_front(blk);
            cb_y_out.reserve_back(blk);
            cb_y.reserve_back(blk);
            cb_sq.reserve_back(blk);
            tile_regs_acquire();
            if constexpr (!FAST) {
                reconfig_data_format(a_cb, b_cb);
                add_init(a_cb, b_cb);
            }
            for (uint32_t d = 0; d < blk; ++d) {
                add_tiles(a_cb, b_cb, d, d, d);
            }
            if constexpr (!FAST) {
                mul_binary_tile_init();
            }
            for (uint32_t d = 0; d < blk; ++d) {
                mul_binary_tile(d, d, blk + d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < blk; ++d) {
                pack_tile(d, y_out_cb);
            }
            for (uint32_t d = 0; d < blk; ++d) {
                pack_tile(d, y_cb);
            }
            pack_reconfig_data_format(sq_cb);
            for (uint32_t d = 0; d < blk; ++d) {
                pack_tile(blk + d, sq_cb);
            }
            pack_reconfig_data_format(y_cb);
            tile_regs_release();
            cb_a.pop_front(blk);
            cb_b.pop_front(blk);
            cb_y_out.push_back(blk);
            cb_y.push_back(blk);
            cb_sq.push_back(blk);
        }
    };
    // sum over L y^2 tiles (REDUCE_ROW, column 0) into DST 0
    auto reduce_sq = [&](uint32_t L) {
        cb_sq.wait_front(L);
        reconfig_data_format(scaler_cb, sq_cb);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(sq_cb, scaler_cb, rstd_cb);
        for (uint32_t j = 0; j < L; ++j) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(sq_cb, scaler_cb, j, 0, 0);
        }
        reduce_uninit();
    };
    auto finish_rstd = [&]() {  // DST 0 = sum(y^2) -> rstd -> rstd_cb
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_w);
        add_unary_tile(0, eps);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        cb_rstd.reserve_back(1);
        pack_reconfig_data_format(rstd_cb);
        tile_regs_wait();
        pack_tile(0, rstd_cb);
        tile_regs_release();
        cb_rstd.push_back(1);
    };
    auto partial = [&](uint32_t L) {  // a shared row's own partial -> send_cb (writer) and own_cb (kept)
        tile_regs_acquire();
        reduce_sq(L);
        tile_regs_commit();
        cb_sq.pop_front(L);
        // sq_cb (capacity Wt) is read by tile index without FIFO wrap: re-align it to slot 0 so the next
        // segment / full row starts at the CB base (filler push+pop moves both pointers, no data).
        const uint32_t fill = (Wt - (L % Wt)) % Wt;
        if (fill) {
            cb_sq.reserve_back(fill);
            cb_sq.push_back(fill);
            cb_sq.wait_front(fill);
            cb_sq.pop_front(fill);
        }
        cb_send.reserve_back(1);
        cb_own.reserve_back(1);
        pack_reconfig_data_format(send_cb);
        tile_regs_wait();
        pack_tile(0, send_cb);
        pack_tile(0, own_cb);
        tile_regs_release();
        cb_send.push_back(1);
        cb_own.push_back(1);
    };
    auto combine = [&](uint32_t mb_cb) {  // own partial + neighbour partial -> rstd (fp32 unpack to DST)
        CircularBuffer cb_mb(mb_cb);
        cb_own.wait_front(1);
        cb_mb.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(own_cb);
        copy_init(own_cb);
        copy_tile(own_cb, 0, 0);
        reconfig_data_format_srca(mb_cb);
        copy_init(mb_cb);
        copy_tile(mb_cb, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        cb_own.pop_front(1);
        cb_mb.pop_front(1);
        finish_rstd();
    };
    bool gamma_in = false;
    auto normalize = [&](uint32_t yoff, uint32_t gcol, uint32_t L) {  // n = y_cb[yoff ..] * rstd * gamma[gcol ..]
        if (!gamma_in) {
            cb_gamma.wait_front(Wt);
            gamma_in = true;
        }
        cb_rstd.wait_front(1);
        pack_reconfig_data_format(n_out_cb);
        for (uint32_t j0 = 0; j0 < L; j0 += blk3) {
            cb_n_out.reserve_back(blk3);
            tile_regs_acquire();
            reconfig_data_format(y_cb, rstd_cb);
            mul_bcast_cols_init(y_cb, rstd_cb);
            for (uint32_t d = 0; d < blk3; ++d) {
                mul_tiles_bcast_cols(y_cb, rstd_cb, yoff + j0 + d, 0, d);
            }
            if constexpr (use_gamma) {
                reconfig_data_format_srca(gamma_cb);
                mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(gamma_cb);
                for (uint32_t d = 0; d < blk3; ++d) {
                    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(gamma_cb, gcol + j0 + d, d);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < blk3; ++d) {
                pack_tile(d, n_out_cb);
            }
            tile_regs_release();
            cb_n_out.push_back(blk3);
        }
        cb_rstd.pop_front(1);
    };

    uint32_t ytot = 0;
    if (has_head) {
        add_sq(len_head);
        partial(len_head);
        ytot += len_head;
    }
    if (has_tail) {
        add_sq(len_tail);
        partial(len_tail);
        ytot += len_tail;
    }
    for (uint32_t row = r_first + (has_head ? 1 : 0); row + (has_tail ? 1 : 0) <= r_last; ++row) {
        add_sq(Wt);
        tile_regs_acquire();
        reduce_sq(Wt);
        cb_sq.pop_front(Wt);
        finish_rstd();
        cb_y.wait_front(ytot + Wt);
        normalize(ytot, 0, Wt);
        ytot += Wt;
    }
    cb_y.wait_front(ytot);
    if (has_head) {
        combine(ml_cb);
        normalize(0, c_head, len_head);
    }
    if (has_tail) {
        combine(mr_cb);
        normalize(len_head, 0, len_tail);
    }
    cb_y.pop_front(ytot);
}
