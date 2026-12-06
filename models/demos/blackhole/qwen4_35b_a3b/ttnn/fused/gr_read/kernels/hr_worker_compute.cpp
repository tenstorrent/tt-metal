// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_read (single program), worker c = hidden column c of the four branches.  Phases:
//  1  unit_b = bf16(x_b * r_b) (FPU column broadcast of the per-row rsqrt, main norm_compute's multiply), then
//     nws_b = bf16(unit_b * gamma_b) (FPU row broadcast of the gamma row tile),
//  2  the worker's partial of the down|inject product: 9 output tiles, each the sum over the 4 branch K tiles of
//     nws_b x W[b][n] in the 32-bit dest (main down_compute's matmul_block accumulate), packed bf16,
//  3  the whole gate in one DST section: lr row (8 tiles, from the reducer cores) times the column's 4 x 8 up weight
//  tiles
//     (accumulated in dest tiles 0..3), sigmoid in place, nws_b copied to dest tiles 4..7, SFPU product, branch sum,
//     one pack.
// Named compile-time args: cb_x, cb_g (bf16 gamma row tiles), cb_r (fp32), cb_u, cb_nws, cb_wd, cb_wu, cb_q (partials),
// cb_lr, cb_out; counts: branches, npart (9 down output tiles), k_tiles (8); sigmoid_mode (0 / 1 / 2); gate_r / gate_it
// (QWEN4_HC_GATE_ROWS: the gate's SFPU ops (sigmoid, product, branch sum) visit only the live rows 0..2 * gate_it - 1:
// gate_r = 1 -> VectorMode::R (faces 0 and 1 = rows 0..15), gate_it iterations per face; 0 / 8 = the whole tile).  The
// dead rows keep the matmul pre-activation (finite, never stale: matmul_block writes every row of the dest tile).
// Runtime args: none.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"
#ifdef HR_ABSORB
#include "hr_absorb_mul.h"
#endif

ALWI void acquire_and_wait_dst() {
    tile_regs_acquire();
    tile_regs_wait();
}
ALWI void commit_and_release_dst() {
    tile_regs_commit();
    tile_regs_release();
}

void kernel_main() {
    constexpr uint32_t c_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t c_g = get_named_compile_time_arg_val("cb_g");
    constexpr uint32_t c_r = get_named_compile_time_arg_val("cb_r");
    constexpr uint32_t c_u = get_named_compile_time_arg_val("cb_u");
    constexpr uint32_t c_nws = get_named_compile_time_arg_val("cb_nws");
    constexpr uint32_t c_wd = get_named_compile_time_arg_val("cb_wd");
    constexpr uint32_t c_wu = get_named_compile_time_arg_val("cb_wu");
    constexpr uint32_t c_q = get_named_compile_time_arg_val("cb_q");
    constexpr uint32_t c_lr = get_named_compile_time_arg_val("cb_lr");
    constexpr uint32_t c_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t npart = get_named_compile_time_arg_val("npart");
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t sigmoid_mode =
        get_named_compile_time_arg_val("sigmoid_mode");  // 0 exact fp32, 1 fast approx, 2 exact bf16-precision
    constexpr bool gate_pipe = get_named_compile_time_arg_val("gate_pipe") != 0;
    constexpr bool gate_r = get_named_compile_time_arg_val("gate_r") != 0;
    constexpr int gate_it = get_named_compile_time_arg_val("gate_it");
    constexpr VectorMode gate_vm = gate_r ? VectorMode::R : VectorMode::RC;
    constexpr bool fast_sigmoid = sigmoid_mode == 1;
    constexpr bool sigmoid_fp32 = sigmoid_mode == 0;
    constexpr uint32_t pass_tiles = 8;  // dest tiles per matmul pass (32-bit dest, full sync)

    compute_kernel_hw_startup(c_x, c_r, c_u);
    DataflowBuffer x(c_x);
    DataflowBuffer g(c_g);
    DataflowBuffer r(c_r);
    DataflowBuffer u(c_u);
    DataflowBuffer nws(c_nws);
    DataflowBuffer wd(c_wd);
    DataflowBuffer wu(c_wu);
    DataflowBuffer q(c_q);
    DataflowBuffer lr(c_lr);
    DataflowBuffer out(c_out);

#ifdef HR_ABSORB
    {
        // R'[b] = R[b] + bf16(reduced * coef_b) (the gr_write "bc" arithmetic: FPU column-broadcast multiply packed to
        // bf16, then FPU add), packed twice: into x (the norm input below) and into rw (the data-movement kernel writes
        // it as the new residual)
        DeviceZoneScopedN("wc_abs");
        constexpr uint32_t c_xr = get_named_compile_time_arg_val("cb_xr");
        constexpr uint32_t c_red = get_named_compile_time_arg_val("cb_red");
        constexpr uint32_t c_coef = get_named_compile_time_arg_val("cb_coef");
        constexpr uint32_t c_upd = get_named_compile_time_arg_val("cb_upd");
        constexpr uint32_t c_rw = get_named_compile_time_arg_val("cb_rw");
        DataflowBuffer xr(c_xr);
        DataflowBuffer red(c_red);
        DataflowBuffer coef(c_coef);
        DataflowBuffer upd(c_upd);
        DataflowBuffer rw(c_rw);
        red.wait_front(1);
        coef.wait_front(branches);
        upd.reserve_back(branches);
        reconfig_data_format(c_red, c_coef);
        pack_reconfig_data_format(c_upd);
        absorb_mul_init(c_red, c_coef);
        for (uint32_t b = 0; b < branches; ++b) {
            acquire_and_wait_dst();
            absorb_mul_tile(c_red, c_coef, 0, b, 0);
            pack_tile(0, c_upd);
            commit_and_release_dst();
        }
        upd.push_back(branches);
        red.pop_front(1);
        coef.pop_front(branches);
        xr.wait_front(branches);
        upd.wait_front(branches);
        x.reserve_back(branches);
        rw.reserve_back(branches);
        reconfig_data_format(c_xr, c_upd);
        pack_reconfig_data_format(c_x);
        binary_tiles_init<true, ckernel::EltwiseBinaryType::ELWADD>(c_xr, c_upd);
        for (uint32_t b = 0; b < branches; ++b) {
            acquire_and_wait_dst();
            add_tiles(c_xr, c_upd, b, b, 0);
            pack_tile(0, c_x);
            pack_tile(0, c_rw);
            commit_and_release_dst();
        }
        x.push_back(branches);
        rw.push_back(branches);
        xr.pop_front(branches);
        upd.pop_front(branches);
    }
#endif
    // unit = x * r (column broadcast), per branch tile
    {
        DeviceZoneScopedN("wc_waitr");
        x.wait_front(branches);
        g.wait_front(branches);
        r.wait_front(branches);
    }
    {
        DeviceZoneScopedN("wc_norm");
        u.reserve_back(branches);
        reconfig_data_format(c_x, c_r);
        pack_reconfig_data_format(c_u);
        mul_bcast_cols_init(c_x, c_r);
        acquire_and_wait_dst();
        for (uint32_t b = 0; b < branches; ++b) {
            mul_tiles_bcast_cols(c_x, c_r, b, b, b);
            pack_tile(b, c_u);
        }
        commit_and_release_dst();
        u.push_back(branches);
        x.pop_front(branches);
        r.pop_front(branches);

        // nws = unit * gamma (row broadcast)
        u.wait_front(branches);
        nws.reserve_back(branches);
        reconfig_data_format(c_u, c_g);
        pack_reconfig_data_format(c_nws);
        mul_bcast_rows_init(c_u, c_g);
        acquire_and_wait_dst();
        for (uint32_t b = 0; b < branches; ++b) {
            mul_tiles_bcast_rows(c_u, c_g, b, b, b);
            pack_tile(b, c_nws);
        }
        commit_and_release_dst();
        nws.push_back(branches);
        u.pop_front(branches);
        g.pop_front(branches);
    }

    {
        // partial of the down|inject product.  Weights per worker: 4 chunks of 8 tiles (branch b, rank tiles n = 0..7),
        // then the 4 inject tiles (one per branch).  Pass A accumulates the 8 rank tiles over the branches as the
        // chunks land, pass B is the inject tile.
        {
            DeviceZoneScopedN("wc_waitwd");
            nws.wait_front(branches);
        }
        DeviceZoneScopedN("wc_down");
        reconfig_data_format(c_wd, c_nws);
        pack_reconfig_data_format(c_q);
        matmul_block_init(c_nws, c_wd, 0, 1, 1, 1);
        q.reserve_back(k_tiles);
        tile_regs_acquire();
        for (uint32_t b = 0; b < branches; ++b) {
            wd.wait_front(k_tiles * (b + 1));
            for (uint32_t n = 0; n < k_tiles; ++n) {
                matmul_block(c_nws, c_wd, b, b * k_tiles + n, n, 0, 1, 1, 1);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t n = 0; n < k_tiles; ++n) {
            pack_tile(n, c_q);
        }
        tile_regs_release();
        q.push_back(k_tiles);
        wd.wait_front(branches * npart);
        q.reserve_back(1);
        tile_regs_acquire();
        for (uint32_t b = 0; b < branches; ++b) {
            matmul_block(c_nws, c_wd, b, branches * k_tiles + b, 0, 0, 1, 1, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_q);
        tile_regs_release();
        q.push_back(1);
        wd.pop_front(branches * npart);
    }

    if constexpr (gate_pipe) {
        // the gate branch by branch as the up-weight chunks land: up_b = lr x Wup[b] (dest tile b, fp32 accumulate over
        // the rank tiles), sigmoid, x nws_b, and the running branch sum; the same operations as the unpipelined gate
        {
            DeviceZoneScopedN("wc_waitlr");
            lr.wait_front(k_tiles);
            nws.wait_front(branches);
        }
        DeviceZoneScopedN("wc_gate");
        tile_regs_acquire();
        for (uint32_t b = 0; b < branches; ++b) {
            {
                DeviceZoneScopedN("gp_wait");
                wu.wait_front(k_tiles * (b + 1));
            }
            DeviceZoneScopedN("gp");
            reconfig_data_format(c_wu, c_lr);
            matmul_block_init(c_lr, c_wu, 0, 1, 1, 1);
            for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                matmul_block(c_lr, c_wu, kt, b * k_tiles + kt, b, 0, 1, 1, 1);
            }
            sigmoid_tile_init<fast_sigmoid>();
            sigmoid_tile<gate_vm, fast_sigmoid, sigmoid_fp32, gate_it>(b);
            reconfig_data_format_srca(c_wu, c_nws);
            copy_init(c_nws);
            copy_tile(c_nws, b, branches + b);
            mul_binary_tile_init();
            mul_binary_tile<true, gate_it>(b, branches + b, b, gate_vm);
            if (b == 1) {
                add_binary_tile_init();
                add_binary_tile<ckernel::DstRoundingMode::Default, true, gate_it>(0, 1, 0, gate_vm);
            } else if (b == 3) {
                add_binary_tile_init();
                add_binary_tile<ckernel::DstRoundingMode::Default, true, gate_it>(2, 3, 2, gate_vm);
                add_binary_tile<ckernel::DstRoundingMode::Default, true, gate_it>(0, 2, 0, gate_vm);
            }
        }
        wu.pop_front(branches * k_tiles);
        lr.pop_front(k_tiles);
        tile_regs_commit();
        out.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(c_out);
        pack_tile(0, c_out);
        tile_regs_release();
        out.push_back(1);
        nws.pop_front(branches);
    } else {
        {
            DeviceZoneScopedN("wc_waitlr");
            lr.wait_front(k_tiles);
            wu.wait_front(branches * k_tiles);
        }
        DeviceZoneScopedN("wc_gate");
        // up_b = lr x Wup[b] (dest tiles 0..3, fp32 accumulate over the 8 rank tiles)
        tile_regs_acquire();
        {
            DeviceZoneScopedN("g_mm");
            reconfig_data_format(c_wu, c_lr);
            matmul_block_init(c_lr, c_wu, 0, 1, 1, 1);
            for (uint32_t b = 0; b < branches; ++b) {
                for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                    matmul_block(c_lr, c_wu, kt, b * k_tiles + kt, b, 0, 1, 1, 1);
                }
            }
            wu.pop_front(branches * k_tiles);
            lr.pop_front(k_tiles);
        }
        {
            DeviceZoneScopedN("g_sig");
            sigmoid_tile_init<fast_sigmoid>();
            for (uint32_t b = 0; b < branches; ++b) {
                sigmoid_tile<gate_vm, fast_sigmoid, sigmoid_fp32, gate_it>(b);
            }
        }
        {
            DeviceZoneScopedN("g_cp");
            // nws_b -> dest tiles 4..7, gated_b = sigmoid(up_b) * nws_b, block = sum_b gated_b
            nws.wait_front(branches);
            reconfig_data_format_srca(c_wu, c_nws);
            copy_init(c_nws);
            for (uint32_t b = 0; b < branches; ++b) {
                copy_tile(c_nws, b, branches + b);
            }
        }
        {
            DeviceZoneScopedN("g_mul");
            mul_binary_tile_init();
            for (uint32_t b = 0; b < branches; ++b) {
                mul_binary_tile<true, gate_it>(b, branches + b, b, gate_vm);
            }
        }
        {
            DeviceZoneScopedN("g_add");
            add_binary_tile_init();
            add_binary_tile<ckernel::DstRoundingMode::Default, true, gate_it>(0, 1, 0, gate_vm);
            add_binary_tile<ckernel::DstRoundingMode::Default, true, gate_it>(2, 3, 2, gate_vm);
            add_binary_tile<ckernel::DstRoundingMode::Default, true, gate_it>(0, 2, 0, gate_vm);
        }
        tile_regs_commit();
        out.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(c_out);
        pack_tile(0, c_out);
        tile_regs_release();
        out.push_back(1);
        nws.pop_front(branches);
    }
}
