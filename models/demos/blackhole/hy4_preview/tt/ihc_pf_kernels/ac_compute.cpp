// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// B54 (hy4opt2) iHC prefill ALL-CORE merged PRE, compute. Same arithmetic as p_compute.cpp (merged PRE) on the core's
// NR rows x CW column tiles; the row statistics are reduced across the CG cores of the row group by the owner cores
// (cg < NR; fixed summation order -> repeat-stable). Phases: A stats partials (M, Q) per row -> part; [owner] reduce +
// pp -> ppo; C collapse + partial sum h^2 per row -> part2; [owner] reduce + rs -> rso; D h * rs * wn (h recomputed
// from x). CT (24 = cb_h): 0 xm, 1 xc, 2 w, 3 cst, 4 cst2, 5 part, 6 ex, 7 m, 8 q, 9 ppo, 10 s, 11 acc, 12 asum, 13
// rsin, 14 rso, 15 wn, 16 out, 17 part2, 18 NR, 19 CW, 20 CG, 21 INV_N bits, 22 EPSB bits, 23 INV_D bits. RT: cg.
#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

// sum of n fp32 tiles (pages first + k * stride of cb) -> dest 0 (fixed order), packed to cb_out
template <uint32_t CB, uint32_t COUT>
ALWI void reduce_tiles(uint32_t first, uint32_t stride, uint32_t n, CircularBuffer& out) {
    tile_regs_acquire();
    fill_tile_init();
    fill_tile(0, 0.0f);
    reconfig_data_format_srca(CB);
    for (uint32_t k0 = 0; k0 < n; k0 += 4) {
        const uint32_t nb = (n - k0) < 4 ? (n - k0) : 4;
        copy_tile_to_dst_init_short(CB);
        for (uint32_t u = 0; u < nb; ++u) {
            copy_tile(CB, first + (k0 + u) * stride, 1 + u);
        }
        add_binary_tile_init();
        for (uint32_t u = 0; u < nb; ++u) {
            add_binary_tile(0, 1 + u, 0);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    out.reserve_back(1);
    pack_reconfig_data_format(COUT);
    pack_tile(0, COUT);
    out.push_back(1);
    tile_regs_release();
}

void kernel_main() {
    constexpr uint32_t cb_xm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_xc = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w = get_compile_time_arg_val(2);
    constexpr uint32_t cb_cst = get_compile_time_arg_val(3);
    constexpr uint32_t cb_cst2 = get_compile_time_arg_val(4);
    constexpr uint32_t cb_part = get_compile_time_arg_val(5);
    constexpr uint32_t cb_ex = get_compile_time_arg_val(6);
    constexpr uint32_t cb_m = get_compile_time_arg_val(7);
    constexpr uint32_t cb_q = get_compile_time_arg_val(8);
    constexpr uint32_t cb_ppo = get_compile_time_arg_val(9);
    constexpr uint32_t cb_s = get_compile_time_arg_val(10);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(11);
    constexpr uint32_t cb_asum = get_compile_time_arg_val(12);
    constexpr uint32_t cb_rsin = get_compile_time_arg_val(13);
    constexpr uint32_t cb_rso = get_compile_time_arg_val(14);
    constexpr uint32_t cb_wn = get_compile_time_arg_val(15);
    constexpr uint32_t cb_out = get_compile_time_arg_val(16);
    constexpr uint32_t cb_part2 = get_compile_time_arg_val(17);
    constexpr uint32_t NR = get_compile_time_arg_val(18);
    constexpr uint32_t CW = get_compile_time_arg_val(19);
    constexpr uint32_t CG = get_compile_time_arg_val(20);
    constexpr uint32_t INV_N = get_compile_time_arg_val(21);
    constexpr uint32_t cb_h = get_compile_time_arg_val(24);
    constexpr uint32_t EPSB = get_compile_time_arg_val(22);
    constexpr uint32_t INV_D = get_compile_time_arg_val(23);
    const bool own = get_arg_val<uint32_t>(0) < NR;
    compute_kernel_hw_startup(cb_xm, cb_w, cb_out);
    CircularBuffer xm(cb_xm), w(cb_w), cst(cb_cst), cst2(cb_cst2), part(cb_part), ex(cb_ex), m(cb_m), q(cb_q),
        ppo(cb_ppo), s(cb_s), acc(cb_acc), asum(cb_asum), rsin(cb_rsin), rso(cb_rso), wn(cb_wn), out(cb_out),
        part2(cb_part2), h(cb_h);
    cst.wait_front(1);
    cst2.wait_front(4);
    w.wait_front(4 * CW);
    // ---- A: per row i: M = sum x @ W (dest 0), Q = sum x^2 (dest 1) -> part (2 pages)
    for (uint32_t i = 0; i < NR; ++i) {
        xm.wait_front(4 * CW * (i + 1));
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(0, 0.0f);
        fill_tile(1, 0.0f);
        for (uint32_t st = 0; st < 4; ++st) {
            for (uint32_t jb = 0; jb < CW; jb += 4) {
                const uint32_t xb = (i * 4 + st) * CW + jb;
                const uint32_t wb = st * CW + jb;
                reconfig_data_format(cb_w, cb_xm);
                matmul_init(cb_xm, cb_w);
                for (uint32_t u = 0; u < 4; ++u) {
                    matmul_tiles(cb_xm, cb_w, xb + u, wb + u, 0);
                }
                reconfig_data_format_srca(cb_xc);
                copy_tile_to_dst_init_short(cb_xc);
                for (uint32_t u = 0; u < 4; ++u) {
                    copy_tile(cb_xc, xb + u, 2 + u);
                }
                square_tile_init();
                for (uint32_t u = 0; u < 4; ++u) {
                    square_tile(2 + u);
                }
                add_binary_tile_init();
                for (uint32_t u = 0; u < 4; ++u) {
                    add_binary_tile(1, 2 + u, 1);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        part.reserve_back(2);
        pack_reconfig_data_format(cb_part);
        pack_tile(0, cb_part);
        pack_tile(1, cb_part);
        part.push_back(2);
        tile_regs_release();
    }
    {
        DeviceZoneScopedN("cA");
    }
    // ---- owner: M, Q of my row = sums of the CG partials -> pp
    if (own) {
        ex.wait_front(2 * CG);
        reduce_tiles<cb_ex, cb_m>(0, 2, CG, m);
        reduce_tiles<cb_ex, cb_q>(1, 2, CG, q);
        ex.pop_front(2 * CG);
        m.wait_front(1);
        q.wait_front(1);
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(0, 0.0f);
        reconfig_data_format(cb_q, cb_cst);
        matmul_init(cb_q, cb_cst);
        matmul_tiles(cb_q, cb_cst, 0, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_N);
        add_unary_tile(0, EPSB);
        rsqrt_tile_init();
        rsqrt_tile(0);
        reconfig_data_format_srca(cb_m);
        copy_tile_to_dst_init_short(cb_m);
        copy_tile(cb_m, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        reconfig_data_format_srca(cb_cst2);
        copy_tile_to_dst_init_short(cb_cst2);
        copy_tile(cb_cst2, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        copy_tile(cb_cst2, 1, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);
        copy_tile_to_dst_init_short(cb_cst2);
        copy_tile(cb_cst2, 2, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        copy_tile(cb_cst2, 3, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        ppo.reserve_back(1);
        pack_reconfig_data_format(cb_ppo);
        pack_tile(0, cb_ppo);
        ppo.push_back(1);
        tile_regs_release();
        m.pop_front(1);
        q.pop_front(1);
    }
    {
        DeviceZoneScopedN("cB");
    }
    // ---- C: per row: collapse -> h (fp32, resident), then the partial sum of squares of h -> part2
    s.wait_front(4 * NR);
    for (uint32_t i = 0; i < NR; ++i) {
        for (uint32_t j = 0; j < CW; ++j) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_xc);
            copy_tile_to_dst_init_short(cb_xc);
            for (uint32_t k = 0; k < 4; ++k) {
                copy_tile(cb_xc, (i * 4 + k) * CW + j, k);
            }
            reconfig_data_format_srca(cb_s);
            copy_tile_to_dst_init_short(cb_s);
            for (uint32_t k = 0; k < 4; ++k) {
                copy_tile(cb_s, i * 4 + k, 4 + k);
            }
            mul_binary_tile_init();
            for (uint32_t k = 0; k < 4; ++k) {
                mul_binary_tile(k, 4 + k, k);
            }
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(0, 2, 0);
            add_binary_tile(0, 3, 0);
            tile_regs_commit();
            tile_regs_wait();
            h.reserve_back(1);
            pack_reconfig_data_format(cb_h);
            pack_tile(0, cb_h);
            h.push_back(1);
            tile_regs_release();
        }
        h.wait_front(CW * (i + 1));
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(0, 0.0f);
        reconfig_data_format_srca(cb_h);
        for (uint32_t j0 = 0; j0 < CW; j0 += 4) {
            copy_tile_to_dst_init_short(cb_h);
            for (uint32_t u = 0; u < 4; ++u) {
                copy_tile(cb_h, i * CW + j0 + u, 1 + u);
            }
            square_tile_init();
            for (uint32_t u = 0; u < 4; ++u) {
                square_tile(1 + u);
            }
            add_binary_tile_init();
            for (uint32_t u = 0; u < 4; ++u) {
                add_binary_tile(0, 1 + u, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        part2.reserve_back(1);
        pack_reconfig_data_format(cb_part2);
        pack_tile(0, cb_part2);
        part2.push_back(1);
        tile_regs_release();
    }
    // ---- owner: sum h^2 of my row -> rs
    if (own) {
        ex.wait_front(CG);
        reduce_tiles<cb_ex, cb_asum>(0, 1, CG, asum);
        ex.pop_front(CG);
        asum.wait_front(1);
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(0, 0.0f);
        reconfig_data_format(cb_asum, cb_cst);
        matmul_init(cb_asum, cb_cst);
        matmul_tiles(cb_asum, cb_cst, 0, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_D);
        add_unary_tile(0, EPSB);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        rso.reserve_back(1);
        pack_reconfig_data_format(cb_rso);
        pack_tile(0, cb_rso);
        rso.push_back(1);
        tile_regs_release();
        asum.pop_front(1);
    }
    {
        DeviceZoneScopedN("cD1");
    }
    // ---- D: out = bf16((h * rs) * wn)
    rsin.wait_front(NR);
    wn.wait_front(CW);
    for (uint32_t i = 0; i < NR; ++i) {
        for (uint32_t j = 0; j < CW; ++j) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_h);
            copy_tile_to_dst_init_short(cb_h);
            copy_tile(cb_h, i * CW + j, 0);
            reconfig_data_format_srca(cb_rsin);
            copy_tile_to_dst_init_short(cb_rsin);
            copy_tile(cb_rsin, i, 1);
            reconfig_data_format_srca(cb_wn);
            copy_tile_to_dst_init_short(cb_wn);
            copy_tile(cb_wn, j, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            mul_binary_tile(0, 2, 0);
            tile_regs_commit();
            tile_regs_wait();
            out.reserve_back(1);
            pack_reconfig_data_format(cb_out);
            pack_tile(0, cb_out);
            out.push_back(1);
            tile_regs_release();
        }
    }
    {
        DeviceZoneScopedN("cD");
    }
}
