// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fused mHC collapse + RMSNorm, compute.  h_g = bf16(sum_t A_t @ X_(t,g)); partial = sum_g h_g^2 @ ones; (exchange in
// the reader); rs = rsqrt(TOT + eps'); out_g = bf16(h_g * rs * w_g).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#if defined(MHC_XCH)
#include "api/compute/transpose_dest.h"
#endif
#if defined(MHC_RMU)
#include "api/compute/pack_untilize.h"
#endif

// mhcpost lane switches (all bit-identical to the stock path):
//   MHC_XCH: R arrives transposed (RT, rows = cores) and is transposed in dst on the exact 32-bit path, packed fp32
//   into cb_tot. MHC_SFR: the rsqrt runs on the SFR_IT first SFPU vectors of faces 0 / 1 only (token rows 0..2 SFR_IT -
//   1 >= T - 1); the other
//            rows of rs are never read for a valid token (h is zero there, rows are independent through the remaining
//            eltwise ops).
//   MHC_CNC: unpack / math inits hoisted out of the per-tile loops and up to 4 tiles per dst section (same tile ops,
//   same order). MHC_RMU: the row-major copy is untilized here (pack_untilize of the bf16 out tiles) instead of 2 T GPC
//   32 B NoC copies on the writer.

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ones = get_compile_time_arg_val(2);
    constexpr uint32_t cb_hs = get_compile_time_arg_val(3);  // bf16 h
    constexpr uint32_t cb_sq = get_compile_time_arg_val(4);  // fp32 h^2
    constexpr uint32_t cb_p = get_compile_time_arg_val(5);   // fp32 partial
    constexpr uint32_t cb_tot = get_compile_time_arg_val(6);
    constexpr uint32_t cb_w = get_compile_time_arg_val(7);
    constexpr uint32_t cb_rs = get_compile_time_arg_val(8);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(9);
    constexpr uint32_t cb_out = get_compile_time_arg_val(10);
    constexpr uint32_t T = get_compile_time_arg_val(11);
    constexpr uint32_t G = get_compile_time_arg_val(12);
    constexpr uint32_t GPC = get_compile_time_arg_val(13);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(14);
    const uint32_t ng = GPC;

    compute_kernel_hw_startup(cb_a, cb_x, cb_hs);
    CircularBuffer a(cb_a), x(cb_x), ones(cb_ones), hs(cb_hs), sq(cb_sq), p(cb_p), tot(cb_tot), w(cb_w), rs(cb_rs),
        tmp(cb_tmp), out(cb_out);
    a.wait_front(G);
    ones.wait_front(1);

    x.wait_front(ng * G);
    reconfig_data_format(cb_a, cb_x);
    matmul_init(cb_a, cb_x);
    for (uint32_t g = 0; g < ng; ++g) {
        tile_regs_acquire();
        for (uint32_t q = 0; q < G; ++q) {
            matmul_tiles(cb_a, cb_x, q, g * G + q, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        hs.reserve_back(1);
        pack_tile(0, cb_hs);
        hs.push_back(1);
        tile_regs_release();
    }
    x.pop_front(ng * G);

    hs.wait_front(ng);
    pack_reconfig_data_format(cb_sq);
#if defined(MHC_CNC)
    reconfig_data_format(cb_hs, cb_hs);
    mul_init(cb_hs, cb_hs);
    for (uint32_t g0 = 0; g0 < ng; g0 += 4) {
        const uint32_t nb = ng - g0 < 4 ? ng - g0 : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < nb; ++i) {
            mul_tiles(cb_hs, cb_hs, g0 + i, g0 + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        sq.reserve_back(nb);
        for (uint32_t i = 0; i < nb; ++i) {
            pack_tile(i, cb_sq);
        }
        sq.push_back(nb);
        tile_regs_release();
    }
#else
    for (uint32_t g = 0; g < ng; ++g) {
        reconfig_data_format(cb_hs, cb_hs);
        mul_init(cb_hs, cb_hs);
        tile_regs_acquire();
        mul_tiles(cb_hs, cb_hs, g, g, 0);
        tile_regs_commit();
        tile_regs_wait();
        sq.reserve_back(1);
        pack_tile(0, cb_sq);
        sq.push_back(1);
        tile_regs_release();
    }
#endif

    sq.wait_front(ng);
    reconfig_data_format(cb_sq, cb_ones);
    matmul_init(cb_sq, cb_ones);
    tile_regs_acquire();
    for (uint32_t g = 0; g < ng; ++g) {
        matmul_tiles(cb_sq, cb_ones, g, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    p.reserve_back(1);
    pack_tile(0, cb_p);
    p.push_back(1);
    tile_regs_release();

#if defined(MHC_XCH)
    {
        CircularBuffer rtb(XCH_RT);
        rtb.wait_front(1);
        reconfig_data_format_srca(XCH_RT);
        copy_init(XCH_RT);
        pack_reconfig_data_format(cb_tot);
        tile_regs_acquire();
        copy_tile(XCH_RT, 0, 0);
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(0);
        tile_regs_commit();
        tile_regs_wait();
        tot.reserve_back(1);
        pack_tile(0, cb_tot);
        tot.push_back(1);
        tile_regs_release();
        rtb.pop_front(1);
    }
#endif
    // rs = rsqrt(R @ ones + eps')   (R[t, k] = partial sum of squares of core k, token t)
    tot.wait_front(1);
    reconfig_data_format(cb_tot, cb_ones);
    matmul_init(cb_tot, cb_ones);
    tile_regs_acquire();
    matmul_tiles(cb_tot, cb_ones, 0, 0, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
#if defined(MHC_SFR)
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, SFR_IT, DST_ACCUM_MODE, false), 0, VectorMode::R));
#else
    rsqrt_tile(0);
#endif
    tile_regs_commit();
    tile_regs_wait();
    rs.reserve_back(1);
    pack_tile(0, cb_rs);
    rs.push_back(1);
    tile_regs_release();
    rs.wait_front(1);
    w.wait_front(ng);

#if defined(MHC_CNC)
    reconfig_data_format(cb_hs, cb_rs);
    mul_init(cb_hs, cb_rs);
    for (uint32_t g0 = 0; g0 < ng; g0 += 4) {
        const uint32_t nb = ng - g0 < 4 ? ng - g0 : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < nb; ++i) {
            mul_tiles(cb_hs, cb_rs, g0 + i, 0, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        tmp.reserve_back(nb);
        for (uint32_t i = 0; i < nb; ++i) {
            pack_tile(i, cb_tmp);
        }
        tmp.push_back(nb);
        tile_regs_release();
    }
    tmp.wait_front(ng);
    pack_reconfig_data_format(cb_out);
    reconfig_data_format(cb_tmp, cb_w);
    mul_init(cb_tmp, cb_w);
    for (uint32_t g0 = 0; g0 < ng; g0 += 4) {
        const uint32_t nb = ng - g0 < 4 ? ng - g0 : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < nb; ++i) {
            mul_tiles(cb_tmp, cb_w, g0 + i, g0 + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(nb);
        for (uint32_t i = 0; i < nb; ++i) {
            pack_tile(i, cb_out);
        }
        out.push_back(nb);
        tile_regs_release();
    }
#else
    for (uint32_t g = 0; g < ng; ++g) {
        reconfig_data_format(cb_hs, cb_rs);
        mul_init(cb_hs, cb_rs);
        tile_regs_acquire();
        mul_tiles(cb_hs, cb_rs, g, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        tmp.reserve_back(1);
        pack_tile(0, cb_tmp);
        tmp.push_back(1);
        tile_regs_release();
    }
    tmp.wait_front(ng);
    pack_reconfig_data_format(cb_out);
    for (uint32_t g = 0; g < ng; ++g) {
        reconfig_data_format(cb_tmp, cb_w);
        mul_init(cb_tmp, cb_w);
        tile_regs_acquire();
        mul_tiles(cb_tmp, cb_w, g, g, 0);
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(1);
        pack_tile(0, cb_out);
        out.push_back(1);
        tile_regs_release();
    }
#endif
#if defined(MHC_RMU)
    // the compute never pops cb_out (the writer does): no second consumer advances its acked count
    {
        CircularBuffer rmu(RMU_CB);
        out.wait_front(ng);
        reconfig_data_format_srca(cb_out);  // srcA still holds the fp32 tmp format of the last multiply
        copy_init(cb_out);
        pack_untilize_dest_init<1, GPC>(RMU_CB);
        rmu.reserve_back(ng);
        for (uint32_t g = 0; g < ng; ++g) {
            tile_regs_acquire();
            copy_tile(cb_out, g, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<1, GPC>(RMU_CB, 1, g);
            tile_regs_release();
        }
        rmu.push_back(ng);
        pack_untilize_uninit(RMU_CB);
    }
#endif
}
