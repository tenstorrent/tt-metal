// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN fused gated norm, compute v2 (fewer passes; Vt <= 4 tiles per item, one dest acquire per pass):
//   sq  = o * o                                   -> cb_sq (fp32)
//   inv = rsqrt(sq @ (1/V) + eps)                 -> cb_inv (fp32, every column = the row's value)
//   s   = silu(z)                                 -> cb_s (fp32)
//   out = ((o * inv) * w) * s                     dest-reuse multiplies (Blackhole), no fp32 round trip of o*inv
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/eltwise_mul_scalar.h"
#include "conv2_prof.hpp"
#ifdef GNORM_SILUT
#include "conv2_silut.hpp"  // bit-identical 2-row TTI SiLU (math thread here)
#endif
#ifdef GNORM_SILUP
#include "conv2_silup.hpp"  // polynomial SiLU (16 instr/row, accuracy-checked, not bit-identical)
#endif  // zones under CONV2_PROF (PPLX_GNORM_PROF=1)

#ifndef GNORM_SILU32
#define GNORM_SILU32 0
#endif

void kernel_main() {
    constexpr uint32_t Vt = get_compile_time_arg_val(0);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(1);
    const uint32_t wi_count = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_o = 0, cb_z = 1, cb_w = 2, cb_c = 3, cb_sq = 4, cb_inv = 5, cb_s = 6;
    constexpr uint32_t cb_out = 16;
    static_assert(Vt <= 4, "one fp32 dest half per pass");

    C2INIT();
#ifdef CONV2_PROF
    const uint32_t g_t0 = c2clk();
#endif
    compute_kernel_hw_startup(cb_o, cb_o, cb_out);
    cb_wait_front(cb_w, Vt);
    cb_wait_front(cb_c, 1);
#if defined(GNORM_DBG_PASSTHRU)
    // debug: no math, the CBs only flow (reader + writer floor)
    for (uint32_t i = 0; i < wi_count; i++) {
        cb_wait_front(cb_o, Vt);
        cb_wait_front(cb_z, Vt);
        cb_reserve_back(cb_out, Vt);
        cb_push_back(cb_out, Vt);
        cb_pop_front(cb_o, Vt);
        cb_pop_front(cb_z, Vt);
    }
    return;
#endif
    for (uint32_t i = 0; i < wi_count; i++) {
#ifdef CONV2_PROF
        uint32_t g_a = c2clk();
#define GZ(k)                         \
    do {                              \
        const uint32_t g_b = c2clk(); \
        c2acc[k] += g_b - g_a;        \
        g_a = g_b;                    \
    } while (0)
#else
#define GZ(k)
#endif
        cb_wait_front(cb_o, Vt);
        cb_wait_front(cb_z, Vt);
        GZ(0);

        // sq = o * o
        cb_reserve_back(cb_sq, Vt);
        reconfig_data_format(cb_o, cb_o);
        pack_reconfig_data_format(cb_sq);
        mul_init(cb_o, cb_o, false);
        tile_regs_acquire();
        for (uint32_t vt = 0; vt < Vt; vt++) {
            mul_tiles(cb_o, cb_o, vt, vt, vt);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t vt = 0; vt < Vt; vt++) {
            pack_tile(vt, cb_sq);
        }
        tile_regs_release();
        cb_push_back(cb_sq, Vt);
        GZ(1);

        // s = silu(z)  (independent of sq: overlaps its pack)
        cb_reserve_back(cb_s, Vt);
        reconfig_data_format_srca(cb_z);
        pack_reconfig_data_format(cb_s);
        copy_init(cb_z);
        tile_regs_acquire();
        for (uint32_t vt = 0; vt < Vt; vt++) {
            copy_tile(cb_z, vt, vt);
        }
#ifndef GNORM_DBG_NOSILU  // pricing (debug, wrong numerics): s = z
        silu_tile_init();
#if defined(GNORM_SILUP) && !GNORM_SILU32
        // PPLX_GNORM_SILUP=1: polynomial sigmoid on the math thread (conv2_silup.hpp)
        MATH((ckernel::sfpu::silu_poly_init()));
        for (uint32_t vt = 0; vt < Vt; vt++) {
            MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, true, silu_poly_face2, vt, VectorMode::RC)));
        }
        MATH((ckernel::sfpu::silu_poly_done()));
#elif defined(GNORM_SILUT) && !GNORM_SILU32
        // PPLX_GNORM_SILUT=1: the SiLU pass bound the op (math thread 65 of ~100 us at 8x512, device
        // zones); same instructions as silu_tile<false>, two rows interleaved
        MATH((sfpi::vConstFloatPrgm2 = ckernel::sfpu::EXP_21F_C2));
        for (uint32_t vt = 0; vt < Vt; vt++) {
            MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, true, silu_tti_face2, vt, VectorMode::RC)));
        }
#else
        for (uint32_t vt = 0; vt < Vt; vt++) {
            // bf16-grade SiLU (the cheaper exp; z is bfp8 / bf16 anyway) unless GNORM_SILU32
            silu_tile<GNORM_SILU32 != 0>(vt);
        }
#endif
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t vt = 0; vt < Vt; vt++) {
            pack_tile(vt, cb_s);
        }
        tile_regs_release();
        cb_push_back(cb_s, Vt);
        cb_pop_front(cb_z, Vt);
        GZ(2);

        // inv = rsqrt(sq @ (1/V) + eps)
        cb_wait_front(cb_sq, Vt);
        GZ(7);
        cb_reserve_back(cb_inv, 1);
        reconfig_data_format(cb_c, cb_sq);  // matmul(in0=sq, in1=c): in1->srcA, in0->srcB
        pack_reconfig_data_format(cb_inv);
        matmul_init(cb_sq, cb_c);
        tile_regs_acquire();
        for (uint32_t vt = 0; vt < Vt; vt++) {
            matmul_tiles(cb_sq, cb_c, vt, 0, 0);
        }
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_inv, 0);
        tile_regs_release();
        cb_push_back(cb_inv, 1);
        cb_pop_front(cb_sq, Vt);
        GZ(3);

        // out = ((o * inv) * w) * s
        cb_wait_front(cb_inv, 1);
        cb_wait_front(cb_s, Vt);
        GZ(7);
        cb_reserve_back(cb_out, Vt);
        GZ(5);
        reconfig_data_format(cb_o, cb_inv);
        pack_reconfig_data_format(cb_out);
        mul_init(cb_o, cb_inv, false);
        tile_regs_acquire();
        for (uint32_t vt = 0; vt < Vt; vt++) {
            mul_tiles(cb_o, cb_inv, vt, 0, vt);
        }
        reconfig_data_format(cb_w, cb_w);
        deepseek_binary_dest_reuse_tiles_init(cb_w);
        for (uint32_t vt = 0; vt < Vt; vt++) {
            deepseek_binary_dest_reuse_tiles<true>(cb_w, vt, vt);
        }
        reconfig_data_format(cb_s, cb_s);
        deepseek_binary_dest_reuse_tiles_init(cb_s);
        for (uint32_t vt = 0; vt < Vt; vt++) {
            deepseek_binary_dest_reuse_tiles<true>(cb_s, vt, vt);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t vt = 0; vt < Vt; vt++) {
            pack_tile(vt, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, Vt);
        cb_pop_front(cb_o, Vt);
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_s, Vt);
        GZ(4);
    }
#ifdef CONV2_PROF
    c2acc[6] = c2clk() - g_t0;
#endif
    C2DUMP();
}
