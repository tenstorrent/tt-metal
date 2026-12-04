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
#include "ckernel_sfpu_rsqrt.h"
#include "ckernel_sfpu_binop_with_unary.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#ifdef GNORM_SILUT
#include "conv2_silut.hpp"  // bit-identical 2-row TTI SiLU (pack thread here)
#endif

// gnorm2's passes with EVERY SFPU op (SiLU, eps add, rsqrt) on the PACK thread, on the DEST half the
// math thread just committed (conv2_compute.cpp's PSFPU pattern), so the SFPU work overlaps the math thread's FPU
// work (squares, row-mean matmul, scaling multiplies) of the neighbouring passes. Nothing SFPU stays on the math
// thread (LRegs / programmable constants are shared); SiLU and rsqrt both program Prgm0/1, so the pack thread reloads
// the constants before each. SiLU bf16-grade (z is bf16 / bfp8) unless GNORM_SILU32.
#ifndef GNORM_SILU32
#define GNORM_SILU32 0
#endif

#ifdef TRISC_PACK
inline void p_silu_consts() {
    ckernel::sfpu::sfpu_reciprocal_init<false>();
    ckernel::sfpu::_init_exp_hoisted_prgm_consts_();
}
inline void p_rsqrt_consts() {  // = sqrt_init<false> without its counter reset
    sfpi::vConstIntPrgm0 = 0x5f1110a0;
    sfpi::vConstFloatPrgm1 = 2.2825186f;
    sfpi::vConstFloatPrgm2 = 2.2533049f;
}
#endif
inline void p_sfpu_begin() {
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
}
inline void p_sfpu_end() { PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)); }

void kernel_main() {
    constexpr uint32_t Vt = get_compile_time_arg_val(0);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(1);
    const uint32_t wi_count = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_o = 0, cb_z = 1, cb_w = 2, cb_c = 3, cb_sq = 4, cb_inv = 5, cb_s = 6;
    constexpr uint32_t cb_out = 16;
    static_assert(Vt <= 4, "one fp32 dest half per pass");

    compute_kernel_hw_startup(cb_o, cb_o, cb_out);
    silu_tile_init_pack();  // the pack thread's one-time SFPU setup (config reg, addr mods) + SiLU constants
    cb_wait_front(cb_w, Vt);
    cb_wait_front(cb_c, 1);
    for (uint32_t i = 0; i < wi_count; i++) {
        cb_wait_front(cb_o, Vt);
        cb_wait_front(cb_z, Vt);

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

        // s = silu(z): math copies z into dest, the pack thread runs the SiLU and packs
        cb_reserve_back(cb_s, Vt);
        reconfig_data_format_srca(cb_z);
        pack_reconfig_data_format(cb_s);
        copy_init(cb_z);
        tile_regs_acquire();
        for (uint32_t vt = 0; vt < Vt; vt++) {
            copy_tile(cb_z, vt, vt);
        }
        tile_regs_commit();
        p_sfpu_begin();
        PACK((p_silu_consts()));
#if defined(GNORM_SILUT) && !GNORM_SILU32
        PACK((sfpi::vConstFloatPrgm2 = ckernel::sfpu::EXP_21F_C2));
        for (uint32_t vt = 0; vt < Vt; vt++) {
            PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, true, silu_tti_face2, vt, VectorMode::RC)));
        }
#else
        for (uint32_t vt = 0; vt < Vt; vt++) {
            silu_tile_pack<GNORM_SILU32 != 0>(vt);
        }
#endif
        p_sfpu_end();
        for (uint32_t vt = 0; vt < Vt; vt++) {
            pack_tile(vt, cb_s);
        }
        tile_regs_release();
        cb_push_back(cb_s, Vt);
        cb_pop_front(cb_z, Vt);

        // inv = rsqrt(sq @ (1/V) + eps): math matmul, pack thread eps add + rsqrt
        cb_wait_front(cb_sq, Vt);
        cb_reserve_back(cb_inv, 1);
        reconfig_data_format(cb_c, cb_sq);  // matmul(in0=sq, in1=c): in1->srcA, in0->srcB
        pack_reconfig_data_format(cb_inv);
        matmul_init(cb_sq, cb_c);
        tile_regs_acquire();
        for (uint32_t vt = 0; vt < Vt; vt++) {
            matmul_tiles(cb_sq, cb_c, vt, 0, 0);
        }
        tile_regs_commit();
        p_sfpu_begin();
        PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_add, (false, 8, DST_ACCUM_MODE), 0, VectorMode::RC, eps_bits)));
        PACK((p_rsqrt_consts()));
        PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_rsqrt, (false, 8, DST_ACCUM_MODE, false), 0, VectorMode::RC)));
        p_sfpu_end();
        pack_tile(0, cb_inv, 0);
        tile_regs_release();
        cb_push_back(cb_inv, 1);
        cb_pop_front(cb_sq, Vt);

        // out = ((o * inv) * w) * s  (FPU only)
        cb_wait_front(cb_inv, 1);
        cb_wait_front(cb_s, Vt);
        cb_reserve_back(cb_out, Vt);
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
    }
}
