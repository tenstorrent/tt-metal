// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fully Fused Subsampler Stage 0 + Stage 1 + Stage 2 Compute (TRISC)
// Optimizations:
//   1. Hardware FP32 DST accumulation via TT_OP_ELWMUL(dest_accum_en=1, SRCB_BCAST_ROW) +
//      add_bcast_rows_reuse_dest(cb_bd) across ALL 3 kw taps per kh (Stage 1) and ALL 3 lt taps per grp (Stage 2)!
//      Cuts DW DST syncs and L1 packs 3.3x (20->6 syncs, 80->24 packs per stage; 100->30 syncs per unit v)!
//   2. Uniform BF16 CBs (ZERO reconfig_data_format flushes!) + FP32 4-DST half-bank ping-pong.
//   3. Fused PW bias + matmul + SiLU + pack_untilize_dest<4, 8> directly to cb_out.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/tilize.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"

#ifdef TRISC_MATH
FORCE_INLINE void fast_silu_4_tiles_math() {
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    sfpi::vLut16ss s01 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut16ss s23 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut16ss s45 = sfpi::l_reg[sfpi::LRegs::LReg2];
    sfpi::vLut16ii i01 = sfpi::l_reg[sfpi::LRegs::LReg4];
    sfpi::vLut16ii i23 = sfpi::l_reg[sfpi::LRegs::LReg5];
    sfpi::vLut16ii i45 = sfpi::l_reg[sfpi::LRegs::LReg6];
    for (uint32_t f = 0; f < 16u; ++f) {
#pragma GCC unroll 8
        for (int d = 0; d < 8; ++d) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat half = sfpi::vConstFloatPrgm0;
            sfpi::vFloat s = sfpi::lut(x * half, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain) + half;
            sfpi::dst_reg[0] = x * s;
            sfpi::dst_reg++;
        }
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    sfpi::l_reg[sfpi::LRegs::LReg0] = s01;
    sfpi::l_reg[sfpi::LRegs::LReg1] = s23;
    sfpi::l_reg[sfpi::LRegs::LReg2] = s45;
    sfpi::l_reg[sfpi::LRegs::LReg4] = i01;
    sfpi::l_reg[sfpi::LRegs::LReg5] = i23;
    sfpi::l_reg[sfpi::LRegs::LReg6] = i45;
    ckernel::math::clear_dst_reg_addr();
}
#endif

FORCE_INLINE void fast_silu_4_tiles() {
    MATH((fast_silu_4_tiles_math()));
}

FORCE_INLINE void mul_bcast_rows_acc_init(uint32_t icb0, uint32_t icb1) {
    mul_bcast_rows_init(icb0, icb1);
    MATH(({
        constexpr uint32_t nf = to_underlying(MATH_FIDELITY);
        if constexpr (nf > 0u) {
            ckernel_template tmp(
                nf, 2u,
                TT_OP_ELWMUL(0, 1 /*dest_accum_en*/, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0));
            tmp.set_last_inner_loop_instr(
                TT_OP_ELWMUL(0, 1, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_2, 0));
            tmp.set_last_outer_loop_instr(
                TT_OP_ELWMUL(p_setrwc::CLR_AB, 1, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_3, 0));
            tmp.program();
        } else {
            ckernel_template tmp(
                4u, 2u,
                TT_OP_ELWMUL(0, 1 /*dest_accum_en*/, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0));
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, p_setrwc::CR_AB, 0, 0, 0, p_setrwc::SET_AB));
            tmp.program();
        }
    }));
}

FORCE_INLINE void add_bcast_rows_reuse_dest_init(uint32_t icb) {
    UNPACK((llk_unpack_A_init<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, icb)));
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::ROW, MathFidelity::LoFi, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, icb, 0)));
}

FORCE_INLINE void add_bcast_rows_reuse_dest(uint32_t icb, uint32_t itile, uint32_t idst) {
    UNPACK((llk_unpack_A<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, itile)));
    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWADD, BroadcastType::ROW, DST_ACCUM_MODE, MathFidelity::LoFi, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, icb, idst, true)));
}

FORCE_INLINE void run_dw_pw_silu_stage1_tiled(
    uint32_t cb_tap, uint32_t cb_til, uint32_t cb_S, uint32_t cb_ones, uint32_t cb_acc, uint32_t cb_out,
    uint32_t cb_wd, uint32_t cb_bd, uint32_t cb_wp, uint32_t cb_bp
) {
    cb_reserve_back(cb_acc, 8);
    for (uint32_t kh = 0; kh < 3u; ++kh) {
        cb_wait_front(cb_tap, 16);
        cb_reserve_back(cb_til, 8);
        matmul_block_init(cb_S, cb_tap, false, 4, 1, 1);
        for (uint32_t half = 0; half < 2u; ++half) {
            tile_regs_acquire();
            matmul_block(cb_S, cb_tap, 0, 8u + half * 4u, 0, false, 4, 1, 1);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4u; ++k) pack_tile(k, cb_til);
            tile_regs_release();
        }
        cb_push_back(cb_til, 8);

        cb_wait_front(cb_til, 8);
        if (kh > 0u) {
            pack_reconfig_l1_acc(1);
            mul_bcast_rows_acc_init(cb_tap, cb_wd);
        }
        uint32_t wb0 = (kh * 3u + 0u) * 8u;
        uint32_t wb1 = (kh * 3u + 1u) * 8u;
        uint32_t wb2 = (kh * 3u + 2u) * 8u;
        for (uint32_t half = 0; half < 2u; ++half) {
            uint32_t h4 = half * 4u;
            tile_regs_acquire();
            if (kh == 0u) {
                mul_bcast_rows_acc_init(cb_tap, cb_wd);
            }
            for (uint32_t k = 0; k < 4u; ++k) {
                mul_tiles_bcast_rows(cb_til, cb_wd, h4 + k,      wb0 + h4 + k, k);
                mul_tiles_bcast_rows(cb_tap, cb_wd, h4 + k,      wb1 + h4 + k, k);
                mul_tiles_bcast_rows(cb_tap, cb_wd, 8u + h4 + k, wb2 + h4 + k, k);
            }
            if (kh == 0u) {
                add_bcast_rows_reuse_dest_init(cb_bd);
                for (uint32_t k = 0; k < 4u; ++k) {
                    add_bcast_rows_reuse_dest(cb_bd, h4 + k, k);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4u; ++k) pack_tile<true>(k, cb_acc, h4 + k);
            tile_regs_release();
        }
        if (kh > 0u) {
            pack_reconfig_l1_acc(0);
        }
        cb_pop_front(cb_til, 8);
        cb_pop_front(cb_tap, 16);
    }
    cb_push_back(cb_acc, 8);

    // 2. FUSED PW Bias + matmul_block [32, 256] @ [256, 256] + SiLU -> TILED directly to cb_out (ZERO untilize!)
    cb_wait_front(cb_acc, 8);
    cb_reserve_back(cb_out, 8);
    for (uint32_t half = 0; half < 2u; ++half) {
        const uint32_t h4 = half * 4u;
        tile_regs_acquire();
        mul_bcast_rows_init(cb_ones, cb_bp);
        for (uint32_t k = 0; k < 4u; ++k) {
            mul_tiles_bcast_rows(cb_ones, cb_bp, 0, h4 + k, k);
        }
        matmul_block_init(cb_acc, cb_wp, false, 4, 1, 8);
        for (uint32_t kt = 0; kt < 8u; ++kt) {
            matmul_block(cb_acc, cb_wp, kt, kt * 8u + h4, 0, false, 4, 1, 8);
        }
        fast_silu_4_tiles();
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < 4u; ++k) pack_tile(k, cb_out);
        tile_regs_release();
    }
    cb_pop_front(cb_acc, 8);
    cb_push_back(cb_out, 8);
}

FORCE_INLINE void run_dw_pw_silu_stage2_notilize(
    uint32_t cb_tap, uint32_t cb_til, uint32_t cb_S2, uint32_t cb_ones, uint32_t cb_acc, uint32_t cb_out,
    uint32_t cb_wd, uint32_t cb_bd, uint32_t cb_wp, uint32_t cb_bp
) {
    cb_reserve_back(cb_acc, 8);
    for (uint32_t grp = 0; grp < 3u; ++grp) {
        cb_wait_front(cb_tap, 16);
        cb_reserve_back(cb_til, 24);
        matmul_block_init(cb_S2, cb_tap, false, 4, 1, 1);
        for (uint32_t kw = 0; kw < 3u; ++kw) {
            for (uint32_t half = 0; half < 2u; ++half) {
                const uint32_t h4 = half * 4u;
                tile_regs_acquire();
                matmul_block(cb_S2, cb_tap, kw,      h4,      0, false, 4, 1, 1);
                matmul_block(cb_S2, cb_tap, 3u + kw, 8u + h4, 0, false, 4, 1, 1);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4u; ++k) pack_tile(k, cb_til);
                tile_regs_release();
            }
        }
        cb_pop_front(cb_tap, 16);
        cb_push_back(cb_til, 24);

        cb_wait_front(cb_til, 24);
        if (grp > 0u) {
            pack_reconfig_l1_acc(1);
            mul_bcast_rows_acc_init(cb_til, cb_wd);
        }
        uint32_t wb0 = (grp * 3u + 0u) * 8u;
        uint32_t wb1 = (grp * 3u + 1u) * 8u;
        uint32_t wb2 = (grp * 3u + 2u) * 8u;
        for (uint32_t half = 0; half < 2u; ++half) {
            uint32_t h4 = half * 4u;
            tile_regs_acquire();
            if (grp == 0u) {
                mul_bcast_rows_acc_init(cb_til, cb_wd);
            }
            for (uint32_t k = 0; k < 4u; ++k) {
                mul_tiles_bcast_rows(cb_til, cb_wd,      h4 + k, wb0 + h4 + k, k);
                mul_tiles_bcast_rows(cb_til, cb_wd,  8u + h4 + k, wb1 + h4 + k, k);
                mul_tiles_bcast_rows(cb_til, cb_wd, 16u + h4 + k, wb2 + h4 + k, k);
            }
            if (grp == 0u) {
                add_bcast_rows_reuse_dest_init(cb_bd);
                for (uint32_t k = 0; k < 4u; ++k) {
                    add_bcast_rows_reuse_dest(cb_bd, h4 + k, k);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4u; ++k) pack_tile<true>(k, cb_acc, h4 + k);
            tile_regs_release();
        }
        if (grp > 0u) {
            pack_reconfig_l1_acc(0);
        }
        cb_pop_front(cb_til, 24);
    }
    cb_push_back(cb_acc, 8);

    // 2. FUSED PW Bias + matmul_block [32, 256] @ [256, 256] + SiLU -> pack_untilize_dest<4, 8> directly to cb_out!
    cb_wait_front(cb_acc, 8);
    cb_reserve_back(cb_out, 8);
    pack_untilize_dest_init<4, 8>(cb_out);
    for (uint32_t half = 0; half < 2u; ++half) {
        const uint32_t h4 = half * 4u;
        tile_regs_acquire();
        mul_bcast_rows_init(cb_ones, cb_bp);
        for (uint32_t k = 0; k < 4u; ++k) {
            mul_tiles_bcast_rows(cb_ones, cb_bp, 0, h4 + k, k);
        }
        matmul_block_init(cb_acc, cb_wp, false, 4, 1, 8);
        for (uint32_t kt = 0; kt < 8u; ++kt) {
            matmul_block(cb_acc, cb_wp, kt, kt * 8u + h4, 0, false, 4, 1, 8);
        }
        fast_silu_4_tiles();
        tile_regs_commit();
        tile_regs_wait();
        pack_untilize_dest<4, 8>(cb_out, 1, half);
        tile_regs_release();
    }
    pack_untilize_uninit(cb_out);
#ifdef ARCH_BLACKHOLE
    MATH((llk_math_reconfig_remap(false)));
#endif
    cb_pop_front(cb_acc, 8);
    cb_push_back(cb_out, 8);
}

void kernel_main() {
    const uint32_t core_id = get_arg_val<uint32_t>(0);
    const uint32_t n_cores = get_arg_val<uint32_t>(1);

    constexpr uint32_t Ho2   = get_compile_time_arg_val(0);
    constexpr uint32_t B_VAL = get_compile_time_arg_val(1);

    constexpr uint32_t cb_patch = 0;
    constexpr uint32_t cb_w0    = 1;
    constexpr uint32_t cb_til0  = 3;
    constexpr uint32_t cb_x0    = 4;
    constexpr uint32_t cb_tap2  = 5;
    constexpr uint32_t cb_wd1   = 6;
    constexpr uint32_t cb_bd1   = 7;
    constexpr uint32_t cb_wp1   = 8;
    constexpr uint32_t cb_bp1   = 9;
    constexpr uint32_t cb_til   = 11;
    constexpr uint32_t cb_acc   = 12;
    constexpr uint32_t cb_S2    = 13;
    constexpr uint32_t cb_L     = 15;
    constexpr uint32_t cb_out   = 16;
    constexpr uint32_t cb_wd2   = 17;
    constexpr uint32_t cb_bd2   = 18;
    constexpr uint32_t cb_wp2   = 19;
    constexpr uint32_t cb_bp2   = 20;
    constexpr uint32_t cb_S     = 21;
    constexpr uint32_t cb_tap1  = 22;
    constexpr uint32_t cb_ones  = 23;

    compute_kernel_hw_startup(cb_patch, cb_w0, cb_til0);
    silu_tile_init();
    cb_wait_front(cb_L, 1);
    int32_t L2_arr[16];
    int32_t L1_arr[16];
    for (uint32_t b = 0; b < 16u; ++b) {
        L2_arr[b] = static_cast<int32_t>(read_tile_value(cb_L, 0, b));
        L1_arr[b] = static_cast<int32_t>(read_tile_value(cb_L, 0, 32u + b));
    }
    cb_pop_front(cb_L, 1);

    cb_wait_front(cb_S, 1);
    cb_wait_front(cb_S2, 6);
    cb_wait_front(cb_ones, 1);
    cb_wait_front(cb_w0, 8);
    cb_wait_front(cb_wp1, 64);
    cb_wait_front(cb_wp2, 64);
    cb_wait_front(cb_wd1, 72);
    cb_wait_front(cb_bd1, 8);
    cb_wait_front(cb_bp1, 8);
    cb_wait_front(cb_wd2, 72);
    cb_wait_front(cb_bd2, 8);
    cb_wait_front(cb_bp2, 8);

    uint32_t cum[17];
    cum[0] = 0;
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t lb = L2_arr[b];
        uint32_t u_lb = (lb > 0) ? static_cast<uint32_t>(lb) : 0u;
        if (u_lb > Ho2) u_lb = Ho2;
        cum[b + 1] = cum[b] + ((u_lb + 1u) >> 1);
    }
    const uint32_t total_v = cum[B_VAL];
    const uint32_t base_v  = total_v / n_cores;
    const uint32_t rem_v   = total_v - base_v * n_cores;
    const uint32_t v_start = core_id * base_v + (core_id < rem_v ? core_id : rem_v);
    const uint32_t v_end   = v_start + base_v + (core_id < rem_v ? 1u : 0u);

    uint32_t b = 0;
    int32_t last_ho0_b = -1;
    int32_t last_ho0   = -999;

    for (uint32_t v = v_start; v < v_end; ++v) {
        while (v >= cum[b + 1]) ++b;
        uint32_t u_loc = v - cum[b];
        int32_t L1_b   = L1_arr[b];
        uint32_t sr_start = (v == v_start && u_loc > 0u) ? 0u : 1u;

        for (uint32_t sr = sr_start; sr < 5u; ++sr) {
            int32_t ho1 = static_cast<int32_t>(4u * u_loc) - 1 + static_cast<int32_t>(sr);
            if (ho1 >= 0 && ho1 < L1_b) {
                bool need_prev = (ho1 > 0) && !((int32_t)b == last_ho0_b && last_ho0 == 2 * ho1 - 1);
                uint32_t n_sub0 = need_prev ? 3u : 2u;
                uint32_t n_tiles0 = n_sub0 * 2u;
                last_ho0_b = (int32_t)b;
                last_ho0   = 2 * ho1 + 1;

                tilize_init(cb_patch, 1, cb_til0);
                for (uint32_t i = 0; i < n_tiles0; ++i) {
                    cb_wait_front(cb_patch, 1);
                    cb_reserve_back(cb_til0, 1);
                    tilize_block(cb_patch, 1, cb_til0);
                    cb_pop_front(cb_patch, 1);
                    cb_push_back(cb_til0, 1);
                }
                tilize_uninit(cb_patch, cb_til0);

                matmul_block_init(cb_til0, cb_w0, false, 4, 1, 1);
                for (uint32_t r = 0; r < n_tiles0; ++r) {
                    cb_wait_front(cb_til0, 1);
                    cb_reserve_back(cb_x0, 8);
                    for (uint32_t half = 0; half < 2u; ++half) {
                        tile_regs_acquire();
                        matmul_block(cb_til0, cb_w0, 0, half * 4u, 0, false, 4, 1, 1);
                        fast_silu_4_tiles();
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t k = 0; k < 4u; ++k) pack_tile(k, cb_x0);
                        tile_regs_release();
                    }
                    cb_pop_front(cb_til0, 1);
                    cb_push_back(cb_x0, 8);
                }

                run_dw_pw_silu_stage1_tiled(
                    cb_tap1, cb_til, cb_S, cb_ones, cb_acc, cb_out,
                    cb_wd1, cb_bd1, cb_wp1, cb_bp1
                );
            }
        }

        run_dw_pw_silu_stage2_notilize(
            cb_tap2, cb_til, cb_S2, cb_ones, cb_acc, cb_out,
            cb_wd2, cb_bd2, cb_wp2, cb_bp2
        );
    }

    cb_pop_front(cb_S, 1);
    cb_pop_front(cb_S2, 6);
    cb_pop_front(cb_ones, 1);
    cb_pop_front(cb_w0, 8);
    cb_pop_front(cb_wp1, 64);
    cb_pop_front(cb_wp2, 64);
    cb_pop_front(cb_wd1, 72);
    cb_pop_front(cb_bd1, 8);
    cb_pop_front(cb_bp1, 8);
    cb_pop_front(cb_wd2, 72);
    cb_pop_front(cb_bd2, 8);
    cb_pop_front(cb_bp2, 8);
}
