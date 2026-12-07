// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "../ozaki_sfpu_helpers.hpp"

void kernel_main() {
    const uint32_t nrows = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t P = get_compile_time_arg_val(1);
    constexpr uint32_t NA = get_compile_time_arg_val(2);
    constexpr uint32_t KS = get_compile_time_arg_val(3);

    static constexpr uint32_t AIDX[32] = {
        get_compile_time_arg_val(4),  get_compile_time_arg_val(5),  get_compile_time_arg_val(6),
        get_compile_time_arg_val(7),  get_compile_time_arg_val(8),  get_compile_time_arg_val(9),
        get_compile_time_arg_val(10), get_compile_time_arg_val(11), get_compile_time_arg_val(12),
        get_compile_time_arg_val(13), get_compile_time_arg_val(14), get_compile_time_arg_val(15),
        get_compile_time_arg_val(16), get_compile_time_arg_val(17), get_compile_time_arg_val(18),
        get_compile_time_arg_val(19), get_compile_time_arg_val(20), get_compile_time_arg_val(21),
        get_compile_time_arg_val(22), get_compile_time_arg_val(23), get_compile_time_arg_val(24),
        get_compile_time_arg_val(25), get_compile_time_arg_val(26), get_compile_time_arg_val(27),
        get_compile_time_arg_val(28), get_compile_time_arg_val(29), get_compile_time_arg_val(30),
        get_compile_time_arg_val(31), get_compile_time_arg_val(32), get_compile_time_arg_val(33),
        get_compile_time_arg_val(34), get_compile_time_arg_val(35),
    };
    static constexpr uint32_t WIDX[32] = {
        get_compile_time_arg_val(36), get_compile_time_arg_val(37), get_compile_time_arg_val(38),
        get_compile_time_arg_val(39), get_compile_time_arg_val(40), get_compile_time_arg_val(41),
        get_compile_time_arg_val(42), get_compile_time_arg_val(43), get_compile_time_arg_val(44),
        get_compile_time_arg_val(45), get_compile_time_arg_val(46), get_compile_time_arg_val(47),
        get_compile_time_arg_val(48), get_compile_time_arg_val(49), get_compile_time_arg_val(50),
        get_compile_time_arg_val(51), get_compile_time_arg_val(52), get_compile_time_arg_val(53),
        get_compile_time_arg_val(54), get_compile_time_arg_val(55), get_compile_time_arg_val(56),
        get_compile_time_arg_val(57), get_compile_time_arg_val(58), get_compile_time_arg_val(59),
        get_compile_time_arg_val(60), get_compile_time_arg_val(61), get_compile_time_arg_val(62),
        get_compile_time_arg_val(63), get_compile_time_arg_val(64), get_compile_time_arg_val(65),
        get_compile_time_arg_val(66), get_compile_time_arg_val(67),
    };

    constexpr uint32_t cb_a = 0;
    constexpr uint32_t cb_w = 1;
    constexpr uint32_t cb_s = 2;
    constexpr uint32_t cb_b_raw = 3;
    constexpr uint32_t cb_b_bcast = 4;
    constexpr uint32_t cb_re = 10;
    constexpr uint32_t cb_x = 11;
    constexpr uint32_t cb_q = 12;
    constexpr uint32_t cb_o = 16;

#if USE_KSPLIT
    constexpr uint32_t cb_slice_dst = cb_x;
#else
    constexpr uint32_t cb_slice_dst = cb_s;
#endif

#if HAS_BIAS && BIAS_IS_1ROW
    constexpr uint32_t cb_b = cb_b_bcast;
#else
    constexpr uint32_t cb_b = cb_b_raw;
#endif

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_s, cb_w, cb_o);
    MATH((TTI_SFPCONFIG(0, 0xF, 1)));

#if USE_LINOVL
    constexpr uint32_t LO_SEM = semaphore::PACK_DONE;
    MATH((t6_semaphore_init(LO_SEM, 0, 1)));
    PACK((ozaki_sfpu::t2_begin()));
#endif

    // Wait for resident B slices (all NB distinct slices across Kt * nt tiles).
    uint32_t max_b_idx = 0;
    for (uint32_t p = 0; p < P; ++p) {
        if (WIDX[p] > max_b_idx) {
            max_b_idx = WIDX[p];
        }
    }
    // Reader pushes NB * Kt * nt tiles; use cb_w wait on the full push count.
    // Derive NB indirectly? No: pass wait via cb_w using NB? Wait: compute only needs cb_w ready,
    // wait on (max_b_idx + 1) * Kt * nt is always <= NB * Kt * nt, and popping at end is unnecessary
    // since kernel exits. Even cleaner: wait_front(1) after barrier guarantees all tiles are in L1!
    cb_wait_front(cb_w, (max_b_idx + 1) * Kt * nt);

#if HAS_BIAS
    cb_wait_front(cb_b_raw, nt);
#if BIAS_IS_1ROW
    // Expand row-0 bias once into cb_b_bcast so every row uses fast copy_tile + SFPLOADMACRO add.
    cb_reserve_back(cb_b_bcast, nt);
    pack_reconfig_data_format(cb_b_bcast);
    for (uint32_t n0 = 0; n0 < nt; n0 += 4) {
        const uint32_t nc = (nt - n0) < 4 ? (nt - n0) : 4;
        tile_regs_acquire();
        reconfig_data_format_srca(cb_b_raw);
        unary_bcast_init<BroadcastType::ROW>(cb_b_raw);
        for (uint32_t n = 0; n < nc; ++n) {
            unary_bcast<BroadcastType::ROW>(cb_b_raw, n0 + n, n);
        }
        unary_bcast_uninit<BroadcastType::ROW>(cb_b_raw);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t n = 0; n < nc; ++n) {
            pack_tile<true>(n, cb_b_bcast, n0 + n);
        }
        tile_regs_release();
    }
    cb_push_back(cb_b_bcast, nt);
    cb_pop_front(cb_b_raw, nt);
    cb_wait_front(cb_b_bcast, nt);
#endif
#endif

    for (uint32_t ri = 0; ri < nrows; ++ri) {
        // ---- Phase 1: bfp8_b packer slicing of A (KEEPR keeps residual in DEST across slices) ----
        cb_wait_front(cb_a, KS);
        cb_reserve_back(cb_slice_dst, NA * KS);
        constexpr uint32_t GB = 4;
        for (uint32_t kb = 0; kb < KS; kb += GB) {
            const uint32_t g = (KS - kb) < GB ? (KS - kb) : GB;
            for (uint32_t k = 0; k < NA; ++k) {
                if (k > 0) {
                    cb_wait_front(cb_q, GB);
                }
                tile_regs_acquire();
                if (k == 0) {
                    reconfig_data_format_srca(cb_a);
                    copy_init(cb_a);
                    for (uint32_t t = 0; t < g; ++t) {
                        copy_tile(cb_a, kb + t, t);
                    }
                } else {
                    reconfig_data_format_srca(cb_q);
                    copy_init(cb_q);
                    for (uint32_t t = 0; t < g; ++t) {
                        copy_tile(cb_q, t, 4 + t);
                    }
                    if (k == 1) {
                        OZ_CFG_SUB();
                    }
                    for (uint32_t t = 0; t < g; ++t) {
                        OZ_BINOP_D(t, 4, false);
                    }
                }
                tile_regs_commit();
                if (k > 0) {
                    cb_pop_front(cb_q, GB);
                }
                if (k + 1 < NA) {
                    cb_reserve_back(cb_q, GB);
                }
                tile_regs_wait();
                pack_reconfig_data_format(cb_slice_dst);
                for (uint32_t t = 0; t < g; ++t) {
                    pack_tile<true>(t, cb_slice_dst, k * KS + kb + t);
                }
                if (k + 1 < NA) {
                    for (uint32_t t = 0; t < g; ++t) {
                        pack_tile<true>(t, cb_q, t);
                    }
                    // Release DEST without clearing so dst[0..g-1] stay resident for slice k+1.
                    PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
                    cb_push_back(cb_q, GB);
                } else {
                    tile_regs_release();
                }
            }
        }
        cb_push_back(cb_slice_dst, NA * KS);
        cb_pop_front(cb_a, KS);

        // ---- Phase 2: Pair matmuls + fused epilogue ----
        cb_wait_front(cb_s, NA * Kt);
#if HAS_RESID
        cb_wait_front(cb_re, nt);
#endif
        cb_reserve_back(cb_o, nt);
        pack_reconfig_data_format(cb_o);

#if USE_LINOVL
        // Overlap pack-thread gelu3_fp32 on DEST half `hf` with math-thread pair matmuls on half `1 - hf`.
        constexpr uint32_t NCH = LINOVL_NCH;
        const uint32_t nc0 = nt < NCH ? nt : NCH;
        tile_regs_acquire();
        uint32_t lo_c = 0;
        reconfig_data_format<SrcOrder::Reverse>(cb_s, cb_w);
        matmul_block_init<true>(cb_s, cb_w, 0, nc0, 1, Kt);

        for (uint32_t n0 = 0; n0 < nt; n0 += NCH, ++lo_c) {
            const uint32_t nc = (nt - n0) < NCH ? (nt - n0) : NCH;
            const uint32_t hf = lo_c & 1u;
            const uint32_t d0 = 4u * hf;
            const uint32_t sc = 4u - d0;

            for (uint32_t p = 0; p < P; ++p) {
                const uint32_t w0 = (WIDX[p] * Kt) * nt + n0;
                matmul_block_k<true>(cb_s, cb_w, AIDX[p] * Kt, w0, d0, false, nc, 1, Kt, Kt, nt);
            }
            MATH((TTI_SEMWAIT(
                p_stall::STALL_SYNC | p_stall::STALL_SFPU | p_stall::STALL_MATH,
                semaphore::t6_sem(LO_SEM),
                p_stall::STALL_ON_MAX)));
#if HAS_BIAS
            reconfig_data_format_srca(cb_b);
            copy_init(cb_b);
            for (uint32_t n = 0; n < nc; ++n) {
                copy_tile(cb_b, n0 + n, sc + n);
            }
            OZ_CFG_ADD();
            if (hf == 0) {
                for (uint32_t n = 0; n < nc; ++n) {
                    OZ_BINOP_D(n, 4, false);
                }
            } else {
                for (uint32_t n = 0; n < nc; ++n) {
                    OZ_BINOP_D(n, 4, true);
                }
            }
#endif
            MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
            MATH((TT_ZEROACC(p_zeroacc::CLR_HALF, 1, 0, ADDR_MOD_1, 1u - hf)));
            {
                const uint32_t left = nt - n0 - nc;
                reconfig_data_format<SrcOrder::Reverse>(cb_s, cb_w);
                matmul_block_init<true>(cb_s, cb_w, 0, left == 0 ? nc0 : (left < NCH ? left : NCH), 1, Kt);
            }
            MATH((t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(LO_SEM)));
            PACK((TTI_SEMWAIT(
                p_stall::STALL_SFPU | p_stall::STALL_SYNC, semaphore::t6_sem(LO_SEM), p_stall::STALL_ON_ZERO)));
            for (uint32_t n = 0; n < nc; ++n) {
                PACK((ozaki_sfpu::t2_gelu_tile(d0 + n)));
            }
            PACK((TTI_STALLWAIT(p_stall::STALL_TDMA, p_stall::WAIT_SFPU)));
            for (uint32_t n = 0; n < nc; ++n) {
                pack_tile<true>(d0 + n, cb_o, n0 + n);
            }
            PACK((t6_semaphore_get<p_stall::PACK>(LO_SEM)));
        }
        PACK((ozaki_sfpu::t2_end()));
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
#else
        constexpr uint32_t NCHUNK = (HAS_BIAS || HAS_RESID) ? 4u : 8u;
        for (uint32_t n0 = 0; n0 < nt; n0 += NCHUNK) {
            const uint32_t nc = (nt - n0) < NCHUNK ? (nt - n0) : NCHUNK;
            tile_regs_acquire();
            reconfig_data_format<SrcOrder::Reverse>(cb_s, cb_w);
            matmul_block_init<true>(cb_s, cb_w, 0, nc, 1, Kt);
            for (uint32_t p = 0; p < P; ++p) {
                const uint32_t w0 = (WIDX[p] * Kt) * nt + n0;
                matmul_block_k<true>(cb_s, cb_w, AIDX[p] * Kt, w0, 0, false, nc, 1, Kt, Kt, nt);
            }
#if HAS_BIAS
            reconfig_data_format_srca(cb_b);
            copy_init(cb_b);
            for (uint32_t n = 0; n < nc; ++n) {
                copy_tile(cb_b, n0 + n, 4 + n);
            }
            OZ_CFG_ADD();
            for (uint32_t n = 0; n < nc; ++n) {
                OZ_BINOP_D(n, 4, false);
            }
#endif
#if HAS_GELU
            for (uint32_t n = 0; n < nc; ++n) {
                OZ_GELU3_TILE(n);
            }
#endif
#if HAS_RESID
            reconfig_data_format_srca(cb_re);
            copy_init(cb_re);
            for (uint32_t n = 0; n < nc; ++n) {
                copy_tile(cb_re, n0 + n, 4 + n);
            }
#if !HAS_BIAS || HAS_GELU
            OZ_CFG_ADD();
#endif
            for (uint32_t n = 0; n < nc; ++n) {
                OZ_BINOP_D(n, 4, false);
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t n = 0; n < nc; ++n) {
                pack_tile<true>(n, cb_o, n0 + n);
            }
            tile_regs_release();
        }
#endif

        cb_push_back(cb_o, nt);
        cb_pop_front(cb_s, NA * Kt);
#if HAS_RESID
        cb_pop_front(cb_re, nt);
#endif
    }
}
