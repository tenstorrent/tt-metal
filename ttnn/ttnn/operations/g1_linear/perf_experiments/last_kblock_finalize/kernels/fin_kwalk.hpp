// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// perf_experiments/last_kblock_finalize -- isolated bench of g1_linear's last-K-block finalize
// (fp32 L1-accumulated partials + the last K-block's matmul -> bf16 output).
//
// fw::walk_kw          = a faithful copy of the op's kw::matmul_accumulate_interm (g1_linear_kwalk.hpp), no
//                        zones, uniform K deliveries (no head ramp / tail split). stream_out == true is the op's
//                        raw bias-free walk; stream_out == false leaves the block fronted in partials (Interm).
// fw::walk_reload<R>   = CANDIDATE. K-blocks 0..n-2 exactly as walk_kw (packer L1 acc into fp32 partials, row
//                        groups pushed at K-block n-2 so the last K-block starts without waiting on the packer);
//                        the last K-block reloads each subblock's partials into DEST, accumulates the last
//                        K-block's MVMULs on top and packs the final bf16 tiles straight to the output (no second
//                        pass, no out tail). Same numerics as compute_kernel_lib::matmul_block<Out>'s reload
//                        (copy_tile of the fp32 partials through SrcA, then MVMUL into the fp32 DEST).
//   R = Reentry::Full   : the reload / matmul switch exactly as the helper does it (srca reconfig, copy_init,
//                         copy, srca reconfig, matmul_block_init) but with the raw MVMUL walk and the packer
//                         configured once per last K-block.
//   R = Reentry::Lite   : copy_init / copy as Full; the matmul re-entry restores only what the copy clobbered.
//   R = Reentry::Direct : RAW LLK. The copy never reprograms the unpack / math MOPs or the matmul address
//                         modifiers: the unpacker issues the four face UNPACRs itself and the math thread issues
//                         the ELWADD datacopy itself on the one address modifier the raw walk leaves free
//                         (ADDR_MOD_5). Only the SrcA format is switched. See the head of reload_subblock_direct.
//
// RAW-LLK justification for the candidate (bypasses compute_kernel_lib::matmul_block<..., LastBlockTarget::Out>):
// the helper re-loads the partials per subblock through copy_init + matmul_block_init (both thread MOPs, the math
// replay buffer and every address modifier rewritten, twice per subblock) and writes the DEST offset per tile;
// no helper exposes "reload into DEST without leaving matmul mode".

#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/kernel_lib/sfpu_activation_helpers.hpp"

namespace fw {

template <uint32_t rt, uint32_t ct>
struct Walk {
    static constexpr bool reuse_a = ct >= rt;
    static constexpr uint32_t t_dim = reuse_a ? rt : ct;
    static constexpr uint32_t rut_dim = reuse_a ? ct : rt;
    static constexpr bool contiguous = reuse_a || ct == 1;
};

#ifdef TRISC_MATH
constexpr uint32_t mm_phases = to_underlying(MATH_FIDELITY) == 0 ? 1 : to_underlying(MATH_FIDELITY);
constexpr uint8_t AM_ADVANCE = ADDR_MOD_3;
constexpr uint8_t AM_RESET = ADDR_MOD_6;
constexpr uint8_t AM_PHASE = ADDR_MOD_7;
constexpr uint8_t AM_COPY = ADDR_MOD_5;  // Reentry::Direct's ELWADD datacopy (unused by the raw walk)

ALWI void set_addrmods() {
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 64, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(AM_ADVANCE);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 1, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(AM_RESET);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 1, .clr = 0},
    }
        .set(AM_PHASE);
}

ALWI void set_copy_addrmod() {
    // the datacopy's ADDR_MOD_2 (eltwise_unary_configure_addrmod, A2D): srca += 8, dest += 8 per 8-row ELWADD
    addr_mod_t{
        .srca = {.incr = 8},
        .srcb = {.incr = 0},
        .dest = {.incr = 8},
    }
        .set(AM_COPY);
}

static bool pass_throttled = false;

template <uint32_t rt, uint32_t ct, bool transpose_in1 = false>
ALWI void pass_begin(uint32_t in0_cb, uint32_t in1_cb) {
    const bool thr = (*throttle_ptr % 2) != 0;
    if (!thr && throttled_mop_status != 0) {
        llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(in0_cb, in1_cb, transpose_in1 ? 1 : 0, ct, rt);
        throttled_mop_status = 0;
        set_addrmods();
        set_copy_addrmod();
    }
    pass_throttled = thr;
    if (!thr) {
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    }
}

template <uint32_t rt, uint32_t ct, bool transpose_in1 = false>
ALWI void math_call(uint32_t in0_cb, uint32_t in1_cb) {
    using W = Walk<rt, ct>;
    if (pass_throttled) {
        matmul_block_math_dynamic_throttle(in0_cb, in1_cb, 0, transpose_in1 ? 1 : 0, ct, rt);
        return;
    }
    constexpr uint32_t clr_tile = W::reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B;
    constexpr uint32_t clr_row = W::reuse_a ? p_setrwc::CLR_B : p_setrwc::CLR_A;
#pragma GCC unroll 8
    for (uint32_t t = 0; t < W::t_dim; ++t) {
#pragma GCC unroll 8
        for (uint32_t u = 0; u < W::rut_dim; ++u) {
            for (uint32_t p = 0; p + 1 < mm_phases; ++p) {
                lltt::replay(ckernel::math::replay_buf_offset, 15);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, AM_PHASE, 0);
            }
            lltt::replay(ckernel::math::replay_buf_offset, 15);
            if (u + 1 == W::rut_dim && t + 1 == W::t_dim) {
                TTI_MVMUL(clr_tile, 0, AM_RESET, 0);
            } else {
                TTI_MVMUL(clr_tile, 0, AM_ADVANCE, 0);
            }
        }
        if (t + 1 == W::t_dim) {
            TTI_SETRWC(clr_row, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
        } else {
            TTI_SETRWC(clr_row, 0, 0, 0, 0, 0);
        }
    }
}
#endif

// Identity copy (the op's kw::copy_tiles, NoneActivation).
template <uint32_t batch>
ALWI void copy_tiles(uint32_t partials_cb, uint32_t out_cb, uint32_t src0, uint32_t dst0, uint32_t ntiles) {
    for (uint32_t t = 0; t < ntiles; t += batch) {
        const uint32_t n = ntiles - t < batch ? ntiles - t : batch;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(partials_cb, src0 + t + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, out_cb, dst0 + t + i);
        }
        tile_regs_release();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Baseline: the op's raw walk (kw::matmul_accumulate_interm), uniform K deliveries.
template <
    uint32_t sb_h,
    uint32_t sb_w,
    uint32_t in0_num_subblocks,
    uint32_t in1_num_subblocks,
    uint32_t block_k,
    uint32_t num_k_blocks,
    uint32_t last_block_k,
    bool stream_out = false,
    bool transpose_in1 = false>
ALWI void walk_kw(uint32_t in0_cb, uint32_t in1_cb, uint32_t partials_cb, uint32_t out_cb = 0) {
    constexpr uint32_t block_m = in0_num_subblocks * sb_h;
    constexpr uint32_t block_n = in1_num_subblocks * sb_w;
    constexpr uint32_t block_tiles = block_m * block_n;
    constexpr uint32_t rg_tiles = sb_h * block_n;
    constexpr uint32_t in0_block_tiles = block_m * block_k;
    constexpr uint32_t in1_block_tiles = block_k * block_n;
    constexpr uint32_t copy_batch = sb_h * sb_w;
    static_assert(Walk<sb_h, sb_w>::contiguous);

    reconfig_data_format(in1_cb, in0_cb);
    PACK((pack_reconfig_data_format(partials_cb)));
    matmul_block_init(in0_cb, in1_cb, transpose_in1 ? 1 : 0, sb_w, sb_h, block_k);
    MATH((set_addrmods()));
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_reserve_back(partials_cb, block_tiles);

    for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
        const uint32_t inner = kb + 1 == num_k_blocks ? last_block_k : block_k;
        const bool last_kb = kb == num_k_blocks - 1;
        cb_wait_front(in0_cb, in0_block_tiles);
        cb_wait_front(in1_cb, in1_block_tiles);
        if (kb == 1) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        for (uint32_t m = 0; m < in0_num_subblocks; ++m) {
            for (uint32_t n = 0; n < in1_num_subblocks; ++n) {
                tile_regs_acquire();
                MATH((pass_begin<sb_h, sb_w, transpose_in1>(in0_cb, in1_cb)));
                uint32_t in0_index = m * sb_h * block_k;
                uint32_t in1_index = n * sb_w;
                for (uint32_t k = 0; k < inner; ++k) {
                    UNPACK((llk_unpack_AB_matmul(in0_cb, in1_cb, in0_index, in1_index, sb_w, sb_h, block_k)));
                    MATH((math_call<sb_h, sb_w, transpose_in1>(in0_cb, in1_cb)));
                    in0_index++;
                    in1_index += block_n;
                }
                tile_regs_commit();
                tile_regs_wait();
                const uint32_t pushed = (stream_out && last_kb) ? m * rg_tiles : 0;
                const uint32_t col_base = m * rg_tiles + n * sb_w - pushed;
                for (uint32_t r = 0; r < sb_h; ++r) {
                    for (uint32_t c = 0; c < sb_w; ++c) {
                        pack_tile<true>(r * sb_w + c, partials_cb, col_base + r * block_n + c);
                    }
                }
                tile_regs_release();
            }
            if constexpr (stream_out) {
                if (last_kb) {
                    cb_push_back(partials_cb, rg_tiles);
                    if (m > 0) {
                        cb_wait_front(partials_cb, rg_tiles);
                        reconfig_data_format_srca(in1_cb, partials_cb);
                        copy_init(partials_cb);
                        PACK((pack_reconfig_data_format(out_cb)));
                        PACK((llk_pack_reconfig_l1_acc(0)));
                        cb_reserve_back(out_cb, rg_tiles);
                        copy_tiles<copy_batch>(partials_cb, out_cb, 0, 0, rg_tiles);
                        cb_push_back(out_cb, rg_tiles);
                        cb_pop_front(partials_cb, rg_tiles);
                        reconfig_data_format_srca(partials_cb, in1_cb);
                        PACK((pack_reconfig_data_format(partials_cb)));
                        PACK((llk_pack_reconfig_l1_acc(1)));
                        matmul_block_init(in0_cb, in1_cb, transpose_in1 ? 1 : 0, sb_w, sb_h, block_k);
                        MATH((set_addrmods()));
                    }
                }
            }
        }
        cb_pop_front(in0_cb, in0_block_tiles);
        cb_pop_front(in1_cb, in1_block_tiles);
    }
    if constexpr (stream_out) {
        cb_wait_front(partials_cb, rg_tiles);
        reconfig_data_format_srca(in1_cb, partials_cb);
        copy_init(partials_cb);
        PACK((pack_reconfig_data_format(out_cb)));
        PACK((llk_pack_reconfig_l1_acc(0)));
        cb_reserve_back(out_cb, rg_tiles);
        copy_tiles<copy_batch>(partials_cb, out_cb, 0, 0, rg_tiles);
        cb_push_back(out_cb, rg_tiles);
        cb_pop_front(partials_cb, rg_tiles);
    } else {
        cb_push_back(partials_cb, block_tiles);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Candidate: reload the partials into DEST on the last K-block.
enum class Reentry : uint32_t { Full = 0, Lite = 1, Direct = 2, DirectTile = 3 };

#ifdef TRISC_UNPACK
// Reentry::Direct, unpack side: one fp32 partials tile -> SrcA (4 face UNPACRs, SrcB zero + dvalid per face), the
// copy_tile unpack (_llk_unpack_A_ with the A2D MOP) without programming the MOP. The x_end is one face here
// (the matmul unpacks a whole tile per UNPACR): set around the copy.
ALWI void unpack_partials_tile_direct(uint32_t address) {
    volatile uint32_t* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    if (0 == unp_cfg_context) {
        cfg[THCON_SEC0_REG3_Base_address_ADDR32] = address;
    } else {
        cfg[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = address;
    }
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
#pragma GCC unroll 4
    for (uint32_t f = 0; f < 4; ++f) {
        TTI_UNPACR(SrcA, 0b1, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_UNPACR_NOP(
            SrcB, 0, 0, p_unpacr_nop::SET_DVALID, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
    }
    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0101);  // ch0_z = ch1_z = 0 (the MOP's per-tile z reset)
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}

// Reentry::DirectTile, unpack side: the whole tile in ONE UNPACR (the matmul's own x_end = 1023 is kept: a SrcA bank
// holds the tile's four faces, exactly as the matmul unpacks a B tile), one SrcB zero + dvalid per tile.
ALWI void unpack_partials_tile_whole(uint32_t address) {
    volatile uint32_t* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    if (0 == unp_cfg_context) {
        cfg[THCON_SEC0_REG3_Base_address_ADDR32] = address;
    } else {
        cfg[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = address;
    }
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    TTI_UNPACR(SrcA, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TTI_UNPACR_NOP(
        SrcB, 0, 0, p_unpacr_nop::SET_DVALID, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#endif

#ifdef TRISC_MATH
// Reentry::DirectTile, math side: the whole 64-row SrcA bank -> DEST in eight 8-row ELWADDs, one bank release.
ALWI void datacopy_tile_whole() {
#pragma GCC unroll 8
    for (uint32_t r = 0; r < 8; ++r) {
        TTI_ELWADD(0, 0, p_elwise::SRCB_NO_BCAST, AM_COPY, 0);
    }
    TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB);
}

// Reentry::Direct, math side: one tile SrcA -> DEST (ELWADD SrcA + zero SrcB, the fp32-DEST A2D datacopy) on
// AM_COPY, DEST rows continuing from the current counter.
ALWI void datacopy_tile_direct() {
#pragma GCC unroll 4
    for (uint32_t f = 0; f < 4; ++f) {
        TTI_ELWADD(0, 0, p_elwise::SRCB_NO_BCAST, AM_COPY, 0);
        TTI_ELWADD(0, 0, p_elwise::SRCB_NO_BCAST, AM_COPY, 0);
        TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB);
    }
}
#endif

template <uint32_t sb_h, uint32_t sb_w, uint32_t block_n, Reentry R, bool transpose_in1, uint32_t block_k>
ALWI void reload_subblock(uint32_t in0_cb, uint32_t in1_cb, uint32_t partials_cb, uint32_t col0) {
    if constexpr (R == Reentry::Direct) {
        reconfig_data_format_srca(in1_cb, partials_cb);  // (stalls the unpacker: the cfg writes below are safe)
        if constexpr (transpose_in1) {
            // transpose_b: the matmul init armed the SrcA unpacker's in-face transpose (haloize) for in1 --
            // the partials must not be transposed
            UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0)));
        }
        UNPACK((config_unpacker_x_end<p_setadc::UNP_A>(FACE_R_DIM)));
#ifdef TRISC_UNPACK
        {
            const uint32_t op = get_operand_id(partials_cb);
            const uint32_t base = get_local_cb_interface(op).fifo_rd_ptr - 1;
            const uint32_t tsz = get_local_cb_interface(op).fifo_page_size;
            for (uint32_t r = 0; r < sb_h; ++r) {
                for (uint32_t c = 0; c < sb_w; ++c) {
                    unpack_partials_tile_direct(base + (col0 + r * block_n + c) * tsz);
                }
            }
        }
#endif
#ifdef TRISC_MATH
        set_copy_addrmod();  // a throttled pass's stock init owns ADDR_MOD_5 in between
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
        for (uint32_t t = 0; t < sb_h * sb_w; ++t) {
            datacopy_tile_direct();
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F);  // counters back to the tile base
#endif
        reconfig_data_format_srca(partials_cb, in1_cb);
        if constexpr (transpose_in1) {
            UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(1)));
        }
        UNPACK((TT_SETADCXX(p_setadc::UNP_A, 4 * FACE_R_DIM * FACE_C_DIM - 1, 0x0)));
    } else if constexpr (R == Reentry::DirectTile) {
        reconfig_data_format_srca(in1_cb, partials_cb);
#ifdef TRISC_UNPACK
        {
            const uint32_t op = get_operand_id(partials_cb);
            const uint32_t base = get_local_cb_interface(op).fifo_rd_ptr - 1;
            const uint32_t tsz = get_local_cb_interface(op).fifo_page_size;
            for (uint32_t r = 0; r < sb_h; ++r) {
                for (uint32_t c = 0; c < sb_w; ++c) {
                    unpack_partials_tile_whole(base + (col0 + r * block_n + c) * tsz);
                }
            }
        }
#endif
        MATH((math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0)));
#ifdef TRISC_MATH
        for (uint32_t t = 0; t < sb_h * sb_w; ++t) {
            datacopy_tile_whole();
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
#endif
        reconfig_data_format_srca(partials_cb, in1_cb);
    } else {
        reconfig_data_format_srca(in1_cb, partials_cb);
        copy_init(partials_cb);
        for (uint32_t r = 0; r < sb_h; ++r) {
            for (uint32_t c = 0; c < sb_w; ++c) {
                copy_tile(partials_cb, col0 + r * block_n + c, r * sb_w + c);
            }
        }
        reconfig_data_format_srca(partials_cb, in1_cb);
        if constexpr (R == Reentry::Full) {
            matmul_block_init(in0_cb, in1_cb, transpose_in1 ? 1 : 0, sb_w, sb_h, block_k);
            MATH((set_addrmods()));
        } else {
            // Lite: unpack MOP / x_end restored by the unpack half of the init; math restores only the address
            // modifiers the datacopy init overwrote (the MVMUL replay buffer is untouched by it).
            UNPACK((llk_unpack_AB_matmul_init(in0_cb, in1_cb, transpose_in1 ? 1 : 0, sb_w, sb_h, block_k)));
            MATH((matmul_configure_addrmod<MATH_FIDELITY, MM_THROTTLE, false>(
                transpose_in1, TILE_R_DIM, TILE_C_DIM, TILE_R_DIM, TILE_C_DIM, false, sb_w, sb_h)));
            MATH((set_addrmods()));
        }
    }
}

template <
    uint32_t sb_h,
    uint32_t sb_w,
    uint32_t in0_num_subblocks,
    uint32_t in1_num_subblocks,
    uint32_t block_k,
    uint32_t num_k_blocks,
    uint32_t last_block_k,
    Reentry R,
    bool prefetch = false,
    bool transpose_in1 = false,
    typename Activation = compute_kernel_lib::NoneActivation,
    bool out_relu = false>
ALWI void walk_reload(uint32_t in0_cb, uint32_t in1_cb, uint32_t partials_cb, uint32_t out_cb) {
    constexpr uint32_t block_m = in0_num_subblocks * sb_h;
    constexpr uint32_t block_n = in1_num_subblocks * sb_w;
    constexpr uint32_t block_tiles = block_m * block_n;
    constexpr uint32_t rg_tiles = sb_h * block_n;
    constexpr uint32_t in0_block_tiles = block_m * block_k;
    constexpr uint32_t in1_block_tiles = block_k * block_n;
    static_assert(Walk<sb_h, sb_w>::contiguous);
    static_assert(num_k_blocks >= 2);

    reconfig_data_format(in1_cb, in0_cb);
    PACK((pack_reconfig_data_format(partials_cb)));
    matmul_block_init(in0_cb, in1_cb, transpose_in1 ? 1 : 0, sb_w, sb_h, block_k);
    MATH((set_addrmods()));
    if constexpr (R == Reentry::Direct || R == Reentry::DirectTile) {
        MATH((set_copy_addrmod()));
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_reserve_back(partials_cb, block_tiles);

    for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
        const uint32_t inner = kb + 1 == num_k_blocks ? last_block_k : block_k;
        const bool last_kb = kb == num_k_blocks - 1;
        const bool spill_last = kb + 2 == num_k_blocks;  // the partials' final spill: pushed per row group
        // prefetch: the first subblock's partials reload needs only the partials (pushed at K-block n-2), so it
        // runs BEFORE the wait on the last K-block's operands -- on a data-movement-bound walk, while the last
        // delivery is still in flight.
        const bool pf = prefetch && last_kb;
        if (pf) {
            PACK((pack_reconfig_data_format(out_cb)));
            PACK((llk_pack_reconfig_l1_acc(0)));
            if constexpr (out_relu) {
                pack_relu_config(ReluConfig::zero());  // the last K-block's packs are the final packs
            }
            cb_wait_front(partials_cb, rg_tiles);
            cb_reserve_back(out_cb, rg_tiles);
            tile_regs_acquire();
            reload_subblock<sb_h, sb_w, block_n, R, transpose_in1, block_k>(in0_cb, in1_cb, partials_cb, 0);
        }
        cb_wait_front(in0_cb, in0_block_tiles);
        cb_wait_front(in1_cb, in1_block_tiles);
        if (kb == 1 && !last_kb) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        if (last_kb && !pf) {
            PACK((pack_reconfig_data_format(out_cb)));
            PACK((llk_pack_reconfig_l1_acc(0)));
            if constexpr (out_relu) {
                pack_relu_config(ReluConfig::zero());
            }
        }
        for (uint32_t m = 0; m < in0_num_subblocks; ++m) {
            if (last_kb && !(pf && m == 0)) {
                cb_wait_front(partials_cb, rg_tiles);
                cb_reserve_back(out_cb, rg_tiles);
            }
            for (uint32_t n = 0; n < in1_num_subblocks; ++n) {
                if (!(pf && m == 0 && n == 0)) {
                    tile_regs_acquire();
                    if (last_kb) {
                        reload_subblock<sb_h, sb_w, block_n, R, transpose_in1, block_k>(
                            in0_cb, in1_cb, partials_cb, n * sb_w);
                    }
                }
                MATH((pass_begin<sb_h, sb_w, transpose_in1>(in0_cb, in1_cb)));
                uint32_t in0_index = m * sb_h * block_k;
                uint32_t in1_index = n * sb_w;
                for (uint32_t k = 0; k < inner; ++k) {
                    UNPACK((llk_unpack_AB_matmul(in0_cb, in1_cb, in0_index, in1_index, sb_w, sb_h, block_k)));
                    MATH((math_call<sb_h, sb_w, transpose_in1>(in0_cb, in1_cb)));
                    in0_index++;
                    in1_index += block_n;
                }
                tile_regs_commit();
                if constexpr (Activation::activation != KernelActivation::NONE) {
                    if (last_kb) {  // the final pack: packer-thread SFPU activation (as matmul_block's Out walk)
                        compute_kernel_lib::apply_activation_from_pack<
                            Activation::activation,
                            Activation::param0,
                            Activation::param1,
                            Activation::param2>(sb_h * sb_w);
                    } else {
                        tile_regs_wait();
                    }
                } else {
                    tile_regs_wait();
                }
                if (last_kb) {
                    for (uint32_t r = 0; r < sb_h; ++r) {
                        for (uint32_t c = 0; c < sb_w; ++c) {
                            pack_tile<true>(r * sb_w + c, out_cb, n * sb_w + r * block_n + c);
                        }
                    }
                } else {
                    const uint32_t pushed = spill_last ? m * rg_tiles : 0;
                    const uint32_t col_base = m * rg_tiles + n * sb_w - pushed;
                    for (uint32_t r = 0; r < sb_h; ++r) {
                        for (uint32_t c = 0; c < sb_w; ++c) {
                            pack_tile<true>(r * sb_w + c, partials_cb, col_base + r * block_n + c);
                        }
                    }
                }
                tile_regs_release();
            }
            if (spill_last) {
                cb_push_back(partials_cb, rg_tiles);
            }
            if (last_kb) {
                cb_pop_front(partials_cb, rg_tiles);
                cb_push_back(out_cb, rg_tiles);
            }
        }
        cb_pop_front(in0_cb, in0_block_tiles);
        cb_pop_front(in1_cb, in1_block_tiles);
    }
    if constexpr (out_relu) {
        pack_relu_config(ReluConfig::none());  // the next block's partial spills follow
    }
}

}  // namespace fw
