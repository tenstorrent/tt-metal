// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Perf 1 graduation from perf_experiments/matmul_kwalk_efficiency (focus whole op 466.3 -> 441.5 us, bit-identical);
// tournament 2 extension from perf_experiments/t2_raw_kwalk_hxw (sb_h x sb_w subblocks).
// kw::matmul_accumulate_interm -- the K-walk of gen_dit_minimal_matmul_addcmul_fused's matmul_accumulate_block for the
// (TileRowMajor, packer_l1_acc, LastBlockTarget::Interm) configuration, i.e. what
// compute_kernel_lib::matmul_block<false, true, Interm, TileRowMajor, Short, WaitAndPop, WaitAndPop, ...,
// caller_owns_pack_target> computes, with two mechanism changes. Bit-identical result (every subblock shape).
//
// RAW-LLK justification (bypasses compute_kernel_lib::matmul_block; capability, not ergonomics):
//  1. DEST advance by address modifier. The stock math call (_llk_math_matmul_, used by every
//     matmul_block flavour incl. matmul_block_no_mop) writes the DEST offset register (TT_SETC16 via
//     math::set_dst_write_addr) before EVERY output tile's MVMUL sequence; each such write costs ~1 FPU
//     cycle on Blackhole (measured: 16 + ~1.3 cyc per LoFi tile-K). Here the offset is written once per
//     subblock pass; the last MVMUL of each tile carries an address modifier that moves the DEST counter's
//     carry register to the next tile (cr += 64 rows) -- the last tile of the subblock clears it. The first 15
//     MVMULs of each fidelity phase are the stock replay buffer written by llk_math_matmul_init. The stock tile
//     order is kept: sb_w >= sb_h walks rows (SrcB = A row tile reused across the row, SrcA cleared per tile,
//     SrcB at each row end), sb_w == 1 walks the one column (SrcA = B tile reused down it, SrcB cleared per
//     tile). No helper or LLK API exposes a multi-tile matmul without the per-tile SETC16.
//     Measured (t2_raw_kwalk_hxw, isolated K-walk, 110 cores, no NoC): 16x5 block, 4 x 1, HiFi2, bf16 x bfp8,
//     fp32 DEST 35.63 -> 33.06 cycles per tile-K (-7.2%); 3 x 1 HiFi2 bf16 -8.5%; 2 x 2 LoFi bfp4 -7.7%;
//     2 x 4 / 8 x 1 16-bit DEST -9.3% / -8.4%; HiFi4 4 x 1 bf16 -4.9%; 1 x 4 LoFi bfp4 (Perf 1) unchanged.
//  2. One reserve / one push of the partials block (the helper's caller_owns_pack_target protocol):
//     no per-row-group reserve/push and no per-K-block drain wait/pop on the UNPACK thread (which made
//     the unpacker wait for the packer to finish each K-block before unpacking the next).
//  The packer data format / L1-acc state is also set once (K-block 0 / 1) instead of per subblock.
//
// Dynamic throttle: the firmware flag is read once per subblock pass (stock reads it per call); a
// throttled pass runs the stock throttled call and the custom state is re-armed on the way back.
// Address modifiers used: ADDR_MOD_3, ADDR_MOD_6, ADDR_MOD_7 (math thread), re-armed by the init.
// Contract: full 32x32 tiles, no transpose, 1 <= sb_h * sb_w <= DEST half, sb_w >= sb_h or sb_w == 1 (a
// multi-column column walk, sb_h > sb_w > 1 -- 16-bit DEST only -- is not expressed: the caller keeps the helper).

#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/perf_experiments/kwalk_pass_overhead/op_copy/kernels/gen_dit_minimal_matmul_addcmul_fused_kschedule.hpp"

namespace kw {

template <uint32_t rt, uint32_t ct>
struct Walk {
    static constexpr bool reuse_a = ct >= rt;
    static constexpr uint32_t t_dim = reuse_a ? rt : ct;
    static constexpr uint32_t rut_dim = reuse_a ? ct : rt;
    // DEST tile index r * ct + c: consecutive in MVMUL order for a row walk and a one-column walk. A multi-column
    // column walk (sb_h > sb_w > 1, 16-bit DEST only) is not expressed (t2_raw_kwalk_hxw: a DEST-stride-sb_w
    // walk with a re-base per column measured incorrect), so kwalk_expressible keeps the helper there.
    static constexpr bool contiguous = reuse_a || ct == 1;
};

#ifdef TRISC_MATH
constexpr uint32_t mm_phases = to_underlying(MATH_FIDELITY) == 0 ? 1 : to_underlying(MATH_FIDELITY);
constexpr uint8_t AM_ADVANCE = ADDR_MOD_3;  // next tile: dest cr += 64, dest = cr
constexpr uint8_t AM_RESET = ADDR_MOD_6;    // last tile of the pass (or of a column): every counter cleared
constexpr uint8_t AM_PHASE = ADDR_MOD_7;    // HiFi phase end: back to the tile base, next phase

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

static bool pass_throttled = false;

template <uint32_t rt, uint32_t ct>
ALWI void pass_begin(uint32_t in0_cb, uint32_t in1_cb, bool first = true) {
    const bool thr = (*throttle_ptr % 2) != 0;
    if (!thr && throttled_mop_status != 0) {  // back from a throttled pass: stock MOP/replay + ours
        llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(in0_cb, in1_cb, 0, ct, rt);
        throttled_mop_status = 0;
        set_addrmods();
    }
    pass_throttled = thr;
#ifdef KWP_NO_DSTADDR
    // the commit's dest_section_flip already left DEST_TARGET_REG_CFG_MATH_Offset = this half's base (tile 0)
    if (!thr && first) {
#else
    if (!thr) {
#endif
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    }
}

#ifdef KWP_COMMIT
// tile_regs_commit with the two drains merged (KWP_COMMIT 1) / no drain (KWPX attribution 2, racy)
ALWI void kwp_commit() {
#if KWP_COMMIT == 1
    TTI_STALLWAIT(p_stall::STALL_SYNC | p_stall::STALL_CFG, p_stall::MATH | p_stall::WAIT_SFPU | p_stall::SFPU1);
#endif
    TTI_SEMPOST(semaphore::t6_sem(semaphore::MATH_PACK));
    math_sync_tile_dst_index = 0;
    ckernel::update_dest_offset_id();
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::get_dest_buffer_base());
}
#endif

template <uint32_t rt, uint32_t ct>
ALWI void math_call(uint32_t in0_cb, uint32_t in1_cb) {
    using W = Walk<rt, ct>;
    if (pass_throttled) {
        matmul_block_math_dynamic_throttle(in0_cb, in1_cb, 0, 0, ct, rt);
        return;
    }
    constexpr uint32_t clr_tile = W::reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B;  // streamed operand
    constexpr uint32_t clr_row = W::reuse_a ? p_setrwc::CLR_B : p_setrwc::CLR_A;   // reused operand
#pragma GCC unroll 8
    for (uint32_t t = 0; t < W::t_dim; ++t) {
#pragma GCC unroll 8
        for (uint32_t u = 0; u < W::rut_dim; ++u) {
            for (uint32_t p = 0; p + 1 < mm_phases; ++p) {
                lltt::replay(ckernel::math::replay_buf_offset, 15);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, AM_PHASE, 0);
            }
            lltt::replay(ckernel::math::replay_buf_offset, 15);
#ifdef KWP_FOLD_CLR
            // the reuse row's last MVMUL also releases the reused operand (clr_tile | clr_row); AM_RESET already
            // clears every counter, so the row-end SETRWC is gone
            if (u + 1 == W::rut_dim && t + 1 == W::t_dim) {
                TTI_MVMUL(p_setrwc::CLR_AB, 0, AM_RESET, 0);
            } else if (u + 1 == W::rut_dim) {
                TTI_MVMUL(p_setrwc::CLR_AB, 0, AM_ADVANCE, 0);
            } else {
                TTI_MVMUL(clr_tile, 0, AM_ADVANCE, 0);
            }
#else
            if (u + 1 == W::rut_dim && t + 1 == W::t_dim) {
                TTI_MVMUL(clr_tile, 0, AM_RESET, 0);
            } else {
                TTI_MVMUL(clr_tile, 0, AM_ADVANCE, 0);
            }
#endif
        }
#ifndef KWP_FOLD_CLR
        if (t + 1 == W::t_dim) {
            TTI_SETRWC(clr_row, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
        } else {
            // end of a reuse row: release the reused operand, keep the DEST counter (= the next tile base)
            TTI_SETRWC(clr_row, 0, 0, 0, 0, 0);
        }
#endif
    }
}
#endif

#ifdef TRISC_UNPACK
// kwalk_pass_overhead ATTRIBUTION hooks (perf tooling, wrong results except mode 1):
//  KWPX_UNP_MOP 1 = the stock reuse_a MOP re-programmed here (sanity), 2 = no per-tile base-address bump (NOPs),
//  3 = srcA data-free (UNPACR_NOP zero-src + dvalid, no bump), 4 = 1-instruction replay per context (no bump).
template <uint32_t mode>
ALWI void kwp_unpack_mop_config() {
    constexpr uint32_t len = mode == 4 ? 1 : 6;
    load_replay_buf(0, 2 * len, [] {
        for (uint32_t c = 0; c < 2; ++c) {
            if constexpr (mode == 3) {
                TTI_UNPACR_NOP(
                    SrcA,
                    0,
                    0,
                    p_unpacr_nop::SET_DVALID,
                    0,
                    p_unpacr_nop::WAIT_LIKE_UNPACR,
                    0,
                    0,
                    p_unpacr_nop::UNP_ZEROSRC);
            } else {
                TTI_UNPACR(SrcA, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            }
            if constexpr (mode == 1) {
                if (c == 0) {
                    TTI_RDCFG(p_gpr_unpack::TMP0, THCON_SEC0_REG3_Base_address_ADDR32);
                    TTI_ADDDMAREG(0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP0, p_gpr_unpack::TILE_SIZE_A);
                    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
                    TTI_WRCFG(p_gpr_unpack::TMP0, 0, THCON_SEC0_REG3_Base_address_ADDR32);
                } else {
                    TTI_RDCFG(p_gpr_unpack::TMP0, THCON_SEC0_REG3_Base_cntx1_address_ADDR32);
                    TTI_ADDDMAREG(0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP0, p_gpr_unpack::TILE_SIZE_A);
                    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
                    TTI_WRCFG(p_gpr_unpack::TMP0, 0, THCON_SEC0_REG3_Base_cntx1_address_ADDR32);
                }
                TTI_NOP;
            } else if constexpr (mode != 4) {
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
            }
        }
    });
    ckernel_unpack_template tmp(false, false, lltt::replay_insn(0, len), 0, 0, 0, lltt::replay_insn(len, len), 0, 0);
    tmp.program();
}
#endif

// Mixed-width N subblocks (Perf 1 round 1, perf_experiments/ragged_subblock_88core; gm_ks::NSplit): every 1-row width
// keeps reuse_a (ct >= rt), so the unpack MOP, the 15-MVMUL replay and the walk's address modifiers are
// width-independent: no re-init between widths, only the unpack / math ct_dim. RAW-LLK (extends this file's justified
// walk): the helper's matmul_block requires block_n == in1_num_subblocks * sb_w. Measured: Qwen gate_up
// 512x5120x8704 on 8 x 11 at 2 x 25 144.3 us vs 8 x 10 at 2 x 28 157.8 us; compute-only 17.07 vs 16.98 cycles per
// tile-K (1 x 4 walk).
using gm_ks::NSplit;

// One subblock pass: sb_h x W output tiles over `inner` K steps from (in0_index, in1_index), packed (L1 acc) at
// partials tile pack0 + r * row_stride + c.
template <uint32_t sb_h, uint32_t W, uint32_t row_stride, uint32_t block_n, uint32_t block_k>
ALWI void subblock_pass(
    uint32_t a_cb,
    uint32_t in1_cb,
    uint32_t partials_cb,
    uint32_t inner,
    uint32_t in0_index,
    uint32_t in1_index,
    uint32_t pack0,
    bool first = true) {
    tile_regs_acquire();
    MATH((pass_begin<sb_h, W>(a_cb, in1_cb, first)));
#ifdef KWPX_INNER2X
    for (uint32_t rep = 0; rep < 2; ++rep) {
        if (rep == 1) {
            in0_index -= inner;
            in1_index -= inner * block_n;
        }
#endif
        for (uint32_t k = 0; k < inner; ++k) {
#ifndef SKIP_COMPUTE
            UNPACK((llk_unpack_AB_matmul(a_cb, in1_cb, in0_index, in1_index, W, sb_h, block_k)));
            MATH((math_call<sb_h, W>(a_cb, in1_cb)));
#endif
            in0_index++;
            in1_index += block_n;
        }
#ifdef KWPX_INNER2X
    }
#endif
#ifdef KWP_COMMIT
    MATH((kwp_commit()));
#else
    tile_regs_commit();
#endif
    tile_regs_wait();
#if defined(KWP_PACK_BLOCK) && !defined(KWPX_NO_PACK)
    // one W-tile pack MOP per subblock row (the walk init programmed the packer MOP for W tiles): the row's W
    // partials tiles are consecutive in DEST and in cb_partials, so one MOP walks them with a single closing PACR
    for (uint32_t r = 0; r < sb_h; ++r) {
        pack_tile<true>(r * W, partials_cb, pack0 + r * row_stride);
    }
#elif !defined(KWPX_NO_PACK)
    for (uint32_t r = 0; r < sb_h; ++r) {
        for (uint32_t c = 0; c < W; ++c) {
            pack_tile<true>(r * W + c, partials_cb, pack0 + r * row_stride + c);
        }
    }
#endif
#ifdef KWPX_NO_ZEROACC
    PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
#else
    tile_regs_release();
#endif
}

// Accumulate one (in0_num_subblocks x sb_h) x block_n block over the gm_ks K deliveries into partials_cb (fp32, packer
// L1 acc), tile row-major, row stride block_n. Waits / pops in0 and in1 per K-block; reserves the whole block in
// partials_cb before and pushes it after (it ends fronted there for the epilogue). `ragged`: mixed-width 1-row
// subblocks (NSplit).
// Leaves packer L1 accumulation enabled (caller disables it, as with the helper).
template <
    uint32_t sb_h,
    uint32_t sb_w,
    uint32_t in0_num_subblocks,
    uint32_t in1_num_subblocks,
    uint32_t block_k,
    uint32_t num_k_blocks,
    uint32_t last_block_k,
    bool ragged = false,
    uint32_t block_n_arg = in1_num_subblocks * sb_w>
ALWI void matmul_accumulate_interm(uint32_t in0_cb, uint32_t in1_cb, uint32_t partials_cb) {
    constexpr uint32_t block_m = in0_num_subblocks * sb_h;
    constexpr uint32_t block_n = block_n_arg;
    using NS = NSplit<block_n, in1_num_subblocks, sb_w, ragged>;
    static_assert(!ragged || sb_h == 1, "ragged N subblocks: 1-row subblocks only (every width keeps reuse_a)");
    static_assert(ragged || block_n == in1_num_subblocks * sb_w);
    constexpr uint32_t block_tiles = block_m * block_n;
    constexpr uint32_t rg_tiles = sb_h * block_n;  // one row group
    constexpr uint32_t in0_block_tiles = block_m * block_k;
    constexpr uint32_t in1_block_tiles = block_k * block_n;
    static_assert(Walk<sb_h, sb_w>::contiguous, "multi-column column walk (sb_h > sb_w > 1): use the helper");

    reconfig_data_format(in1_cb, in0_cb);  // SrcA = in1, SrcB = in0
    PACK((pack_reconfig_data_format(partials_cb)));
    matmul_block_init(in0_cb, in1_cb, /*transpose=*/0, sb_w, sb_h, block_k);
    MATH((set_addrmods()));
#ifdef KWPX_UNP_MOP
    UNPACK((kwp_unpack_mop_config<KWPX_UNP_MOP>()));
#endif
    PACK((llk_pack_reconfig_l1_acc(0)));
#ifdef KWP_PACK_BLOCK
    static_assert(!ragged || NS::w_first == NS::w_rest, "KWP_PACK_BLOCK: one pack width per walk");
    PACK((llk_pack_init(partials_cb, NS::w_first)));
#endif
    cb_reserve_back(partials_cb, block_tiles);

    using KS = gm_ks::Sched<block_k, num_k_blocks, last_block_k>;
    for (uint32_t kb = 0; kb < KS::n; ++kb) {
        const uint32_t inner = KS::kv(kb);
        const uint32_t a_stride = gm_ks::compact_a ? inner : block_k;  // A slot row stride (tiles)
        const uint32_t a_cb = in0_cb;
        cb_wait_front(a_cb, in0_block_tiles);
        cb_wait_front(in1_cb, in1_block_tiles);
#ifndef KWPX_PACK_NOACC
        if (kb == 1) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
#endif
        for (uint32_t m = 0; m < in0_num_subblocks; ++m) {
            const uint32_t in0_index = m * sb_h * a_stride;
            for (uint32_t n = 0; n < in1_num_subblocks; ++n) {
                const uint32_t col0 = NS::offset(n);
                if (n < NS::n_first) {
                    subblock_pass<sb_h, NS::w_first, block_n, block_n, block_k>(
                        a_cb,
                        in1_cb,
                        partials_cb,
                        inner,
                        in0_index,
                        col0,
                        m * rg_tiles + col0,
                        kb == 0 && m == 0 && n == 0);
                } else {
                    subblock_pass<sb_h, NS::w_rest, block_n, block_n, block_k>(
                        a_cb,
                        in1_cb,
                        partials_cb,
                        inner,
                        in0_index,
                        col0,
                        m * rg_tiles + col0,
                        kb == 0 && m == 0 && n == 0);
                }
            }
        }
        cb_pop_front(a_cb, in0_block_tiles);
        cb_pop_front(in1_cb, in1_block_tiles);
    }
    cb_push_back(partials_cb, block_tiles);
}

}  // namespace kw
