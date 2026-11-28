// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Perf 1 graduation from perf_experiments/matmul_kwalk_efficiency (focus whole op 466.3 -> 441.5 us, bit-identical);
// tournament 2 extension from perf_experiments/t2_raw_kwalk_hxw (sb_h x sb_w subblocks + streamed epilogue-none copy).
// kw::matmul_accumulate_interm -- the K-walk of g1_linear's matmul_accumulate_block for the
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
//  3. stream_out (epilogue none): the last K-block pushes the partials row group by row group and the identity
//     copy (copy_tile -> pack_tile, the same numerics as the CopyTile -> PackTile chain) moves each fronted row
//     group to the output CB one row group behind the walk, so the output leaves during the last K-block instead
//     of after the walk. The helper has no "accumulate in an L1 partials block, emit per row group on the last
//     K-block" mode (its Out target re-loads the partials into DEST per subblock, with a reconfig + copy init +
//     matmul re-init per subblock). Bit-identical to the walk + the whole-block identity copy.
//     Measured whole op (text-encoder MLP gate 512x5120x16384, bf16 x bfp8, HiFi2): 404.1 -> 379.3 us.
//
// Dynamic throttle: the firmware flag is read once per subblock pass (stock reads it per call); a
// throttled pass runs the stock throttled call and the custom state is re-armed on the way back.
// Address modifiers used: ADDR_MOD_3, ADDR_MOD_6, ADDR_MOD_7 (math thread), re-armed by the init.
// transpose_in1 (Refinement 1, transpose_b): the in1 unpack transpose + the transposed face walk are set by
// matmul_block_init / llk_math_matmul_init (ADDR_MOD_0..2 / 4 and the haloize bit); the replayed MVMUL sequence and the
// last MVMUL's address modifiers here are the same for both (face 3 stays face 3), so the walk is unchanged.
// Contract: full 32x32 tiles, in0 untransposed, 1 <= sb_h * sb_w <= DEST half, sb_w >= sb_h or sb_w == 1 (a
// multi-column column walk, sb_h > sb_w > 1 -- 16-bit DEST only -- is not expressed: the caller keeps the helper).

#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/kernel_lib/sfpu_activation_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/ttnn/operations/g1_linear/perf_experiments/bank_b_forwarder/fork/kernels/g1_linear_kschedule.hpp"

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

template <uint32_t rt, uint32_t ct, bool transpose_in1 = false>
ALWI void pass_begin(uint32_t in0_cb, uint32_t in1_cb) {
    const bool thr = (*throttle_ptr % 2) != 0;
    if (!thr && throttled_mop_status != 0) {  // back from a throttled pass: stock MOP/replay + ours
        llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(in0_cb, in1_cb, transpose_in1 ? 1 : 0, ct, rt);
        throttled_mop_status = 0;
        set_addrmods();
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
            if (u + 1 == W::rut_dim && t + 1 == W::t_dim) {
                TTI_MVMUL(clr_tile, 0, AM_RESET, 0);
            } else {
                TTI_MVMUL(clr_tile, 0, AM_ADVANCE, 0);
            }
        }
        if (t + 1 == W::t_dim) {
            TTI_SETRWC(clr_row, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
        } else {
            // end of a reuse row: release the reused operand, keep the DEST counter (= the next tile base)
            TTI_SETRWC(clr_row, 0, 0, 0, 0, 0);
        }
    }
}
#endif

// One K-block's work under the cmp_kb_tail zone when `zoned` (see matmul_accumulate_interm).
template <typename Fn>
ALWI void kb_work(bool zoned, Fn&& fn) {
    if (zoned) {
        MaybeDeviceZoneScope("cmp_kb_tail");
        fn();
    } else {
        fn();
    }
}

struct DefaultIn0 {
    ALWI uint32_t operator()(uint32_t /*kb*/, uint32_t in0_cb) const { return in0_cb; }
};
struct NoPostKBlock {
    ALWI void operator()(uint32_t, uint32_t, bool) const {}
};

// Identity copy of `ntiles` fronted partials tiles (from the read pointer + src0) into out_cb (reserved by the
// caller, at offsets dst0..), DEST-half-sized batches. Leaves unpack / math in copy mode and the packer on
// out_cb's format with L1 accumulation off.
// Activation (Refinement 2): a packer-thread SFPU activation (silu / gelu) on the copied tiles --
// compute_kernel_lib::apply_activation_from_pack replaces tile_regs_wait, exactly as matmul_block's Activation slot
// does on its last-K-block pack. This copy IS the accumulated block's final pack, so the activation never sees a
// partial. NoneActivation: the plain identity copy (bit-identical to before).
template <uint32_t batch, typename Activation = compute_kernel_lib::NoneActivation>
ALWI void copy_tiles(uint32_t partials_cb, uint32_t out_cb, uint32_t src0, uint32_t dst0, uint32_t ntiles) {
    for (uint32_t t = 0; t < ntiles; t += batch) {
        const uint32_t n = ntiles - t < batch ? ntiles - t : batch;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(partials_cb, src0 + t + i, i);
        }
        tile_regs_commit();
        if constexpr (Activation::activation != KernelActivation::NONE) {
            compute_kernel_lib::apply_activation_from_pack<
                Activation::activation,
                Activation::param0,
                Activation::param1,
                Activation::param2>(n);
        } else {
            tile_regs_wait();
        }
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, out_cb, dst0 + t + i);
        }
        tile_regs_release();
    }
}

// Accumulate one (in0_num_subblocks x sb_h) x (in1_num_subblocks x sb_w) block over the gm_ks K deliveries into
// partials_cb (fp32, packer L1 acc), tile row-major, row stride block_n. Waits / pops in0 and in1 per K-block;
// reserves the whole block in partials_cb before. stream_out == false: pushes it after (it ends fronted there
// for the epilogue). stream_out == true (epilogue none): see the head comment (3.); out_cb receives the
// block row group by row group (reserve / push per row group) and partials_cb ends empty.
// stream_out's copy carries the bias-free activation (Refinement 2): `Activation` (silu / gelu, packer SFPU) and
// `out_relu` (PACK_RELU armed around each row group's copy only, disarmed before the walk's next partial pack).
// Leaves packer L1 accumulation enabled (caller disables it, as with the helper).
template <
    uint32_t sb_h,
    uint32_t sb_w,
    uint32_t in0_num_subblocks,
    uint32_t in1_num_subblocks,
    uint32_t block_k,
    uint32_t num_k_blocks,
    uint32_t last_block_k,
    bool stream_out = false,
    bool transpose_in1 = false,
    typename Activation = compute_kernel_lib::NoneActivation,
    bool out_relu = false,
    typename In0SourceFn = DefaultIn0,
    typename PostKBlockFn = NoPostKBlock>
ALWI void matmul_accumulate_interm(
    uint32_t in0_cb,
    uint32_t in1_cb,
    uint32_t partials_cb,
    uint32_t out_cb = 0,
    In0SourceFn in0_source = {},
    PostKBlockFn post_k_block = {}) {
    constexpr uint32_t block_m = in0_num_subblocks * sb_h;
    constexpr uint32_t block_n = in1_num_subblocks * sb_w;
    constexpr uint32_t block_tiles = block_m * block_n;
    constexpr uint32_t rg_tiles = sb_h * block_n;  // one row group
    constexpr uint32_t in0_block_tiles = block_m * block_k;
    constexpr uint32_t in1_block_tiles = block_k * block_n;
    constexpr uint32_t copy_batch = sb_h * sb_w;  // the walk's own DEST-half budget
    static_assert(Walk<sb_h, sb_w>::contiguous, "multi-column column walk (sb_h > sb_w > 1): use the helper");
    static_assert(
        stream_out || (Activation::activation == KernelActivation::NONE && !out_relu),
        "the Interm walk leaves the block to the epilogue: the activation lives there");

    reconfig_data_format(in1_cb, in0_cb);  // SrcA = in1, SrcB = in0
    PACK((pack_reconfig_data_format(partials_cb)));
    matmul_block_init(in0_cb, in1_cb, /*transpose=*/transpose_in1 ? 1 : 0, sb_w, sb_h, block_k);
    MATH((set_addrmods()));
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_reserve_back(partials_cb, block_tiles);

    using KS = gm_ks::Sched<block_k, num_k_blocks, last_block_k>;
    for (uint32_t kb = 0; kb < KS::n; ++kb) {
        const uint32_t inner = KS::kv(kb);
        const uint32_t a_stride = gm_ks::compact_a ? inner : block_k;  // A slot row stride (tiles)
        const uint32_t a_cb = in0_source(kb, in0_cb);
        const bool last_kb = kb == KS::n - 1;
        // PERMANENT zones (free with the profiler off), on the last two deliveries only (bounded marker burn on
        // deep-K walks): cmp_wait_tail = the operand wait alone (A round / B K-block landing; on the math / pack
        // threads it is the unpacker's handoff, not a CB wait); cmp_kb_tail = that K-block's work.
        const bool tail_zone = kb + 2 >= KS::n;
        if (tail_zone) {
            MaybeDeviceZoneScope("cmp_wait_tail");
            cb_wait_front(a_cb, in0_block_tiles);
            cb_wait_front(in1_cb, in1_block_tiles);
        } else {
            cb_wait_front(a_cb, in0_block_tiles);
            cb_wait_front(in1_cb, in1_block_tiles);
        }
        kb_work(tail_zone, [&]() {
            if (kb == 1) {
                PACK((llk_pack_reconfig_l1_acc(1)));
            }
            for (uint32_t m = 0; m < in0_num_subblocks; ++m) {
                for (uint32_t n = 0; n < in1_num_subblocks; ++n) {
                    tile_regs_acquire();
                    MATH((pass_begin<sb_h, sb_w, transpose_in1>(in0_cb, in1_cb)));
                    uint32_t in0_index = m * sb_h * a_stride;
                    uint32_t in1_index = n * sb_w;
                    for (uint32_t k = 0; k < inner; ++k) {
#ifndef SKIP_COMPUTE
                        UNPACK((llk_unpack_AB_matmul(a_cb, in1_cb, in0_index, in1_index, sb_w, sb_h, block_k)));
                        MATH((math_call<sb_h, sb_w, transpose_in1>(in0_cb, in1_cb)));
#endif
                        in0_index++;
                        in1_index += block_n;
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    // stream_out pushes row groups on the last K-block: offsets are relative to the moving write ptr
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
                        if (m > 0) {  // copy the previous row group, one behind the walk
                            cb_wait_front(partials_cb, rg_tiles);
                            reconfig_data_format_srca(in1_cb, partials_cb);
                            copy_init(partials_cb);
                            PACK((pack_reconfig_data_format(out_cb)));
                            PACK((llk_pack_reconfig_l1_acc(0)));
                            cb_reserve_back(out_cb, rg_tiles);
                            if constexpr (out_relu) {
                                pack_relu_config(ReluConfig::zero());
                            }
                            copy_tiles<copy_batch, Activation>(partials_cb, out_cb, 0, 0, rg_tiles);
                            if constexpr (out_relu) {
                                pack_relu_config(ReluConfig::none());  // the walk's partial packs follow
                            }
                            cb_push_back(out_cb, rg_tiles);
                            cb_pop_front(partials_cb, rg_tiles);
                            // back to the walk
                            reconfig_data_format_srca(partials_cb, in1_cb);
                            PACK((pack_reconfig_data_format(partials_cb)));
                            PACK((llk_pack_reconfig_l1_acc(1)));
                            matmul_block_init(in0_cb, in1_cb, /*transpose=*/transpose_in1 ? 1 : 0, sb_w, sb_h, block_k);
                            MATH((set_addrmods()));
                        }
                    }
                }
            }
        });
        cb_pop_front(a_cb, in0_block_tiles);
        cb_pop_front(in1_cb, in1_block_tiles);
        post_k_block(kb, KS::n, last_kb);
    }
    if constexpr (stream_out) {
        // the last row group: the only serialized part of the streamed copy (the others ride the last K-block).
        // PERMANENT zone (free with the profiler off); one execution per block, as the old per-block cmp_epilogue.
        // OCCUPANCY: includes the wait on the packer's last row group and the reserve on out_cb (writer drain).
        MaybeDeviceZoneScope("cmp_out_tail");
        cb_wait_front(partials_cb, rg_tiles);
        reconfig_data_format_srca(in1_cb, partials_cb);
        copy_init(partials_cb);
        PACK((pack_reconfig_data_format(out_cb)));
        PACK((llk_pack_reconfig_l1_acc(0)));
        cb_reserve_back(out_cb, rg_tiles);
        if constexpr (out_relu) {
            pack_relu_config(ReluConfig::zero());
        }
        copy_tiles<copy_batch, Activation>(partials_cb, out_cb, 0, 0, rg_tiles);
        if constexpr (out_relu) {
            pack_relu_config(ReluConfig::none());  // the next block's partial packs follow
        }
        cb_push_back(out_cb, rg_tiles);
        cb_pop_front(partials_cb, rg_tiles);
    } else {
        cb_push_back(partials_cb, block_tiles);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// perf_experiments/last_kblock_finalize: matmul_reload_out -- the bias-free multi-K-block walk with the finalize
// folded into the last K-block. K deliveries 0..n-2 exactly as matmul_accumulate_interm (packer L1 acc into the
// fp32 partials; the n-2 spill pushes per row group). The last delivery reloads each subblock's partials into DEST
// (the numerics of compute_kernel_lib::matmul_block<Out>'s reload: bit-identical to the helper walk), accumulates
// its MVMULs on top and packs the final tiles straight to out_cb (activation on that pack). The first subblock's
// reload runs BEFORE the wait on the last delivery (it needs only the partials).
// RAW-LLK (bypasses copy_init / copy_tile / matmul_block_init for the reload): the reload never leaves matmul mode --
// the unpacker issues the partials tile's four face UNPACRs itself (the A2D copy MOP is never programmed, the matmul
// unpack MOP / replay stay live), the math thread issues the fp32-DEST datacopy (ELWADD SrcA + zero SrcB) itself on
// ADDR_MOD_5 (unused by the raw MVMUL walk), only the SrcA format is switched. No helper or LLK API reloads DEST
// without reprogramming both threads' MOPs and the matmul address modifiers.
#ifdef TRISC_MATH
constexpr uint8_t AM_COPY = ADDR_MOD_5;
ALWI void set_copy_addrmod() { addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 0}, .dest = {.incr = 8}}.set(AM_COPY); }
ALWI void datacopy_tile_direct() {
#pragma GCC unroll 4
    for (uint32_t f = 0; f < 4; ++f) {
        TTI_ELWADD(0, 0, p_elwise::SRCB_NO_BCAST, AM_COPY, 0);
        TTI_ELWADD(0, 0, p_elwise::SRCB_NO_BCAST, AM_COPY, 0);
        TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB);
    }
}
#endif
#ifdef TRISC_UNPACK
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
    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0101);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#endif

// One subblock's partials (row-major in the fronted row group, first column col0, row stride block_n) -> DEST tiles
// r * sb_w + c. Leaves the walk's matmul state intact (SrcA back on in1's format, x_end back to the whole tile).
template <uint32_t sb_h, uint32_t sb_w, uint32_t block_n, bool transpose_in1>
ALWI void reload_subblock_direct(uint32_t in1_cb, uint32_t partials_cb, uint32_t col0) {
    reconfig_data_format_srca(in1_cb, partials_cb);  // (stalls the unpacker: the cfg writes below are safe)
    if constexpr (transpose_in1) {
        // transpose_b: the matmul init armed the SrcA unpacker's in-face transpose (haloize) for in1 -- not for
        // the partials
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
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
#endif
    reconfig_data_format_srca(partials_cb, in1_cb);
    if constexpr (transpose_in1) {
        UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(1)));
    }
    UNPACK((TT_SETADCXX(p_setadc::UNP_A, 4 * FACE_R_DIM * FACE_C_DIM - 1, 0x0)));
}

template <
    uint32_t sb_h,
    uint32_t sb_w,
    uint32_t in0_num_subblocks,
    uint32_t in1_num_subblocks,
    uint32_t block_k,
    uint32_t num_k_blocks,
    uint32_t last_block_k,
    bool transpose_in1 = false,
    typename Activation = compute_kernel_lib::NoneActivation,
    bool out_relu = false,
    typename In0SourceFn = DefaultIn0,
    typename PostKBlockFn = NoPostKBlock>
ALWI void matmul_reload_out(
    uint32_t in0_cb,
    uint32_t in1_cb,
    uint32_t partials_cb,
    uint32_t out_cb,
    In0SourceFn in0_source = {},
    PostKBlockFn post_k_block = {}) {
    constexpr uint32_t block_m = in0_num_subblocks * sb_h;
    constexpr uint32_t block_n = in1_num_subblocks * sb_w;
    constexpr uint32_t block_tiles = block_m * block_n;
    constexpr uint32_t rg_tiles = sb_h * block_n;
    constexpr uint32_t in0_block_tiles = block_m * block_k;
    constexpr uint32_t in1_block_tiles = block_k * block_n;
    using KS = gm_ks::Sched<block_k, num_k_blocks, last_block_k>;
    static_assert(Walk<sb_h, sb_w>::contiguous, "multi-column column walk (sb_h > sb_w > 1): use the helper");
    static_assert(KS::n >= 2, "one delivery: no partials");
    static_assert(!gm_ks::compact_a, "A compaction is the bias walk's");

    reconfig_data_format(in1_cb, in0_cb);
    PACK((pack_reconfig_data_format(partials_cb)));
    matmul_block_init(in0_cb, in1_cb, /*transpose=*/transpose_in1 ? 1 : 0, sb_w, sb_h, block_k);
    MATH((set_addrmods()));
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_reserve_back(partials_cb, block_tiles);

    for (uint32_t kb = 0; kb < KS::n; ++kb) {
        const uint32_t inner = KS::kv(kb);
        const bool last_kb = kb == KS::n - 1;
        const bool spill_last = kb + 2 == KS::n;
        const uint32_t a_cb = in0_source(kb, in0_cb);  // the tail split's A slot offset (unpack thread)
        // PERMANENT zones on the last two deliveries (as matmul_accumulate_interm): wait vs work.
        const bool tail_zone = kb + 2 >= KS::n;
        if (last_kb) {  // prefetch: subblock (0, 0)'s reload before the wait on the last delivery
            PACK((pack_reconfig_data_format(out_cb)));
            PACK((llk_pack_reconfig_l1_acc(0)));
            if constexpr (out_relu) {
                pack_relu_config(ReluConfig::zero());
            }
            cb_wait_front(partials_cb, rg_tiles);
            cb_reserve_back(out_cb, rg_tiles);
            tile_regs_acquire();
            reload_subblock_direct<sb_h, sb_w, block_n, transpose_in1>(in1_cb, partials_cb, 0);
        }
        if (tail_zone) {
            MaybeDeviceZoneScope("cmp_wait_tail");
            cb_wait_front(a_cb, in0_block_tiles);
            cb_wait_front(in1_cb, in1_block_tiles);
        } else {
            cb_wait_front(a_cb, in0_block_tiles);
            cb_wait_front(in1_cb, in1_block_tiles);
        }
        kb_work(tail_zone, [&]() {
            if (kb == 1 && !last_kb) {
                PACK((llk_pack_reconfig_l1_acc(1)));
            }
            for (uint32_t m = 0; m < in0_num_subblocks; ++m) {
                if (last_kb && m > 0) {
                    cb_wait_front(partials_cb, rg_tiles);
                    cb_reserve_back(out_cb, rg_tiles);
                }
                for (uint32_t n = 0; n < in1_num_subblocks; ++n) {
                    if (!(last_kb && m == 0 && n == 0)) {
                        tile_regs_acquire();
                        if (last_kb) {
                            reload_subblock_direct<sb_h, sb_w, block_n, transpose_in1>(in1_cb, partials_cb, n * sb_w);
                        }
                    }
                    MATH((pass_begin<sb_h, sb_w, transpose_in1>(in0_cb, in1_cb)));
                    uint32_t in0_index = m * sb_h * block_k;
                    uint32_t in1_index = n * sb_w;
                    for (uint32_t k = 0; k < inner; ++k) {
#ifndef SKIP_COMPUTE
                        UNPACK((llk_unpack_AB_matmul(a_cb, in1_cb, in0_index, in1_index, sb_w, sb_h, block_k)));
                        MATH((math_call<sb_h, sb_w, transpose_in1>(in0_cb, in1_cb)));
#endif
                        in0_index++;
                        in1_index += block_n;
                    }
                    tile_regs_commit();
                    if constexpr (Activation::activation != KernelActivation::NONE) {
                        if (last_kb) {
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
        });
        cb_pop_front(a_cb, in0_block_tiles);
        cb_pop_front(in1_cb, in1_block_tiles);
        post_k_block(kb, KS::n, last_kb);
    }
    if constexpr (out_relu) {
        pack_relu_config(ReluConfig::none());
    }
    // the packer is left on out_cb's format with L1 accumulation off (as the helper's Out walk)
}

}  // namespace kw
