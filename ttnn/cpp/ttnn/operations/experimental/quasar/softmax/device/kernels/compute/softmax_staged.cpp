// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar softmax over the last dimension, staged compute: every stage runs over the whole tile-row with one
// format reconfig / op init / pack_init, and exp() is computed once per tile. The row's exps stay resident in
// dfb::exps (Wt entries per NEO) between the sum and the normalise stages. The host selects this kernel when
// that ring fits L1 (softmax.cpp is the streamed fallback).
//
// Threading: the kernel runs on C NEOs (num_threads = C). NEO t owns tile-rows t, t+C, ... of the node's NCHt
// rows. The host deals rows in groups of C, so NCHt is a multiple of C and every NEO runs rounds = NCHt / C
// rows of its own: all NEOs, reader harts and writer harts stay in lock-step on the STRIDED rings.
//
// Per tile-row:
//
//   max  (NUMERIC_STABLE only): rowmax = max over the row (reduce MAX / REDUCE_ROW, column 0).
//          IN_RESIDENT: the row stays in dfb::in (window 2 * Wt per NEO) and is indexed, not popped.
//          Otherwise the row is streamed and popped, and the reader streams it a second time for exp.
//   exp  : exps = exp(x - rowmax) (or exp(x)), blk tiles per DST acquire, packed into dfb::exps.
//   sum  : rsum = 1 / (sum over the Wt resident exps): reduce SUM / REDUCE_ROW into DEST column 0, reciprocal
//          in DEST, one pack.
//   norm : out = exps * rsum (column broadcast), blk tiles per DST acquire, popping the exps.
//
// Ring access: every ring of a C-NEO kernel is STRIDED (stride C). Tile indices passed to the unary / binary
// unpack and the pack calls count this NEO's tiles, so a block is waited for, indexed 0..nb-1 and popped as a
// whole, and resident tiles are indexed in place. The reduce unpack is the exception: llk_unpack_AB_reduce adds
// its tile index to the read entry without the stride (llk_unpack_AB_reduce_api.h), so reduce_tile is given
// ring entries, index * C (`reduce_entry` below). If that LLK becomes stride-aware, drop the factor: the
// multi-NEO tests fail loudly on a wrong one.
//
// MASK_PADDED_DATA (last dim not tile-aligned): the reader streams the row's padded tile first. It is masked
// once per pass over the input: masked = in + pad_mask (row broadcast; -inf on the padded columns) -> dfb::inm,
// and the max and exp stages take dfb::inm in place of their first dfb::in tile. Padded columns never win the
// max and exp() turns them into 0, so they add nothing to the row-sum and come out as 0. With IN_RESIDENT the
// masked tile stays in dfb::inm from the max stage to the exp stage.
//
// Reader contract (dfb::in):     per row, tiles 0..Wt-1, once (IN_RESIDENT or not NUMERIC_STABLE) or twice;
//                                with MASK_PADDED_DATA the padded tile Wt-1 comes first in each pass.
// Reader contract (dfb::mask):   one bf16 pad-mask tile (row 0) per NEO, once (MASK_PADDED_DATA only).
// Reader contract (dfb::scaler): one bf16 reduce-scaler tile (row 0 of every face = 1.0) per NEO, once.
// Writer contract (dfb::out):    per row, tiles in the reader's order.
//
// Compile-time args: Wt, block_size, compute_threads   Runtime args: NCHt
// Defines: NUMERIC_STABLE, MASK_PADDED_DATA, IN_RESIDENT, EXP_APPROX (0 / 1)
//
// The pack destination is baked at pack_init; every pack-target switch re-inits.
//
// SFPU: exp runs on the SFPU TRISC (TRISC3), on Dest lent by the MATH TRISC.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/experimental/sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t NCHt = get_arg(args::NCHt);
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t blk = get_arg(args::block_size);
    constexpr uint32_t C = get_arg(args::compute_threads);
#ifdef NUMERIC_STABLE
    constexpr bool stable = true;
#else
    constexpr bool stable = false;
#endif
#ifdef MASK_PADDED_DATA
    constexpr bool masked = true;
#else
    constexpr bool masked = false;
#endif
#ifdef IN_RESIDENT
    constexpr bool in_resident = true;
#else
    constexpr bool in_resident = false;
#endif
    // math_approx_mode of the compute config: the hardware exp table instead of the accurate fp32 series (a
    // 16-bit DEST always takes the table).
    constexpr bool exp_approx = EXP_APPROX;

    static_assert(Wt > 0 && blk > 0 && C > 0, "bad geometry");
    static_assert(Wt % blk == 0, "blocks must tile the row");
    static_assert(blk <= 4, "block is limited by DST capacity (4 fp32 tiles in SyncHalf)");
    static_assert(stable || !in_resident, "the input row is only kept for the max stage");

    constexpr auto dfb_in = dfb::in;
    constexpr auto dfb_scaler = dfb::scaler;
    constexpr auto dfb_exps = dfb::exps;
    constexpr auto dfb_rsum = dfb::rsum;
    constexpr auto dfb_out = dfb::out;
#ifdef NUMERIC_STABLE
    constexpr auto dfb_rowmax = dfb::rowmax;
#endif
#ifdef MASK_PADDED_DATA
    constexpr auto dfb_mask = dfb::mask;
    constexpr auto dfb_inm = dfb::inm;
#endif

    // exp on the Dest tiles of a block: in - rowmax, or a copy of in.
    constexpr uint32_t in_id = dfb::in;
#ifdef NUMERIC_STABLE
    constexpr uint32_t rowmax_id = dfb::rowmax;
    using ExpOp = SfpuOp<op::Exp<exp_approx>, SfpuReg::Dest, Dest<in_id, rowmax_id>>;
#else
    using ExpOp = SfpuOp<op::Exp<exp_approx>, SfpuReg::Dest, Dest<in_id>>;
#endif

    // One object per buffer for the whole kernel (the drains run in ~DataflowBuffer, so no locals).
    DataflowBuffer in(dfb_in);
    DataflowBuffer scaler(dfb_scaler);
    DataflowBuffer exps(dfb_exps);
    DataflowBuffer rsum(dfb_rsum);
    DataflowBuffer out(dfb_out);
#ifdef NUMERIC_STABLE
    DataflowBuffer rowmax(dfb_rowmax);
#endif
#ifdef MASK_PADDED_DATA
    DataflowBuffer mask(dfb_mask);
    DataflowBuffer inm(dfb_inm);
#endif

    constexpr uint32_t dst0 = 0;
    constexpr auto blk16 = static_cast<uint16_t>(blk);
    // Every NEO runs the same number of rounds (see header).
    const uint32_t rounds = NCHt / C;
    // reduce_tile's index of this NEO's i-th tile (see "Ring access" in the header).
    constexpr auto reduce_entry = [](uint32_t i) { return i * C; };
    // Tiles of dfb::in a pass consumes after the masked tile.
    constexpr uint32_t first_in = masked ? 1 : 0;

    compute_kernel_hw_startup(dfb_in, dfb_scaler, dfb_out);
    scaler.wait_front(1);  // pushed once by the reader, popped after its last use
#ifdef MASK_PADDED_DATA
    mask.wait_front(1);  // likewise
#endif

    // Pack DST tile 0 into the one-entry-per-row ring `dst_dfb`.
    // `auto&`: DataflowBuffer is a class template (one type per access-pattern pair).
    auto pack_one = [&](uint32_t dst_dfb, auto& dst_obj) __attribute__((always_inline)) {
        dst_obj.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(dst_dfb);
        pack_init(dst_dfb);  // BFD destination is baked at pack_init, not by the format reconfig
        pack_tile(dst0, dst_dfb);
        tile_regs_release();
        dst_obj.push_back(1);
    };
    // Pack a block (DST tiles 0..blk-1) into `dst_dfb`, whose pack_init the stage issued once.
    auto pack_block = [&](uint32_t dst_dfb, auto& dst_obj) __attribute__((always_inline)) {
        dst_obj.reserve_back(blk16);
        tile_regs_wait();
        for (uint32_t i = 0; i < blk; ++i) {
            pack_tile(i, dst_dfb);
        }
        tile_regs_release();
        dst_obj.push_back(blk16);
    };

#ifdef MASK_PADDED_DATA
    // inm = in + mask (row broadcast), consuming the pass's first dfb::in tile (the row's padded tile).
    auto mask_first = [&]() __attribute__((always_inline)) {
        tile_regs_acquire();
        reconfig_data_format(dfb_in, dfb_mask);
        add_bcast_rows_init(dfb_in, dfb_mask);
        in.wait_front(1);
        add_tiles_bcast_rows(dfb_in, dfb_mask, 0, 0, dst0);
        in.pop_front(1);
        tile_regs_commit();
        pack_one(dfb_inm, inm);
        inm.wait_front(1);
    };
#endif

    for (uint32_t round = 0; round < rounds; ++round) {
        // ------------------------------------------------------------------ max
#ifdef NUMERIC_STABLE
        {
#ifdef MASK_PADDED_DATA
            mask_first();
#endif
            tile_regs_acquire();
            rowmax.reserve_back(1);
            pack_reconfig_data_format(dfb_rowmax);
            pack_init(dfb_rowmax);
#ifdef MASK_PADDED_DATA
            reconfig_data_format(dfb_inm, dfb_scaler);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(dfb_inm, dfb_scaler, dfb_rowmax);
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(dfb_inm, dfb_scaler, 0, 0, dst0);
            reduce_uninit(dfb_inm);
            if constexpr (!in_resident) {
                inm.pop_front(1);  // the exp stage masks the tile again from the second stream
            }
#endif
            reconfig_data_format(dfb_in, dfb_scaler);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(dfb_in, dfb_scaler, dfb_rowmax);
            if constexpr (in_resident) {
                // The row stays in the 2 * Wt window, which it entered at entry 0 or Wt: the Wt - first_in tiles
                // after the masked one are indexed in place and never reach the ring's end.
                for (uint32_t p = 0; p < Wt - first_in; p += blk) {
                    const uint32_t nb = (Wt - first_in - p) < blk ? (Wt - first_in - p) : blk;
                    in.wait_front(static_cast<uint16_t>(p + nb));
                    for (uint32_t i = 0; i < nb; ++i) {
                        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(
                            dfb_in, dfb_scaler, reduce_entry(p + i), 0, dst0);
                    }
                }
            } else {
                // Streamed row: blocks are popped as they are reduced, and the reduce unpack does not wrap its
                // tile index at the end of the ring, so no block may straddle it. Blocks follow the row's block
                // grid, as in the exp stage: the first one is a tile short when the masked tile was the row's
                // first, and every block then lies inside one half of the 2 * blk window.
                for (uint32_t p = 0; p < Wt; p += blk) {
                    const auto n_in = static_cast<uint16_t>(blk - ((p == 0) ? first_in : 0));
                    if (n_in > 0) {
                        in.wait_front(n_in);
                        for (uint32_t i = 0; i < n_in; ++i) {
                            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(
                                dfb_in, dfb_scaler, reduce_entry(i), 0, dst0);
                        }
                        in.pop_front(n_in);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(dst0, dfb_rowmax);
            reduce_uninit(dfb_in);
            tile_regs_release();
            rowmax.push_back(1);
            rowmax.wait_front(1);
        }
#endif

        // ------------------------------------------------------------------ exp
#ifdef MASK_PADDED_DATA
        if constexpr (!in_resident) {
            mask_first();
        }
#endif
        pack_reconfig_data_format(dfb_exps);
        pack_init(dfb_exps);
        for (uint32_t p = 0; p < Wt; p += blk) {
            // Tiles of this block that come from dfb::in (the first block's tile 0 is the masked tile).
            const uint32_t i0 = (p == 0) ? first_in : 0;
            tile_regs_acquire();
#ifdef MASK_PADDED_DATA
            if (p == 0) {
#ifdef NUMERIC_STABLE
                reconfig_data_format(dfb_inm, dfb_rowmax);
                sub_bcast_cols_init(dfb_inm, dfb_rowmax);
                sub_tiles_bcast_cols(dfb_inm, dfb_rowmax, 0, 0, 0);
#else
                reconfig_data_format_srca(dfb_inm);
                copy_init(dfb_inm);
                copy_tile(dfb_inm, 0, 0);
#endif
                inm.pop_front(1);
            }
#endif
            if (p == 0) {
                // Once per row: every later block uses the same operands.
#ifdef NUMERIC_STABLE
                reconfig_data_format(dfb_in, dfb_rowmax);
                sub_bcast_cols_init(dfb_in, dfb_rowmax);
#else
                reconfig_data_format_srca(dfb_in);
                copy_init(dfb_in);
#endif
            }
            const auto n_in = static_cast<uint16_t>(blk - i0);
            if (n_in > 0) {
                in.wait_front(n_in);
                for (uint32_t i = i0; i < blk; ++i) {
#ifdef NUMERIC_STABLE
                    sub_tiles_bcast_cols(dfb_in, dfb_rowmax, i - i0, 0, i);
#else
                    copy_tile(dfb_in, i - i0, i);
#endif
                }
                in.pop_front(n_in);
            }
            tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
            if (p == 0) {
                // Once per row, inside the loan: recip_tile_init on the MATH TRISC sets the same SFPU config.
                ExpOp::init();
            }
            for (uint32_t i = 0; i < blk; ++i) {
                ExpOp::tile(i);
            }
            tile_regs_return<DstClient::MATH, DstClient::SFPU>();
            tile_regs_commit();
            pack_block(dfb_exps, exps);
        }
#ifdef NUMERIC_STABLE
        rowmax.pop_front(1);
#endif

        // ------------------------------------------------------------------ sum, rsum = 1 / rowsum
        exps.wait_front(static_cast<uint16_t>(Wt));
        tile_regs_acquire();
        rsum.reserve_back(1);
        pack_reconfig_data_format(dfb_rsum);
        pack_init(dfb_rsum);
        reconfig_data_format(dfb_exps, dfb_scaler);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(dfb_exps, dfb_scaler, dfb_rsum);
        for (uint32_t wt = 0; wt < Wt; ++wt) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(dfb_exps, dfb_scaler, reduce_entry(wt), 0, dst0);
        }
        // The reciprocal is taken in DEST, on the row sum the reduce left there. An fp32 row sum keeps its
        // precision in the reciprocal whatever math_approx_mode says about exp (as in ttnn.softmax).
        if constexpr (DST_ACCUM_MODE) {
            recip_tile_init<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>();
            recip_tile<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>(dst0);
        } else {
            recip_tile_init();
            recip_tile(dst0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(dst0, dfb_rsum);
        reduce_uninit(dfb_exps);
        tile_regs_release();
        rsum.push_back(1);
        if (round == rounds - 1) {
            scaler.pop_front(1);  // last use: release it so the reader's drain of that ring can finish
        }
        rsum.wait_front(1);

        // ------------------------------------------------------------------ norm
        reconfig_data_format(dfb_exps, dfb_rsum);
        mul_bcast_cols_init(dfb_exps, dfb_rsum);
        pack_reconfig_data_format(dfb_out);
        pack_init(dfb_out);
        for (uint32_t p = 0; p < Wt; p += blk) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < blk; ++i) {
                mul_tiles_bcast_cols(dfb_exps, dfb_rsum, i, 0, i);
            }
            exps.pop_front(blk16);
            tile_regs_commit();
            pack_block(dfb_out, out);
        }
        rsum.pop_front(1);
    }
#ifdef MASK_PADDED_DATA
    mask.pop_front(1);  // release it so the reader's drain of that ring can finish
#endif
}
