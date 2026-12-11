// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar softmax over the last dimension, streamed three-pass compute: the fallback for rows whose exps do not
// fit L1 (softmax_staged.cpp keeps them resident and computes exp() once per tile).
//
// Threading: the kernel runs on C NEOs (num_threads = C). NEO t owns tile-rows t, t+C, ... of the node's NCHt
// rows. The host deals rows in groups of C, so NCHt is a multiple of C and every NEO runs rounds = NCHt / C
// rows of its own: all NEOs, reader harts and writer harts stay in lock-step on the STRIDED rings.
//
// Per tile-row (the reader streams the row once per pass through dfb::in):
//
//   Pass 1 (NUMERIC_STABLE only): rowmax = max over the row (reduce MAX / REDUCE_ROW, column 0).
//   Pass 2: per block of block_size tiles: exps = exp(x - rowmax) -> reduce SUM / REDUCE_ROW over the block
//           -> psum (column 0); rowsum += psum. Then rsum = 1 / rowsum.
//   Pass 3: per block: exps = exp(x - rowmax); out = exps * rsum (column broadcast).
//
// Ring access: the rings shared with other NEOs are STRIDED (stride C) and the binary unpack (unpack_AB,
// used by reduce and every *_bcast_* op) indexes entries, not strides, so every binary op reads tile index 0
// with a wait(1) / op / pop(1) rhythm. Packing a batch is stride-aware.
//
// MASK_PADDED_DATA (last dim not tile-aligned): each pass first masks the row's padded tile, which the reader
// streams first: masked = in + pad_mask (row broadcast; -inf on the padded columns) -> dfb::inm. The pass then
// starts from dfb::inm in place of its first dfb::in tile. Padded columns never win the max and exp() turns
// them into 0, so they add nothing to the row-sum and come out as 0.
//
// Reader contract (dfb::in):     per row, tiles 0..Wt-1, repeated once per pass (3 passes, 2 if not stable);
//                                with MASK_PADDED_DATA the padded tile Wt-1 comes first in each pass.
// Reader contract (dfb::mask):   one bf16 pad-mask tile (row 0) per NEO, once (MASK_PADDED_DATA only).
// Reader contract (dfb::scaler): one bf16 reduce-scaler tile (row 0 of every face = 1.0) per NEO, once.
// Writer contract (dfb::out):    per row, tiles in the reader's order.
//
// Compile-time args: Wt, block_size, compute_threads   Runtime args: NCHt
// Defines: NUMERIC_STABLE, MASK_PADDED_DATA, EXP_APPROX (0 / 1)
//
// The pack destination is baked at pack_init; every pack-target switch re-inits.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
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
    // math_approx_mode of the compute config: the hardware exp table instead of the accurate fp32 series (a
    // 16-bit DEST always takes the table).
    constexpr bool exp_approx = EXP_APPROX;

    static_assert(Wt > 0 && blk > 0 && C > 0, "bad geometry");
    static_assert(blk <= 4, "block is limited by DST capacity (4 fp32 tiles in SyncHalf)");

    constexpr auto dfb_in = dfb::in;
    constexpr auto dfb_scaler = dfb::scaler;
    constexpr auto dfb_rowmax = dfb::rowmax;
    constexpr auto dfb_exps = dfb::exps;
    constexpr auto dfb_psum = dfb::psum;
    constexpr auto dfb_rowsum = dfb::rowsum;
    constexpr auto dfb_rsum = dfb::rsum;
    constexpr auto dfb_out = dfb::out;
#ifdef MASK_PADDED_DATA
    constexpr auto dfb_mask = dfb::mask;
    constexpr auto dfb_inm = dfb::inm;
#endif

    // One object per buffer for the whole kernel (the drains run in ~DataflowBuffer, so no locals).
    DataflowBuffer in(dfb_in);
    DataflowBuffer scaler(dfb_scaler);
    DataflowBuffer rowmax(dfb_rowmax);
    DataflowBuffer exps(dfb_exps);
    DataflowBuffer psum(dfb_psum);
    DataflowBuffer rowsum(dfb_rowsum);
    DataflowBuffer rsum(dfb_rsum);
    DataflowBuffer out(dfb_out);
#ifdef MASK_PADDED_DATA
    DataflowBuffer mask(dfb_mask);
    DataflowBuffer inm(dfb_inm);
#endif

    constexpr uint32_t dst0 = 0;
    // Every NEO has a row of its own in every round (NCHt is a multiple of C).
    const uint32_t rounds = NCHt / C;

    compute_kernel_hw_startup(dfb_in, dfb_scaler, dfb_out);
    scaler.wait_front(1);  // pushed once by the reader, popped after its last use
#ifdef MASK_PADDED_DATA
    mask.wait_front(1);  // likewise
#endif

    // Pack `nb` DST tiles (0..nb-1) into `dst_dfb` as one batch.
    // `auto&`: DataflowBuffer is a class template (one type per access-pattern pair).
    auto pack_batch = [&](uint32_t dst_dfb, auto& dst_obj, uint32_t nb) __attribute__((always_inline)) {
        const auto nb16 = static_cast<uint16_t>(nb);
        dst_obj.reserve_back(nb16);
        tile_regs_wait();
        pack_reconfig_data_format(dst_dfb);
        pack_init(dst_dfb);  // BFD destination is baked at pack_init, not by the format reconfig
        for (uint32_t i = 0; i < nb; ++i) {
            pack_tile(i, dst_dfb);
        }
        tile_regs_release();
        dst_obj.push_back(nb16);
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
        pack_batch(dfb_inm, inm, 1);
    };
#endif

    // exps[0..nb) = exp(in - rowmax) (or exp(in) when not stable), consuming nb tiles of dfb::in. With
    // `from_inm`, tile 0 comes from dfb::inm (the masked padded tile) and only nb - 1 from dfb::in.
    auto exp_block = [&](uint32_t nb, bool from_inm) __attribute__((always_inline)) {
        tile_regs_acquire();
        uint32_t i0 = 0;
#ifdef MASK_PADDED_DATA
        if (from_inm) {
            if constexpr (stable) {
                reconfig_data_format(dfb_inm, dfb_rowmax);
                sub_bcast_cols_init(dfb_inm, dfb_rowmax);
                inm.wait_front(1);
                sub_tiles_bcast_cols(dfb_inm, dfb_rowmax, 0, 0, 0);
                inm.pop_front(1);
            } else {
                reconfig_data_format_srca(dfb_inm);
                copy_init(dfb_inm);
                inm.wait_front(1);
                copy_tile(dfb_inm, 0, 0);
                inm.pop_front(1);
            }
            i0 = 1;
        }
#endif
        if constexpr (stable) {
            reconfig_data_format(dfb_in, dfb_rowmax);
            sub_bcast_cols_init(dfb_in, dfb_rowmax);
            for (uint32_t i = i0; i < nb; ++i) {
                in.wait_front(1);
                sub_tiles_bcast_cols(dfb_in, dfb_rowmax, 0, 0, i);
                in.pop_front(1);
            }
        } else {
            reconfig_data_format_srca(dfb_in);
            copy_init(dfb_in);
            for (uint32_t i = i0; i < nb; ++i) {
                in.wait_front(1);
                copy_tile(dfb_in, 0, i);
                in.pop_front(1);
            }
        }
        exp_tile_init<exp_approx>();
        for (uint32_t i = 0; i < nb; ++i) {
            exp_tile<exp_approx>(i);
        }
        tile_regs_commit();
        pack_batch(dfb_exps, exps, nb);
    };

    for (uint32_t round = 0; round < rounds; ++round) {
        // ------------------------------------------------------------------ pass 1: row max
        if constexpr (stable) {
            uint32_t wt0 = 0;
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
            inm.wait_front(1);
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(dfb_inm, dfb_scaler, 0, 0, dst0);
            inm.pop_front(1);
            reduce_uninit(dfb_inm);
            wt0 = 1;
#endif
            reconfig_data_format(dfb_in, dfb_scaler);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(dfb_in, dfb_scaler, dfb_rowmax);
            for (uint32_t wt = wt0; wt < Wt; ++wt) {
                in.wait_front(1);
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(dfb_in, dfb_scaler, 0, 0, dst0);
                in.pop_front(1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(dst0, dfb_rowmax);
            reduce_uninit(dfb_in);
            tile_regs_release();
            rowmax.push_back(1);
            rowmax.wait_front(1);
        }

        // ------------------------------------------------------------------ pass 2: row sum
        for (uint32_t p = 0; p < Wt; p += blk) {
            const uint32_t nb = (Wt - p) < blk ? (Wt - p) : blk;
#ifdef MASK_PADDED_DATA
            if (p == 0) {
                mask_first();
            }
#endif
            exp_block(nb, masked && p == 0);

            // Block row-sums -> rowsum for the first block, else -> psum and rowsum += psum.
            const bool first = (p == 0);
            tile_regs_acquire();
            reconfig_data_format(dfb_exps, dfb_scaler);
            if (first) {
                rowsum.reserve_back(1);
                pack_reconfig_data_format(dfb_rowsum);
                pack_init(dfb_rowsum);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(dfb_exps, dfb_scaler, dfb_rowsum);
            } else {
                psum.reserve_back(1);
                pack_reconfig_data_format(dfb_psum);
                pack_init(dfb_psum);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(dfb_exps, dfb_scaler, dfb_psum);
            }
            for (uint32_t i = 0; i < nb; ++i) {
                exps.wait_front(1);
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(dfb_exps, dfb_scaler, 0, 0, dst0);
                exps.pop_front(1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(dst0, first ? dfb_rowsum : dfb_psum);
            reduce_uninit(dfb_exps);
            tile_regs_release();
            if (first) {
                rowsum.push_back(1);
            } else {
                psum.push_back(1);
                tile_regs_acquire();
                reconfig_data_format(dfb_rowsum, dfb_psum);
                add_init(dfb_rowsum, dfb_psum);
                rowsum.wait_front(1);
                psum.wait_front(1);
                add_tiles(dfb_rowsum, dfb_psum, 0, 0, dst0);
                rowsum.pop_front(1);
                psum.pop_front(1);
                tile_regs_commit();
                pack_batch(dfb_rowsum, rowsum, 1);
            }
        }
        if (round == rounds - 1) {
            scaler.pop_front(1);  // last use: release it so the reader's drain of that ring can finish
        }

        // rsum = 1 / rowsum
        tile_regs_acquire();
        reconfig_data_format_srca(dfb_rowsum);
        copy_init(dfb_rowsum);
        rowsum.wait_front(1);
        copy_tile(dfb_rowsum, 0, dst0);
        rowsum.pop_front(1);
        // An fp32 row sum keeps its precision in the reciprocal whatever math_approx_mode says about exp (as in
        // ttnn.softmax).
        if constexpr (DST_ACCUM_MODE) {
            recip_tile_init<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>();
            recip_tile<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>(dst0);
        } else {
            recip_tile_init();
            recip_tile(dst0);
        }
        tile_regs_commit();
        pack_batch(dfb_rsum, rsum, 1);
        rsum.wait_front(1);

        // ------------------------------------------------------------------ pass 3: normalise
        for (uint32_t p = 0; p < Wt; p += blk) {
            const uint32_t nb = (Wt - p) < blk ? (Wt - p) : blk;
#ifdef MASK_PADDED_DATA
            if (p == 0) {
                mask_first();
            }
#endif
            exp_block(nb, masked && p == 0);

            tile_regs_acquire();
            reconfig_data_format(dfb_exps, dfb_rsum);
            mul_bcast_cols_init(dfb_exps, dfb_rsum);
            for (uint32_t i = 0; i < nb; ++i) {
                exps.wait_front(1);
                mul_tiles_bcast_cols(dfb_exps, dfb_rsum, 0, 0, i);
                exps.pop_front(1);
            }
            tile_regs_commit();
            pack_batch(dfb_out, out, nb);
        }

        rsum.pop_front(1);
        if constexpr (stable) {
            rowmax.pop_front(1);
        }
    }
#ifdef MASK_PADDED_DATA
    mask.pop_front(1);  // release it so the reader's drain of that ring can finish
#endif
}
