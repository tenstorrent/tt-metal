// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar softmax over the last dimension, or over dim -2 with SOFTMAX_DIM_H, streamed three-pass compute. The host
// runs it for softmax over dim -2, for FLOAT32 input, and for rows whose exps do not fit L1 (softmax_staged.cpp
// keeps them resident and computes exp() once per tile).
//
// The comments below describe the last-dim case, where a "row" is one tile-row of Nt = Wt tiles. With
// SOFTMAX_DIM_H a "row" is one tile-column of Nt = Ht tiles (the reader walks down it), every REDUCE_ROW is a
// REDUCE_COL (the statistic lands in row 0, not column 0), every column broadcast of a statistic is a row
// broadcast, and the pad mask marks padded rows (column 0 of the mask tile, broadcast by column).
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
// Reader contract (dfb::in):     per row, tiles 0..Nt-1, repeated once per pass (3 passes, 2 if not stable);
//                                with MASK_PADDED_DATA the padded tile Nt-1 comes first in each pass.
// Reader contract (dfb::mask):   one bf16 pad-mask tile (row 0) per NEO, once (MASK_PADDED_DATA only).
// Reader contract (dfb::scaler): one bf16 reduce-scaler tile (row 0 of every face = 1.0) per NEO, once.
// Writer contract (dfb::out):    per row, tiles in the reader's order.
//
// FP32_SFPU_POST_EXP keeps the row sum a full tile and reduces it once on the last block; dfb::exps and dfb::psum are
// unused.
//
// Compile-time args: Nt, block_size, compute_threads   Runtime args: NCHt
// SUM_ON_SFPU (set whenever the statistics are Float32): rowsum and psum unpack to Dest and rowsum += psum runs on the
// SFPU. Through the TF32 source registers the FPU add would cut the running sum to a 10-bit mantissa on every block,
// which on long rows pulls the sum low by several percent.
//
// Defines: NUMERIC_STABLE, MASK_PADDED_DATA, FP32_SFPU_PRE_EXP, FP32_SFPU_POST_EXP, SUM_ON_SFPU, SOFTMAX_DIM_H,
// EXP_APPROX (0 / 1; not read on the FP32_SFPU_PRE_EXP path, whose exp is always the accurate one)
//
// The pack destination is baked at pack_init; every pack-target switch re-inits.
//
// SFPU: without FP32_SFPU_PRE_EXP, exp runs on the SFPU TRISC (TRISC3), on Dest lent by the MATH TRISC.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/experimental/sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"

// The statistic (max, sum, 1 / sum) is reduced along the softmax dim and broadcast back across it. Over the last
// dim (default) a reduce leaves it in column 0, so it is broadcast by column; over dim -2 (SOFTMAX_DIM_H) it lies in
// row 0 and is broadcast by row. The pad mask goes the other way: padded columns sit in a mask row (broadcast by row),
// padded rows in a mask column (broadcast by column).
#ifdef SOFTMAX_DIM_H
constexpr ReduceDim kReduceDim = ReduceDim::REDUCE_COL;
ALWI void sub_stat_init(uint32_t a, uint32_t b) { sub_bcast_rows_init(a, b); }
ALWI void sub_tiles_stat(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t d) {
    sub_tiles_bcast_rows(a, b, ia, ib, d);
}
ALWI void mul_stat_init(uint32_t a, uint32_t b) { mul_bcast_rows_init(a, b); }
ALWI void mul_tiles_stat(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t d) {
    mul_tiles_bcast_rows(a, b, ia, ib, d);
}
ALWI void add_mask_init(uint32_t a, uint32_t b) { add_bcast_cols_init(a, b); }
ALWI void add_tiles_mask(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t d) {
    add_tiles_bcast_cols(a, b, ia, ib, d);
}
ALWI void sfpu_stat_init() { sfpu_bcast_row_init(); }
ALWI void sfpu_sub_stat(uint32_t data, uint32_t stat) { sfpu_sub_bcast_row(data, stat); }
ALWI void sfpu_mul_stat(uint32_t data, uint32_t stat) { sfpu_mul_bcast_row(data, stat); }
#else
constexpr ReduceDim kReduceDim = ReduceDim::REDUCE_ROW;
ALWI void sub_stat_init(uint32_t a, uint32_t b) { sub_bcast_cols_init(a, b); }
ALWI void sub_tiles_stat(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t d) {
    sub_tiles_bcast_cols(a, b, ia, ib, d);
}
ALWI void mul_stat_init(uint32_t a, uint32_t b) { mul_bcast_cols_init(a, b); }
ALWI void mul_tiles_stat(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t d) {
    mul_tiles_bcast_cols(a, b, ia, ib, d);
}
ALWI void add_mask_init(uint32_t a, uint32_t b) { add_bcast_rows_init(a, b); }
ALWI void add_tiles_mask(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t d) {
    add_tiles_bcast_rows(a, b, ia, ib, d);
}
ALWI void sfpu_stat_init() { sfpu_bcast_col_init(); }
ALWI void sfpu_sub_stat(uint32_t data, uint32_t stat) { sfpu_sub_bcast_col(data, stat); }
ALWI void sfpu_mul_stat(uint32_t data, uint32_t stat) { sfpu_mul_bcast_col(data, stat); }
#endif

void kernel_main() {
    const uint32_t NCHt = get_arg(args::NCHt);
    constexpr uint32_t Nt = get_arg(args::Nt);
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
    [[maybe_unused]] constexpr bool exp_approx = EXP_APPROX;

    static_assert(Nt > 0 && blk > 0 && C > 0, "bad geometry");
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

#ifndef FP32_SFPU_PRE_EXP
    // exp on the Dest tiles of a block: in - rowmax, or a copy of in.
    constexpr uint32_t in_id = dfb::in;
#ifdef NUMERIC_STABLE
    constexpr uint32_t rowmax_id = dfb::rowmax;
    using ExpOp = SfpuOp<op::Exp<exp_approx>, SfpuReg::Dest, Dest<in_id, rowmax_id>>;
#else
    using ExpOp = SfpuOp<op::Exp<exp_approx>, SfpuReg::Dest, Dest<in_id>>;
#endif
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

#if defined(FP32_SFPU_PRE_EXP) && !defined(SUM_ON_SFPU)
#error "FP32_SFPU_PRE_EXP needs SUM_ON_SFPU"
#endif
#if defined(FP32_SFPU_PRE_EXP) && defined(MASK_PADDED_DATA)
#error "FP32_SFPU_PRE_EXP needs a tile-aligned last dim"
#endif

#ifdef SUM_ON_SFPU
    // Unpacks to Dest need a loan of the section from MATH; the loan ends before the tile is popped.
    auto copy_to_dst = [&](uint32_t src_dfb, auto& src_obj, uint32_t dst, bool pop) __attribute__((always_inline)) {
        src_obj.wait_front(1);
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(src_dfb, 0, dst);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        if (pop) {
            src_obj.pop_front(1);
        }
    };
#endif

#ifdef FP32_SFPU_PRE_EXP
    static_assert(blk <= 2, "Dest tiles: data 0..1, row max 2, row sum or 1 / sum 3");
    constexpr uint32_t max_dst = 2;

    // Dest tiles 0..nb-1 = exp(in - rowmax) (or exp(in) when not stable), consuming nb tiles of dfb::in.
    auto exp_block_dst = [&](uint32_t nb) __attribute__((always_inline)) {
        // Restores the Float32 unpack after an FPU op left TF32 configured (fast mode); a no-op otherwise.
        reconfig_data_format_srca(dfb_in);
        copy_init(dfb_in);
        for (uint32_t i = 0; i < nb; ++i) {
            copy_to_dst(dfb_in, in, i, true);
        }
        if constexpr (stable) {
            copy_init(dfb_rowmax);
            copy_to_dst(dfb_rowmax, rowmax, max_dst, false);
            sfpu_stat_init();
            for (uint32_t i = 0; i < nb; ++i) {
                sfpu_sub_stat(i, max_dst);
            }
        }
        exp_tile_init();
        for (uint32_t i = 0; i < nb; ++i) {
            exp_tile(i);
        }
    };

    // Row max: elementwise max over the row's tiles in Dest tile 0, then over its columns.
    auto row_max = [&]() __attribute__((always_inline)) {
        tile_regs_acquire();
        reconfig_data_format_srca(dfb_in);
        for (uint32_t wt = 0; wt < Nt; ++wt) {
            copy_init(dfb_in);
            copy_to_dst(dfb_in, in, wt == 0 ? 0 : 1, true);
            if (wt > 0) {
                binary_max_tile_init();
                binary_max_tile(0, 1, 0);
            }
        }
        sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
        sfpu_reduce<PoolType::MAX, DataFormat::Float32, kReduceDim>(0);
        tile_regs_commit();
        pack_batch(dfb_rowmax, rowmax, 1);
        rowmax.wait_front(1);
    };
#endif

#ifdef FP32_SFPU_POST_EXP
    constexpr uint32_t sum_dst = 3;
    for (uint32_t round = 0; round < rounds; ++round) {
        if constexpr (stable) {
            row_max();
        }

        // Row sum: elementwise sum of exp over the row's tiles, carried across blocks in rowsum; the last block
        // reduces it over the columns and packs 1 / sum to rsum.
        for (uint32_t p = 0; p < Nt; p += blk) {
            const uint32_t nb = (Nt - p) < blk ? (Nt - p) : blk;
            const bool last = (p + nb == Nt);
            tile_regs_acquire();
            exp_block_dst(nb);
            add_binary_tile_init();
            for (uint32_t i = 1; i < nb; ++i) {
                add_binary_tile(0, i, 0);
            }
            if (p > 0) {
                copy_init(dfb_rowsum);
                copy_to_dst(dfb_rowsum, rowsum, sum_dst, true);
                add_binary_tile_init();
                add_binary_tile(0, sum_dst, 0);
            }
            if (last) {
                sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
                sfpu_reduce<PoolType::SUM, DataFormat::Float32, kReduceDim>(0);
                recip_tile_init();
                recip_tile(0);
            }
            tile_regs_commit();
            if (last) {
                pack_batch(dfb_rsum, rsum, 1);
            } else {
                pack_batch(dfb_rowsum, rowsum, 1);
            }
        }
        if (round == rounds - 1) {
            scaler.pop_front(1);  // unused here; released so the reader's drain of that ring can finish
        }
        rsum.wait_front(1);

        // Normalise: exp(in - rowmax) * (1 / sum).
        for (uint32_t p = 0; p < Nt; p += blk) {
            const uint32_t nb = (Nt - p) < blk ? (Nt - p) : blk;
            tile_regs_acquire();
            exp_block_dst(nb);
            copy_init(dfb_rsum);
            copy_to_dst(dfb_rsum, rsum, sum_dst, false);
            sfpu_stat_init();
            for (uint32_t i = 0; i < nb; ++i) {
                sfpu_mul_stat(i, sum_dst);
            }
            tile_regs_commit();
            pack_batch(dfb_out, out, nb);
        }

        rsum.pop_front(1);
        if constexpr (stable) {
            rowmax.pop_front(1);
        }
    }
#else
#ifdef MASK_PADDED_DATA
    // inm = in + mask (row broadcast), consuming the pass's first dfb::in tile (the row's padded tile).
    auto mask_first = [&]() __attribute__((always_inline)) {
        tile_regs_acquire();
        reconfig_data_format(dfb_in, dfb_mask);
        add_mask_init(dfb_in, dfb_mask);
        in.wait_front(1);
        add_tiles_mask(dfb_in, dfb_mask, 0, 0, dst0);
        in.pop_front(1);
        tile_regs_commit();
        pack_batch(dfb_inm, inm, 1);
    };
#endif

    // Dest tile `dst` = the front tile of a buffer that unpacks through Src, popped. With SUM_ON_SFPU other buffers
    // unpack to Dest, and that setting is kernel-wide, so the copy takes the same loan of Dest as copy_to_dst.
    [[maybe_unused]] auto copy_through_src = [&](uint32_t src_dfb, auto& src_obj, uint32_t dst)
                                                 __attribute__((always_inline)) {
#ifdef SUM_ON_SFPU
                                                     copy_to_dst(src_dfb, src_obj, dst, true);
#else
                                                     src_obj.wait_front(1);
                                                     copy_tile(src_dfb, 0, dst);
                                                     src_obj.pop_front(1);
#endif
                                                 };

    // exps[0..nb) = exp(in - rowmax) (or exp(in) when not stable), consuming nb tiles of dfb::in. With
    // `from_inm`, tile 0 comes from dfb::inm (the masked padded tile) and only nb - 1 from dfb::in.
    auto exp_block = [&](uint32_t nb, [[maybe_unused]] bool from_inm) __attribute__((always_inline)) {
        tile_regs_acquire();
#ifdef FP32_SFPU_PRE_EXP
        exp_block_dst(nb);
#else
        uint32_t i0 = 0;
#ifdef MASK_PADDED_DATA
        if (from_inm) {
            if constexpr (stable) {
                reconfig_data_format(dfb_inm, dfb_rowmax);
                sub_stat_init(dfb_inm, dfb_rowmax);
                inm.wait_front(1);
                sub_tiles_stat(dfb_inm, dfb_rowmax, 0, 0, 0);
                inm.pop_front(1);
            } else {
                reconfig_data_format_srca(dfb_inm);
                copy_init(dfb_inm);
                copy_through_src(dfb_inm, inm, 0);
            }
            i0 = 1;
        }
#endif
        if constexpr (stable) {
            reconfig_data_format(dfb_in, dfb_rowmax);
            sub_stat_init(dfb_in, dfb_rowmax);
            for (uint32_t i = i0; i < nb; ++i) {
                in.wait_front(1);
                sub_tiles_stat(dfb_in, dfb_rowmax, 0, 0, i);
                in.pop_front(1);
            }
        } else {
            reconfig_data_format_srca(dfb_in);
            copy_init(dfb_in);
            for (uint32_t i = i0; i < nb; ++i) {
                copy_through_src(dfb_in, in, i);
            }
        }
        tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
        ExpOp::init();  // inside the loan: recip_tile_init on the MATH TRISC sets the same SFPU config
        for (uint32_t i = 0; i < nb; ++i) {
            ExpOp::tile(i);
        }
        tile_regs_return<DstClient::MATH, DstClient::SFPU>();
#endif
        tile_regs_commit();
        pack_batch(dfb_exps, exps, nb);
    };

    for (uint32_t round = 0; round < rounds; ++round) {
        // ------------------------------------------------------------------ pass 1: row max
        if constexpr (stable) {
#ifdef FP32_SFPU_PRE_EXP
            row_max();
#else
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
            reduce_init<PoolType::MAX, kReduceDim>(dfb_inm, dfb_scaler, dfb_rowmax);
            inm.wait_front(1);
            reduce_tile<PoolType::MAX, kReduceDim>(dfb_inm, dfb_scaler, 0, 0, dst0);
            inm.pop_front(1);
            reduce_uninit(dfb_inm);
            wt0 = 1;
#endif
            reconfig_data_format(dfb_in, dfb_scaler);
            reduce_init<PoolType::MAX, kReduceDim>(dfb_in, dfb_scaler, dfb_rowmax);
            for (uint32_t wt = wt0; wt < Nt; ++wt) {
                in.wait_front(1);
                reduce_tile<PoolType::MAX, kReduceDim>(dfb_in, dfb_scaler, 0, 0, dst0);
                in.pop_front(1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(dst0, dfb_rowmax);
            reduce_uninit(dfb_in);
            tile_regs_release();
            rowmax.push_back(1);
            rowmax.wait_front(1);
#endif
        }

        // ------------------------------------------------------------------ pass 2: row sum
        for (uint32_t p = 0; p < Nt; p += blk) {
            const uint32_t nb = (Nt - p) < blk ? (Nt - p) : blk;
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
                reduce_init<PoolType::SUM, kReduceDim>(dfb_exps, dfb_scaler, dfb_rowsum);
            } else {
                psum.reserve_back(1);
                pack_reconfig_data_format(dfb_psum);
                pack_init(dfb_psum);
                reduce_init<PoolType::SUM, kReduceDim>(dfb_exps, dfb_scaler, dfb_psum);
            }
            for (uint32_t i = 0; i < nb; ++i) {
                exps.wait_front(1);
                reduce_tile<PoolType::SUM, kReduceDim>(dfb_exps, dfb_scaler, 0, 0, dst0);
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
#ifdef SUM_ON_SFPU
                // rowsum and psum unpack to Dest so the running sum keeps all 32 bits; they are added on the SFPU.
                reconfig_data_format_srca(dfb_rowsum);
                copy_init(dfb_rowsum);
                copy_to_dst(dfb_rowsum, rowsum, 0, true);
                copy_init(dfb_psum);
                copy_to_dst(dfb_psum, psum, 1, true);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
#else
                reconfig_data_format(dfb_rowsum, dfb_psum);
                add_init(dfb_rowsum, dfb_psum);
                rowsum.wait_front(1);
                psum.wait_front(1);
                add_tiles(dfb_rowsum, dfb_psum, 0, 0, dst0);
                rowsum.pop_front(1);
                psum.pop_front(1);
#endif
                tile_regs_commit();
                pack_batch(dfb_rowsum, rowsum, 1);
            }
        }
        if (round == rounds - 1) {
            scaler.pop_front(1);  // last use: release it so the reader's drain of that ring can finish
        }

        // rsum = 1 / rowsum
        tile_regs_acquire();
#ifdef SUM_ON_SFPU
        reconfig_data_format_srca(dfb_rowsum);
        copy_init(dfb_rowsum);
        copy_to_dst(dfb_rowsum, rowsum, dst0, true);
#else
        reconfig_data_format_srca(dfb_rowsum);
        copy_init(dfb_rowsum);
        rowsum.wait_front(1);
        copy_tile(dfb_rowsum, 0, dst0);
        rowsum.pop_front(1);
#endif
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
        for (uint32_t p = 0; p < Nt; p += blk) {
            const uint32_t nb = (Nt - p) < blk ? (Nt - p) : blk;
#ifdef MASK_PADDED_DATA
            if (p == 0) {
                mask_first();
            }
#endif
            exp_block(nb, masked && p == 0);

            tile_regs_acquire();
            reconfig_data_format(dfb_exps, dfb_rsum);
            mul_stat_init(dfb_exps, dfb_rsum);
            for (uint32_t i = 0; i < nb; ++i) {
                exps.wait_front(1);
                mul_tiles_stat(dfb_exps, dfb_rsum, 0, 0, i);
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
#endif
#ifdef MASK_PADDED_DATA
    mask.pop_front(1);  // release it so the reader's drain of that ring can finish
#endif
}
