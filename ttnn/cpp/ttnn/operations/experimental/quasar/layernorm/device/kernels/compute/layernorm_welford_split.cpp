// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar layer_norm, one tile row split across the NEOs of a node (Welford statistics, fused normalise + affine).
//
// Every NEO works on every row of its node: NEO t takes tiles t, t + C, ... of the row (Wt here is that share,
// the row's width in tiles divided by C; W likewise). Pass 2 is layernorm_welford_fused.cpp's. What differs is
// the statistics, which each NEO has only for its share:
//   pass 1  : Welford over the NEO's tiles -> its mean_t and var_t (columns), packed to dfb::pstat.
//   relay   : a reader hart copies them into dfb::pall, which every NEO reads whole (an intra-node ring
//             between NEOs has to be STRIDED on both sides, so NEOs cannot read each other's tiles directly).
//             NEO t's two tiles are the two entries of hart t.
//   combine : mean = avg(mean_t);  var = avg(var_t) + avg((mean_t - mean)^2);  rstd = rsqrt(var + eps).
//             The shares are equal (the host requires it), so plain averages are exact.
// Then shift, pass A and pass B as in the fused kernel, on the NEO's own tiles.
//
// Reader contract (dfb::in / gamma / beta): as the fused kernel, for the NEO's tiles (the reader maps them).
// Reader contract (dfb::pstat -> dfb::pall): per row, relay 2 tiles per NEO.
// Writer contract (dfb::out)   : per row, the NEO's tiles in processing order.
//
// Compile-time args: Wt, W, cb_length, tail, block_size, compute_threads   Runtime args: NCHt, eps
// Defines: FUSE_GAMMA, FUSE_BETA, FUSED, SPLIT

#include <array>
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/welford.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/experimental/quasar/layernorm/device/kernels/layernorm_welford_common.hpp"

void kernel_main() {
    const uint32_t NCHt = get_arg(args::NCHt);
    const uint32_t eps_bits = get_arg(args::eps);
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t W = get_arg(args::W);
    constexpr uint32_t cb_length = get_arg(args::cb_length);  // dfb::in capacity per NEO, in tiles
    constexpr uint32_t tail = get_arg(args::tail);            // window tail resident between the passes
    constexpr uint32_t blk = get_arg(args::block_size);       // tiles per DST acquire
    constexpr uint32_t C = get_arg(args::compute_threads);    // NEOs sharing this node

    constexpr uint32_t tile_width = 32;
    static_assert(Wt > 0 && cb_length > 0 && blk > 0 && C > 0, "bad geometry");
    static_assert(tail == cb_length / 2 && tail <= Wt && Wt % tail == 0, "tail must be half the window and divide Wt");
    static_assert(tail % blk == 0, "blocks must tile the resident tail");
    static_assert(blk <= 4, "a block is limited by DST capacity (4 fp32 tiles in SyncHalf)");

    // Valid columns in the last tile of the row (rows after the transpose).
    constexpr uint32_t last_tile_rows = (W % tile_width) == 0 ? tile_width : W % tile_width;

    constexpr auto dfb_in = dfb::in;
    constexpr auto dfb_pstat = dfb::pstat;  // this NEO's mean and var, to the relay
    constexpr auto dfb_pall = dfb::pall;    // every NEO's mean (entries 0..C-1) and var (C..2C-1)
    constexpr auto dfb_ex = dfb::ex;        // mean, column-oriented
    constexpr auto dfb_ex2pe = dfb::ex2pe;  // rstd = 1/sqrt(var + eps), column-oriented
    constexpr auto dfb_tmp = dfb::tmp;      // mean * rstd, column-oriented
    constexpr auto dfb_shift = dfb::shift;  // mean * rstd, a whole tile
    constexpr auto dfb_out = dfb::out;
#ifdef FUSE_GAMMA
    constexpr bool do_gamma = true;
    constexpr auto dfb_gamma = dfb::gamma;
    constexpr auto dfb_xmm = dfb::xmm;  // y, the whole row, between pass A and pass B
#else
    constexpr bool do_gamma = false;
    constexpr auto dfb_gamma = dfb_in;  // unused
    constexpr auto dfb_xmm = dfb_in;    // unused
#endif
#ifdef FUSE_BETA
    constexpr bool do_beta = true;
    constexpr auto dfb_beta = dfb::beta;
    constexpr auto dfb_betat = dfb::betat;  // beta, whole tiles, the whole row, for the whole kernel
#else
    constexpr bool do_beta = false;
    constexpr auto dfb_beta = dfb_in;   // unused
    constexpr auto dfb_betat = dfb_in;  // unused
#endif

    // One object per buffer for the whole kernel (Quasar drains on ~DataflowBuffer, so no locals).
    DataflowBuffer in(dfb_in);
    DataflowBuffer pstat(dfb_pstat);
    DataflowBuffer pall(dfb_pall);
    DataflowBuffer ex(dfb_ex);
    DataflowBuffer ex2pe(dfb_ex2pe);
    DataflowBuffer tmp(dfb_tmp);
    DataflowBuffer shift(dfb_shift);
    DataflowBuffer xmm(dfb_xmm);
    DataflowBuffer out(dfb_out);
    DataflowBuffer gamma(dfb_gamma);
    DataflowBuffer beta(dfb_beta);
    DataflowBuffer betat(dfb_betat);

    constexpr uint32_t dst0 = 0;
    constexpr uint32_t input_dst = 0;
    constexpr uint32_t mean_dst = 1;
    constexpr uint32_t var_dst = 2;

    // No reciprocal lookup table (size 0): the LLK calculates each 1 / N with SFPU instructions.
    static constexpr std::array<uint32_t, 0> no_lut{};

    // Source tile of processing position q (shared with the reader and writer).
    [[maybe_unused]] constexpr auto src_of = qsr_layernorm::src_of<Wt, tail>;

    // Every NEO works on every row of the node.
    const uint32_t rounds = NCHt;
    static_assert(C >= 2 && C <= 4, "the combine uses one DST tile per NEO");
    constexpr uint32_t inv_c_bits = __builtin_bit_cast(uint32_t, 1.0f / static_cast<float>(C));

    compute_kernel_hw_startup(dfb_in, dfb_ex);

    // Aim the packer (once per stage), then pack blocks without re-aiming.
    auto pack_target = [&](uint32_t dst_dfb) __attribute__((always_inline)) {
        pack_reconfig_data_format(dst_dfb);
        pack_init(dst_dfb);  // BFD destination is baked at pack_init, not by the format reconfig
    };
    auto pack_block = [&](uint32_t dst_dfb, auto& dst_obj, uint32_t nb) __attribute__((always_inline)) {
        const auto nb16 = static_cast<uint16_t>(nb);
        dst_obj.reserve_back(nb16);
        tile_regs_wait();
        for (uint32_t i = 0; i < nb; ++i) {
            pack_tile(i, dst_dfb);
        }
        tile_regs_release();
        dst_obj.push_back(nb16);
    };
    // Pack DST tile 0 as the one tile of a single-tile ring.
    auto pack_one = [&](uint32_t dst_dfb, auto& dst_obj) __attribute__((always_inline)) {
        pack_target(dst_dfb);
        pack_block(dst_dfb, dst_obj, 1);
    };

    // ---------------------------------------------------------------------- once: beta as whole tiles
    if constexpr (do_beta) {
        reconfig_data_format_srca(dfb_beta);
        unary_bcast_init<BroadcastType::ROW>(dfb_beta);
        pack_target(dfb_betat);
        for (uint32_t p = 0; p < Wt; p += blk) {
            tile_regs_acquire();
            beta.wait_front(static_cast<uint16_t>(blk));
            for (uint32_t i = 0; i < blk; ++i) {
                unary_bcast<BroadcastType::ROW>(dfb_beta, i /*itile*/, i);
            }
            beta.pop_front(static_cast<uint16_t>(blk));
            tile_regs_commit();
            pack_block(dfb_betat, betat, blk);
        }
        betat.wait_front(static_cast<uint16_t>(Wt));
    }

    for (uint32_t round = 0; round < rounds; ++round) {
        // ------------------------------------------------------------------ pass 1: Welford stats, rstd
        reconfig_data_format_srca(dfb_in);
        transpose_init(dfb_in);
        welford_init();  // ClearStats: fresh mean / M2 for this row

        tile_regs_acquire();
        uint32_t n = 0;  // samples consumed so far along W (indexes the LLK's 1/(n+1))

        // The row arrives in chunks of `tail` tiles (one DM0 ISR credit batch): wait for a chunk, fold its
        // tiles, release it. The last chunk is not released: it stays resident for pass A.
        for (uint32_t c = 0; c < Wt; c += tail) {
            in.wait_front(static_cast<uint16_t>(tail));
            for (uint32_t j = 0; j < tail; ++j) {
                transpose_tile(dfb_in, j /*itile*/, input_dst);
                const uint32_t rows = (c + j == Wt - 1) ? last_tile_rows : tile_width;
                if (rows == tile_width) {
                    welford_update<0 /*reciprocal_size*/>(input_dst, n /*start_idx*/, no_lut);
                } else {
                    welford_update_rows<0 /*reciprocal_size*/>(
                        input_dst, n /*start_idx*/, 0 /*start_row*/, rows, no_lut);
                }
                n += rows;
            }
            if (c + tail < Wt) {
                in.pop_front(static_cast<uint16_t>(tail));
            }
        }

        // This NEO's mean / var -> row 0 of mean_dst / var_dst (scale 1 / its sample count), rotated into
        // column 0, and out to the relay.
        welford_finalize_to_row<0 /*reciprocal_size*/>(mean_dst, W - 1 /*scale_idx*/, no_lut);
        transpose_dest_init<DST_ACCUM_MODE>(dfb_in);
        transpose_dest<DST_ACCUM_MODE>(mean_dst);
        transpose_dest<DST_ACCUM_MODE>(var_dst);
        tile_regs_commit();
        pstat.reserve_back(2);
        tile_regs_wait();
        pack_target(dfb_pstat);
        pack_tile(mean_dst, dfb_pstat);
        pack_tile(var_dst, dfb_pstat);
        tile_regs_release();
        pstat.push_back(2);

        // ------------------------------------------------------------------ combine the NEOs' statistics
        // dfb::pall has one cursor and one credit counter per relaying hart, and each pop moves on to the next
        // hart: NEO t's mean and var are entries 0 and 1 at hart t's cursor, reachable only on its turn. So the
        // NEOs are folded one at a time, relative to NEO 0's mean so that nothing cancels:
        //   d_t = mean_t - mean_0      mean = mean_0 + avg(d_t)
        //   var = avg(var_t) + avg(d_t^2) - avg(d_t)^2
        // DST: [0] mean_0, then mean   [1] sum of var_t + d_t^2, then var, then rstd   [2] d_t   [3] sum of d_t
        tile_regs_acquire();
        reconfig_data_format_srca(dfb_pall);
        pall.wait_front(2);
        copy_init(dfb_pall);
        copy_tile(dfb_pall, 0 /*itile*/, 0 /*idst*/);  // mean_0
        copy_tile(dfb_pall, 1 /*itile*/, 1 /*idst*/);  // var_0
        pall.pop_front(2);
        sub_binary_tile_init();
        sub_binary_tile(0, 0, 3);  // sum of d_t starts at 0
        for (uint32_t t = 1; t < C; ++t) {
            pall.wait_front(2);
            copy_init(dfb_pall);
            copy_tile(dfb_pall, 0 /*itile*/, 2 /*idst*/);  // mean_t
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_pall);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_pall, 1 /*itile*/, 1 /*idst*/);
            pall.pop_front(2);
            sub_binary_tile_init();
            sub_binary_tile(2, 0, 2);  // d_t
            add_binary_tile_init();
            add_binary_tile(3, 2, 3);
            mul_binary_tile_init();
            mul_binary_tile(2, 2, 2);  // d_t^2
            add_binary_tile_init();
            add_binary_tile(1, 2, 1);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(3, inv_c_bits);  // avg(d_t)
        mul_unary_tile(1, inv_c_bits);  // avg(var_t + d_t^2)
        add_binary_tile_init();
        add_binary_tile(0, 3, 0);  // mean
        mul_binary_tile_init();
        mul_binary_tile(3, 3, 3);
        sub_binary_tile_init();
        sub_binary_tile(1, 3, 1);  // var
        binop_with_scalar_tile_init();
        add_unary_tile(1, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(1);
        tile_regs_commit();

        ex.reserve_back(1);
        ex2pe.reserve_back(1);
        tile_regs_wait();
        pack_target(dfb_ex);
        pack_tile(0, dfb_ex);
        pack_target(dfb_ex2pe);
        pack_tile(1, dfb_ex2pe);
        tile_regs_release();
        ex.push_back(1);
        ex2pe.push_back(1);
        // ------------------------------------------------------------------ shift = mean * rstd, a whole tile
        ex.wait_front(1);
        ex2pe.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format(dfb_ex, dfb_ex2pe);
        mul_init(dfb_ex, dfb_ex2pe);
        mul_tiles(dfb_ex, dfb_ex2pe, 0 /*itile0*/, 0 /*itile1*/, dst0);
        tile_regs_commit();
        ex.pop_front(1);
        pack_one(dfb_tmp, tmp);

        tmp.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(dfb_tmp);
        unary_bcast_init<BroadcastType::COL>(dfb_tmp);
        unary_bcast<BroadcastType::COL>(dfb_tmp, 0 /*itile*/, dst0);
        tile_regs_commit();
        tmp.pop_front(1);
        pack_one(dfb_shift, shift);
        shift.wait_front(1);
        // ------------------------------------------------------------------ pass A: y = x * rstd - shift
        // x unpacks to SrcA; rstd, shift (and beta's tiles when they are added here) share one format and
        // unpack to SrcB, the dest-reuse ops moving DST to SrcA: no format change inside the pass.
        reconfig_data_format(dfb_in, dfb_ex2pe);
        if constexpr (do_gamma) {
            pack_target(dfb_xmm);
        } else {
            pack_target(dfb_out);
        }
        for (uint32_t c = 0; c < Wt; c += tail) {
            in.wait_front(static_cast<uint16_t>(tail));  // one chunk: the resident tail, then each reloaded batch
            for (uint32_t b = 0; b < tail; b += blk) {
                tile_regs_acquire();
                mul_bcast_cols_init(dfb_in, dfb_ex2pe);
                for (uint32_t i = 0; i < blk; ++i) {
                    mul_tiles_bcast_cols(dfb_in, dfb_ex2pe, b + i /*itile0*/, 0 /*itile1*/, i);
                }
                sub_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_shift);
                for (uint32_t i = 0; i < blk; ++i) {
                    sub_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_shift, 0 /*itile*/, i);
                }
                if constexpr (do_beta && !do_gamma) {
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_betat);
                    for (uint32_t i = 0; i < blk; ++i) {
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                            dfb_betat, src_of(c + b + i) /*itile*/, i);
                    }
                }
                tile_regs_commit();
                if constexpr (do_gamma) {
                    pack_block(dfb_xmm, xmm, blk);
                } else {
                    pack_block(dfb_out, out, blk);
                }
            }
            in.pop_front(static_cast<uint16_t>(tail));
        }
        ex2pe.pop_front(1);
        shift.pop_front(1);

        // ------------------------------------------------------------------ pass B: out = y * gamma [+ beta]
        // y unpacks to SrcA; gamma and beta's tiles share one format and unpack to SrcB.
        if constexpr (do_gamma) {
            xmm.wait_front(static_cast<uint16_t>(Wt));
            reconfig_data_format(dfb_xmm, dfb_gamma);
            pack_target(dfb_out);
            for (uint32_t p = 0; p < Wt; p += blk) {
                tile_regs_acquire();
                mul_bcast_rows_init(dfb_xmm, dfb_gamma);
                gamma.wait_front(static_cast<uint16_t>(blk));
                for (uint32_t i = 0; i < blk; ++i) {
                    mul_tiles_bcast_rows(dfb_xmm, dfb_gamma, i /*itile0*/, i /*itile1*/, i);
                }
                gamma.pop_front(static_cast<uint16_t>(blk));
                xmm.pop_front(static_cast<uint16_t>(blk));
                if constexpr (do_beta) {
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_betat);
                    for (uint32_t i = 0; i < blk; ++i) {
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                            dfb_betat, src_of(p + i) /*itile*/, i);
                    }
                }
                tile_regs_commit();
                pack_block(dfb_out, out, blk);
            }
        }
    }
    if constexpr (do_beta) {
        betat.pop_front(static_cast<uint16_t>(Wt));
    }
}
