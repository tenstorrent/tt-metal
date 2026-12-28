// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar layer_norm, standard Welford statistics, fused normalise + affine.
//
// Same threading, dfb::in window and reader / writer contract as layernorm_welford.cpp (read that file's
// header for those). What differs is pass 2: a tile is unpacked once and packed once per stage pair instead of
// once per arithmetic step, by letting the second step of each pair take its first operand from DEST.
//
// Per tile-row:
//   pass 1 : Welford over the row as it arrives -> mean (column), var (column); in the same DEST pass
//            rstd = rsqrt(var + eps), with eps a runtime arg, so no eps tile and no var ring.
//   shift  : shift = mean * rstd, broadcast to a whole tile once per row (a dest-reuse operand cannot be
//            broadcast on Quasar).
//   pass A : y   = x * rstd (column broadcast) - shift (dest reuse)            [+ beta when there is no gamma]
//   pass B : out = y * gamma (row broadcast)   [+ beta (dest reuse)]           only with gamma
// beta is broadcast to whole tiles once per kernel (dfb::betat, Wt tiles per NEO) for the same reason.
// Pass A runs over the whole row, then pass B: dfb::xmm holds the row between them, so the pack target and the
// operand formats are set once per pass per row. The two op inits of a pass alternate per block.
//
// Reader contract (dfb::in)    : as layernorm_welford.cpp.
// Reader contract (dfb::gamma) : per row, Wt tiles in processing order.
// Reader contract (dfb::beta)  : Wt tiles in tile order, once per kernel.
// Writer contract (dfb::out)   : per row, Wt tiles in processing order.
//
// Compile-time args: Wt, W, cb_length, tail, block_size, compute_threads   Runtime args: NCHt, eps
// Defines: FUSE_GAMMA, FUSE_BETA, FUSED
#ifdef RMSNORM
// RMSNORM: y = x * rsqrt(mean(x^2) + eps) [* gamma] [+ beta], no mean. Pass 1 is a sum of squares in the vector
// unit (rmsnorm_sumsq.hpp) scaled by the compile-time 1 / W; there is no shift stage and pass A is the column
// broadcast multiply alone. dfb::ex, dfb::tmp and dfb::shift are not used.
#endif

#include <array>
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/transpose.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/welford.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/experimental/quasar/layernorm/device/kernels/layernorm_welford_common.hpp"
#ifdef RMSNORM
#include "ttnn/operations/experimental/quasar/layernorm/device/kernels/rmsnorm_sumsq.hpp"
#endif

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
#ifndef RMSNORM
    constexpr auto dfb_ex = dfb::ex;        // mean, column-oriented
#endif
    constexpr auto dfb_ex2pe = dfb::ex2pe;  // rstd = 1/sqrt(var + eps), column-oriented
#ifndef RMSNORM
    constexpr auto dfb_tmp = dfb::tmp;      // mean * rstd, column-oriented
    constexpr auto dfb_shift = dfb::shift;  // mean * rstd, a whole tile
#endif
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
#ifndef RMSNORM
    DataflowBuffer ex(dfb_ex);
#endif
    DataflowBuffer ex2pe(dfb_ex2pe);
#ifndef RMSNORM
    DataflowBuffer tmp(dfb_tmp);
    DataflowBuffer shift(dfb_shift);
#endif
    DataflowBuffer xmm(dfb_xmm);
    DataflowBuffer out(dfb_out);
    DataflowBuffer gamma(dfb_gamma);
    DataflowBuffer beta(dfb_beta);
    DataflowBuffer betat(dfb_betat);

    constexpr uint32_t dst0 = 0;
    constexpr uint32_t input_dst = 0;
#ifndef RMSNORM
    constexpr uint32_t mean_dst = 1;
#endif
    constexpr uint32_t var_dst = 2;

#ifndef RMSNORM
    // No reciprocal lookup table (size 0): the LLK calculates each 1 / N with SFPU instructions.
    static constexpr std::array<uint32_t, 0> no_lut{};
#endif

    // Source tile of processing position q (shared with the reader and writer).
    [[maybe_unused]] constexpr auto src_of = qsr_layernorm::src_of<Wt, tail>;

    // Every NEO runs the same number of rounds: the host deals rows in groups of C.
    const uint32_t rounds = NCHt / C;

#ifdef RMSNORM
    compute_kernel_hw_startup(dfb_in, dfb_ex2pe);
#else
    compute_kernel_hw_startup(dfb_in, dfb_ex);
#endif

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
#ifdef RMSNORM
        // ------------------------------------------------------------------ pass 1: mean of squares, rstd
        reconfig_data_format_srca(dfb_in);
        transpose_init(dfb_in);
        rmsnorm_sumsq::init();  // fresh sums for this row

        tile_regs_acquire();

        // The row arrives in chunks of `tail` tiles (one DM0 ISR credit batch): wait for a chunk, fold its
        // tiles, release it. The last chunk is not released: it stays resident for pass A.
        for (uint32_t c = 0; c < Wt; c += tail) {
            in.wait_front(static_cast<uint16_t>(tail));
            for (uint32_t j = 0; j < tail; ++j) {
                transpose_tile(dfb_in, j /*itile*/, input_dst);
                if (c + j == Wt - 1 && last_tile_rows != tile_width) {
                    rmsnorm_sumsq::update_rows(input_dst, last_tile_rows);
                } else {
                    rmsnorm_sumsq::update(input_dst);
                }
            }
            if (c + tail < Wt) {
                in.pop_front(static_cast<uint16_t>(tail));
            }
        }

        // mean of squares -> row 0 of var_dst, rotated into column 0 so the FPU ops can column-broadcast it;
        // then rstd = rsqrt(mean of squares + eps) in place.
        rmsnorm_sumsq::finalize_to_row<W>(var_dst);
        transpose_dest_init<DST_ACCUM_MODE>(dfb_in);
        transpose_dest<DST_ACCUM_MODE>(var_dst);
        binop_with_scalar_tile_init();
        add_unary_tile(var_dst, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(var_dst);
        tile_regs_commit();

        ex2pe.reserve_back(1);
        tile_regs_wait();
        pack_target(dfb_ex2pe);
        pack_tile(var_dst, dfb_ex2pe);
        tile_regs_release();
        ex2pe.push_back(1);
        ex2pe.wait_front(1);

#else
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

        // mean / var -> row 0 of mean_dst / var_dst (scale 1/W), rotated into column 0 so the FPU ops can
        // column-broadcast them; then rstd = rsqrt(var + eps) in place.
        welford_finalize_to_row<0 /*reciprocal_size*/>(mean_dst, W - 1 /*scale_idx*/, no_lut);
        transpose_dest_init<DST_ACCUM_MODE>(dfb_in);
        transpose_dest<DST_ACCUM_MODE>(mean_dst);
        transpose_dest<DST_ACCUM_MODE>(var_dst);
        binop_with_scalar_tile_init();
        add_unary_tile(var_dst, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(var_dst);
        tile_regs_commit();

        ex.reserve_back(1);
        ex2pe.reserve_back(1);
        tile_regs_wait();
        pack_target(dfb_ex);
        pack_tile(mean_dst, dfb_ex);
        pack_target(dfb_ex2pe);
        pack_tile(var_dst, dfb_ex2pe);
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

#endif
#ifdef RMSNORM
        // ------------------------------------------------------------------ pass A: y = x * rstd
        // x unpacks to SrcA; rstd (and beta's tiles when they are added here) share one format and unpack to
        // SrcB: no format change inside the pass. The multiply is set up once per row unless the beta add
        // alternates with it.
        constexpr bool one_op = do_gamma || !do_beta;
        if constexpr (one_op) {
            mul_bcast_cols_init(dfb_in, dfb_ex2pe);
        }
#else
        // ------------------------------------------------------------------ pass A: y = x * rstd - shift
        // x unpacks to SrcA; rstd, shift (and beta's tiles when they are added here) share one format and
        // unpack to SrcB, the dest-reuse ops moving DST to SrcA: no format change inside the pass.
#endif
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
#ifdef RMSNORM
                if constexpr (!one_op) {
                    mul_bcast_cols_init(dfb_in, dfb_ex2pe);
                }
#else
                mul_bcast_cols_init(dfb_in, dfb_ex2pe);
#endif
                for (uint32_t i = 0; i < blk; ++i) {
                    mul_tiles_bcast_cols(dfb_in, dfb_ex2pe, b + i /*itile0*/, 0 /*itile1*/, i);
                }
#ifndef RMSNORM
                sub_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_shift);
                for (uint32_t i = 0; i < blk; ++i) {
                    sub_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_shift, 0 /*itile*/, i);
                }
#endif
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
#ifndef RMSNORM
        shift.pop_front(1);
#endif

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
