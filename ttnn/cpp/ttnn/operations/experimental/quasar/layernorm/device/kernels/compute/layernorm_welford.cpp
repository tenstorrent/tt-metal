// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar layer_norm, standard Welford, sliding-window two-pass compute.
//
// Threading: the kernel runs on C NEOs (num_threads = C). NEO t owns tile-rows t, t+C, ... of the
// node's NCHt rows. The host deals rows in groups of C, so NCHt is a multiple of C and every NEO runs
// rounds = NCHt / C rows of its own: all NEOs, reader harts and writer harts stay in lock-step on the STRIDED
// rings without any NEO repeating another's row.
//
// Per tile-row:
//
//   Pass 1 (statistics): the reader streams the Wt tiles of the row through dfb::in, whose per-NEO capacity
//   is `cb_length` tiles (the window). Each tile is transposed into DST and fed to the Welford LLK (mean / M2
//   live in SFPU registers across the row). The first `Wt - tail` tiles are popped as consumed; the last
//   `tail` tiles (host compile-time arg, = cb_length / 2) are NOT popped and stay resident in the window. The
//   tail is half the window so the reader always has a double-buffer half free for the DM0 ISR credit batch.
//   The host picks a divisor of Wt (a few tiles, or the whole row when many nodes are active and it fits L1,
//   so nothing is read twice), which keeps every ring's per-row stream a whole number of credit batches.
//
//   Pass 2 (normalize + affine): stats are finalised to mean / rstd column tiles. The resident tail is
//   normalised first (it is at the front of the FIFO), then the reader re-sends ("reloads") tiles
//   [0, Wt - tail) and those follow. Processing order for the row is
//       p = 0..Wt-1  ->  source tile index  src(p) = (Wt - tail + p) % Wt
//   and dfb::out receives output tiles in that order. The writer maps p -> src(p) when it writes, and the
//   reader streams gamma / beta tiles in that order too (one tile per processed tile, popped by compute).
//
// Ring access on Quasar: the rings shared with other NEOs are STRIDED (stride C). Tile indices passed to the
// unpack (unary and binary) and pack calls count this NEO's tiles, so pass 1 indexes the resident tail by j.
// Every ring is waited on and popped a
// chunk at a time (a credit batch of dfb::in, a block of the others, the whole row of dfb::xmm per stage), never
// a single tile.
//
// Reader contract (dfb::in, per row):   push tiles 0..Wt-1, then push tiles 0..Wt-tail-1 again.
// Reader contract (dfb::eps):           push 1 bf16 column-scalar tile of eps per NEO, once per kernel.
// Reader contract (dfb::gamma / beta):  per row, Wt tiles in processing order (if FUSE_GAMMA / FUSE_BETA).
// Writer contract (dfb::out):           per row, Wt tiles arrive in processing order.
//
// Compile-time args: Wt, W, cb_length, tail, block_size, compute_threads   Runtime args: NCHt
// Defines:           FUSE_GAMMA, FUSE_BETA (gate the dfb::gamma / dfb::beta bindings),
//                    XMM_ROW (dfb::xmm holds a whole row: pass 2 runs stage by stage, see below)
//
// Notes:
//  * No reciprocal lookup table: reciprocal_size = 0 makes the Welford LLK calculate each 1 / N in the vector
//    unit (integer N -> SFPCAST -> SFPNONLINEAR reciprocal).
//  * transpose_tile on Quasar does not support fp32 unpack-to-dest (tt-llk#1559), so dfb::in must be a
//    16-bit format on Quasar for now.
//  * On Quasar the pack destination is baked at pack_init; every pack-target switch re-inits.
#ifdef RMSNORM
//
// RMSNORM: y = x * rsqrt(mean(x^2) + eps) [* gamma] [+ beta], no mean. Pass 1 is a sum of squares in the vector
// unit (rmsnorm_sumsq.hpp) scaled by the compile-time 1 / W; pass 2 has no x - mean stage, its first stage is
// x * rstd straight from dfb::in. dfb::ex is not used; dfb::xmm carries data only with gamma or beta.
#endif

#include <array>
#include <cstdint>
#include <type_traits>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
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
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t W = get_arg(args::W);
    constexpr uint32_t cb_length = get_arg(args::cb_length);  // dfb::in capacity per NEO, in tiles
    constexpr uint32_t tail = get_arg(args::tail);            // window tail resident between the passes
    constexpr uint32_t blk = get_arg(args::block_size);       // pass-2 block (tiles per DST acquire)
    constexpr uint32_t C = get_arg(args::compute_threads);    // NEOs sharing this node

    constexpr uint32_t tile_width = 32;
    static_assert(Wt > 0 && cb_length > 0 && blk > 0 && C > 0, "bad geometry");
    static_assert(cb_length % 2 == 0, "window must split into two ISR credit halves");
    static_assert(tail == cb_length / 2 && tail <= Wt && Wt % tail == 0, "tail must be half the window and divide Wt");
    static_assert(tail % blk == 0, "pass-2 blocks must tile the resident tail");
    static_assert(blk <= 4, "pass-2 block is limited by DST capacity (4 fp32 tiles in SyncHalf)");

    // Valid columns in the last tile of the row (rows after the transpose).
    constexpr uint32_t last_tile_rows = (W % tile_width) == 0 ? tile_width : W % tile_width;

    constexpr auto dfb_in = dfb::in;
    constexpr auto dfb_eps = dfb::eps;
#ifndef RMSNORM
    constexpr auto dfb_ex = dfb::ex;        // mean, column-oriented
#endif
    constexpr auto dfb_ex2 = dfb::ex2;      // var, column-oriented
    constexpr auto dfb_ex2pe = dfb::ex2pe;  // rstd = 1/sqrt(var + eps), column-oriented
    constexpr auto dfb_xmm = dfb::xmm;      // normalise / affine intermediate
    constexpr auto dfb_out = dfb::out;
#ifdef FUSE_GAMMA
    constexpr bool do_gamma = true;
    constexpr auto dfb_gamma = dfb::gamma;
#else
    constexpr bool do_gamma = false;
    constexpr auto dfb_gamma = dfb_in;  // unused
#endif
#ifdef FUSE_BETA
    constexpr bool do_beta = true;
    constexpr auto dfb_beta = dfb::beta;
#else
    constexpr bool do_beta = false;
    constexpr auto dfb_beta = dfb_in;  // unused
#endif

    // One object per buffer for the whole kernel (Quasar drains on ~DataflowBuffer, so no locals).
    DataflowBuffer in(dfb_in);
    DataflowBuffer eps(dfb_eps);
#ifndef RMSNORM
    DataflowBuffer ex(dfb_ex);
#endif
    DataflowBuffer ex2(dfb_ex2);
    DataflowBuffer ex2pe(dfb_ex2pe);
    DataflowBuffer xmm(dfb_xmm);
    DataflowBuffer out(dfb_out);
    DataflowBuffer gamma(dfb_gamma);
    DataflowBuffer beta(dfb_beta);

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

    // Every NEO runs the same number of rounds (see header).
    const uint32_t rounds = NCHt / C;

#ifdef RMSNORM
    compute_kernel_hw_startup(dfb_in, dfb_ex2);
#else
    compute_kernel_hw_startup(dfb_in, dfb_ex);
#endif
    eps.wait_front(1);  // pushed once by the reader, popped after its last use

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
    // Pack a pass-2 stage result: into dfb::xmm when another stage follows, else straight to dfb::out.
    auto pack_stage = [&](auto to_xmm, uint32_t nb) __attribute__((always_inline)) {
        if constexpr (decltype(to_xmm)::value) {
            pack_batch(dfb_xmm, xmm, nb);
        } else {
            pack_batch(dfb_out, out, nb);
        }
    };

    // XMM_ROW helpers: aim the packer once per stage (pack_target), then pack blocks without re-aiming.
    [[maybe_unused]] auto pack_target = [&](uint32_t dst_dfb) __attribute__((always_inline)) {
        pack_reconfig_data_format(dst_dfb);
        pack_init(dst_dfb);  // BFD destination is baked at pack_init, not by the format reconfig
    };
    [[maybe_unused]] auto pack_block = [&](uint32_t dst_dfb, auto& dst_obj, uint32_t nb)
                                           __attribute__((always_inline)) {
                                               const auto nb16 = static_cast<uint16_t>(nb);
                                               dst_obj.reserve_back(nb16);
                                               tile_regs_wait();
                                               for (uint32_t i = 0; i < nb; ++i) {
                                                   pack_tile(i, dst_dfb);
                                               }
                                               tile_regs_release();
                                               dst_obj.push_back(nb16);
                                           };
    [[maybe_unused]] auto stage_target = [&](auto to_xmm) __attribute__((always_inline)) {
        if constexpr (decltype(to_xmm)::value) {
            pack_target(dfb_xmm);
        } else {
            pack_target(dfb_out);
        }
    };
    [[maybe_unused]] auto stage_pack = [&](auto to_xmm, uint32_t nb) __attribute__((always_inline)) {
        if constexpr (decltype(to_xmm)::value) {
            pack_block(dfb_xmm, xmm, nb);
        } else {
            pack_block(dfb_out, out, nb);
        }
    };

    for (uint32_t round = 0; round < rounds; ++round) {
#ifdef RMSNORM
        // ------------------------------------------------------------------ pass 1: mean of squares
        reconfig_data_format_srca(dfb_in);
        transpose_init(dfb_in);
        rmsnorm_sumsq::init();  // fresh sums for this row

        tile_regs_acquire();

        // The row arrives in chunks of `tail` tiles (one DM0 ISR credit batch): wait for a chunk, fold its
        // tiles, release it. The last chunk is not released: it stays resident for pass 2.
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

        // mean of squares -> row 0 of var_dst, then rotate into column 0 so the pass-2 FPU ops can
        // column-broadcast it.
        rmsnorm_sumsq::finalize_to_row<W>(var_dst);
        transpose_dest_init<DST_ACCUM_MODE>(dfb_in);
        transpose_dest<DST_ACCUM_MODE>(var_dst);
        tile_regs_commit();

        ex2.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(dfb_ex2);
        pack_init(dfb_ex2);
        pack_tile(var_dst, dfb_ex2);
        tile_regs_release();
        ex2.push_back(1);

#else
        // ------------------------------------------------------------------ pass 1: Welford stats
        reconfig_data_format_srca(dfb_in);
        transpose_init(dfb_in);
        welford_init();  // ClearStats: fresh mean / M2 for this row

        tile_regs_acquire();
        uint32_t n = 0;  // samples consumed so far along W (indexes the LLK's 1/(n+1))

        // The row arrives in chunks of `tail` tiles (one DM0 ISR credit batch): wait for a chunk, fold its
        // tiles, release it. The last chunk is not released: it stays resident for pass 2.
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

        // mean / var -> row 0 of mean_dst / var_dst (scale 1/W), then rotate into column 0 so the
        // pass-2 FPU ops can column-broadcast them.
        welford_finalize_to_row<0 /*reciprocal_size*/>(mean_dst, W - 1 /*scale_idx*/, no_lut);
        transpose_dest_init<DST_ACCUM_MODE>(dfb_in);
        transpose_dest<DST_ACCUM_MODE>(mean_dst);
        transpose_dest<DST_ACCUM_MODE>(var_dst);
        tile_regs_commit();

        ex.reserve_back(1);
        ex2.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(dfb_ex);
        pack_init(dfb_ex);
        pack_tile(mean_dst, dfb_ex);
        pack_reconfig_data_format(dfb_ex2);
        pack_init(dfb_ex2);
        pack_tile(var_dst, dfb_ex2);
        tile_regs_release();
        ex.push_back(1);
        ex2.push_back(1);

#endif
        // rstd = rsqrt(var + eps)
        ex2.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format(dfb_ex2, dfb_eps);
        add_init(dfb_ex2, dfb_eps);
        add_tiles(dfb_ex2, dfb_eps, 0 /*itile0*/, 0 /*itile1*/, dst0);
        rsqrt_tile_init();
        rsqrt_tile(dst0);
        tile_regs_commit();
        ex2.pop_front(1);
        if (round == rounds - 1) {
            eps.pop_front(1);  // last use: release it before the pass-2 waits so the reader's drain can finish
        }
        pack_batch(dfb_ex2pe, ex2pe, 1);

        // ------------------------------------------------------------ pass 2: normalise + affine
        // FIFO order is [tail tiles..., reloaded head tiles...]; blocks just walk it.

#ifndef RMSNORM
        ex.wait_front(1);
#endif
        ex2pe.wait_front(1);

#ifdef XMM_ROW
        // One stage at a time over the whole row: dfb::xmm holds the row, so the operand formats, the op and
        // the pack destination are set once per stage per row, not once per block. Operands are waited on
        // and popped a block at a time.
#ifdef RMSNORM
        // norm = x * rstd   -> xmm if gamma / beta follow, else straight to out
        reconfig_data_format(dfb_in, dfb_ex2pe);
        mul_bcast_cols_init(dfb_in, dfb_ex2pe);
        stage_target(std::bool_constant<(do_gamma || do_beta)>{});
        for (uint32_t c = 0; c < Wt; c += tail) {
            in.wait_front(static_cast<uint16_t>(tail));  // one chunk: the resident tail, then each reloaded batch
            for (uint32_t b = 0; b < tail; b += blk) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < blk; ++i) {
                    mul_tiles_bcast_cols(dfb_in, dfb_ex2pe, b + i /*itile0*/, 0 /*itile1*/, i);
                }
                tile_regs_commit();
                stage_pack(std::bool_constant<(do_gamma || do_beta)>{}, blk);
            }
            in.pop_front(static_cast<uint16_t>(tail));
        }

#else
        // xmm = x - mean
        reconfig_data_format(dfb_in, dfb_ex);
        sub_bcast_cols_init(dfb_in, dfb_ex);
        pack_target(dfb_xmm);
        for (uint32_t c = 0; c < Wt; c += tail) {
            in.wait_front(static_cast<uint16_t>(tail));  // one chunk: the resident tail, then each reloaded batch
            for (uint32_t b = 0; b < tail; b += blk) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < blk; ++i) {
                    sub_tiles_bcast_cols(dfb_in, dfb_ex, b + i /*itile0*/, 0 /*itile1*/, i);
                }
                tile_regs_commit();
                pack_block(dfb_xmm, xmm, blk);
            }
            in.pop_front(static_cast<uint16_t>(tail));
        }

        // norm = xmm * rstd   -> xmm again if gamma / beta follow, else straight to out
        reconfig_data_format(dfb_xmm, dfb_ex2pe);
        mul_bcast_cols_init(dfb_xmm, dfb_ex2pe);
        stage_target(std::bool_constant<(do_gamma || do_beta)>{});
        // dfb::xmm holds the whole row from the previous stage: one wait per stage. Each block is popped as
        // it is consumed, which makes room for the block this stage packs back.
        xmm.wait_front(static_cast<uint16_t>(Wt));
        for (uint32_t p = 0; p < Wt; p += blk) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < blk; ++i) {
                mul_tiles_bcast_cols(dfb_xmm, dfb_ex2pe, i /*itile0*/, 0 /*itile1*/, i);
            }
            xmm.pop_front(static_cast<uint16_t>(blk));
            tile_regs_commit();
            stage_pack(std::bool_constant<(do_gamma || do_beta)>{}, blk);
        }

#endif
        // * gamma  (row-broadcast)
        if constexpr (do_gamma) {
            reconfig_data_format(dfb_xmm, dfb_gamma);
            mul_bcast_rows_init(dfb_xmm, dfb_gamma);
            stage_target(std::bool_constant<do_beta>{});
            xmm.wait_front(static_cast<uint16_t>(Wt));
            for (uint32_t p = 0; p < Wt; p += blk) {
                tile_regs_acquire();
                gamma.wait_front(static_cast<uint16_t>(blk));
                for (uint32_t i = 0; i < blk; ++i) {
                    mul_tiles_bcast_rows(dfb_xmm, dfb_gamma, i /*itile0*/, i /*itile1*/, i);
                }
                gamma.pop_front(static_cast<uint16_t>(blk));
                xmm.pop_front(static_cast<uint16_t>(blk));
                tile_regs_commit();
                stage_pack(std::bool_constant<do_beta>{}, blk);
            }
        }

        // + beta  (row-broadcast)
        if constexpr (do_beta) {
            reconfig_data_format(dfb_xmm, dfb_beta);
            add_bcast_rows_init(dfb_xmm, dfb_beta);
            pack_target(dfb_out);
            xmm.wait_front(static_cast<uint16_t>(Wt));
            for (uint32_t p = 0; p < Wt; p += blk) {
                tile_regs_acquire();
                beta.wait_front(static_cast<uint16_t>(blk));
                for (uint32_t i = 0; i < blk; ++i) {
                    add_tiles_bcast_rows(dfb_xmm, dfb_beta, i /*itile0*/, i /*itile1*/, i);
                }
                beta.pop_front(static_cast<uint16_t>(blk));
                xmm.pop_front(static_cast<uint16_t>(blk));
                tile_regs_commit();
                pack_block(dfb_out, out, blk);
            }
        }
#else
        // dfb::xmm holds only two blocks: every block runs all its stages before the next block starts.
        for (uint32_t p = 0; p < Wt; p += blk) {
            const uint32_t nb = (Wt - p) < blk ? (Wt - p) : blk;

#ifdef RMSNORM
            // norm = x * rstd   -> xmm if gamma/beta follow, else straight to out
            tile_regs_acquire();
            reconfig_data_format(dfb_in, dfb_ex2pe);
            mul_bcast_cols_init(dfb_in, dfb_ex2pe);
            in.wait_front(static_cast<uint16_t>(nb));
            for (uint32_t i = 0; i < nb; ++i) {
                mul_tiles_bcast_cols(dfb_in, dfb_ex2pe, i /*itile0*/, 0 /*itile1*/, i);
            }
            in.pop_front(static_cast<uint16_t>(nb));
            tile_regs_commit();
            pack_stage(std::bool_constant<(do_gamma || do_beta)>{}, nb);

#else
            // xmm = x - mean
            tile_regs_acquire();
            reconfig_data_format(dfb_in, dfb_ex);
            sub_bcast_cols_init(dfb_in, dfb_ex);
            in.wait_front(static_cast<uint16_t>(nb));
            for (uint32_t i = 0; i < nb; ++i) {
                sub_tiles_bcast_cols(dfb_in, dfb_ex, i /*itile0*/, 0 /*itile1*/, i);
            }
            in.pop_front(static_cast<uint16_t>(nb));
            tile_regs_commit();
            pack_batch(dfb_xmm, xmm, nb);

            // norm = xmm * rstd   -> xmm again if gamma/beta follow, else straight to out
            tile_regs_acquire();
            reconfig_data_format(dfb_xmm, dfb_ex2pe);
            mul_bcast_cols_init(dfb_xmm, dfb_ex2pe);
            xmm.wait_front(static_cast<uint16_t>(nb));
            for (uint32_t i = 0; i < nb; ++i) {
                mul_tiles_bcast_cols(dfb_xmm, dfb_ex2pe, i /*itile0*/, 0 /*itile1*/, i);
            }
            xmm.pop_front(static_cast<uint16_t>(nb));
            tile_regs_commit();
            pack_stage(std::bool_constant<(do_gamma || do_beta)>{}, nb);

#endif
            // * gamma  (row-broadcast; gamma tiles arrive in processing order)
            if constexpr (do_gamma) {
                tile_regs_acquire();
                reconfig_data_format(dfb_xmm, dfb_gamma);
                mul_bcast_rows_init(dfb_xmm, dfb_gamma);
                xmm.wait_front(static_cast<uint16_t>(nb));
                gamma.wait_front(static_cast<uint16_t>(nb));
                for (uint32_t i = 0; i < nb; ++i) {
                    mul_tiles_bcast_rows(dfb_xmm, dfb_gamma, i /*itile0*/, i /*itile1*/, i);
                }
                gamma.pop_front(static_cast<uint16_t>(nb));
                xmm.pop_front(static_cast<uint16_t>(nb));
                tile_regs_commit();
                pack_stage(std::bool_constant<do_beta>{}, nb);
            }

            // + beta  (row-broadcast; beta tiles arrive in processing order)
            if constexpr (do_beta) {
                tile_regs_acquire();
                reconfig_data_format(dfb_xmm, dfb_beta);
                add_bcast_rows_init(dfb_xmm, dfb_beta);
                xmm.wait_front(static_cast<uint16_t>(nb));
                beta.wait_front(static_cast<uint16_t>(nb));
                for (uint32_t i = 0; i < nb; ++i) {
                    add_tiles_bcast_rows(dfb_xmm, dfb_beta, i /*itile0*/, i /*itile1*/, i);
                }
                beta.pop_front(static_cast<uint16_t>(nb));
                xmm.pop_front(static_cast<uint16_t>(nb));
                tile_regs_commit();
                pack_batch(dfb_out, out, nb);
            }
        }

#endif  // XMM_ROW

#ifndef RMSNORM
        ex.pop_front(1);
#endif
        ex2pe.pop_front(1);
    }
}
