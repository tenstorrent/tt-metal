// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * This kernel computes rmsnorm, dependent on the RMSNORM define.
 * For rmsnorm we receive E(x**2) and compute the remaining normalization based on gamma, beta and epsilon.
 *   E(x**2) is contained in a one tile wide tensor containing E(x**2) in the left most column.
 *
 * Metal 2.0 fork of rmsnorm_post_allgather.cpp: same computation, with named kernel arguments and
 * named dataflow-buffer bindings instead of positional compile-time args and CB indices. The legacy
 * file beside this one still serves consumers that have not migrated.
 */

#include <cstdint>

#define BCAST_LLKOP EltwiseBinaryType::ELWMUL
#define BCAST_DIM BroadcastType::COL

#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/layernorm.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "experimental/kernel_args.h"

ALWI void ACQ() {
    tile_regs_acquire();
    tile_regs_wait();
}
ALWI void REL() {
    tile_regs_commit();
    tile_regs_release();
}

// RMSNorm normalizes x directly, so the un-normalized input doubles as the normalization operand.
constexpr auto dfb_norm_x_input = dfb::inp;

// The normalized result goes straight to the output unless gamma or beta still has to be applied to it.
// Only the buffers this build binds have handles, so the choice is made at the preprocessor.
#if defined(FUSE_GAMMA) || defined(FUSE_BETA)
constexpr auto normed_output_dfb = dfb::x_normed;
#else
constexpr auto normed_output_dfb = dfb::out;
#endif

// gamma's product feeds the beta stage when both are applied; otherwise it is already the output.
#if defined(FUSE_GAMMA) && defined(FUSE_BETA)
constexpr auto dfb_times_gamma_out = dfb::times_gamma_out;
#else
constexpr auto dfb_times_gamma_out = dfb::out;
#endif

#ifdef FUSE_GAMMA
constexpr auto dfb_in_beta = dfb_times_gamma_out;
#else
constexpr auto dfb_in_beta = normed_output_dfb;
#endif

void kernel_main() {
    const auto NCHt = get_arg(args::NCHt);
    constexpr auto Wt = get_arg(args::Wt);
    constexpr auto blk = get_arg(args::blk);
    constexpr auto stats_tiles_cols = get_arg(args::stats_tiles_cols);
    constexpr bool FLOAT32_DTYPE = get_arg(args::fp32_dtype) == 1;
    constexpr auto dfb_length = get_arg(args::dfb_length);
    static_assert(Wt % dfb_length == 0 && dfb_length % blk == 0, "the row must split into whole chunks of blocks");
    constexpr uint32_t num_chunks = Wt / dfb_length;
    // A row that fits in one chunk keeps gamma and beta resident across rows; the reader sends them once.
    // Otherwise the reader sends them again with every chunk.
    constexpr bool gamma_beta_resident = num_chunks == 1;

    constexpr uint32_t onetile = 1;

    compute_kernel_hw_startup(dfb::inp, dfb::inp, dfb::var);

    DataflowBuffer dfb_stats(dfb::stats);
    DataflowBuffer dfb_reduce(dfb::reduce);
    DataflowBuffer dfb_eps(dfb::eps);
    DataflowBuffer dfb_var(dfb::var);  // E(x**2)
    DataflowBuffer dfb_recip_sqrt_var(dfb::recip_sqrt_var);
    DataflowBuffer dfb_norm_x(dfb_norm_x_input);
    // Under FUSE_GAMMA this same buffer is the gamma stage's input, so one object drives both roles.
    DataflowBuffer dfb_normed_output(normed_output_dfb);
#ifdef FUSE_GAMMA
    DataflowBuffer dfb_gamma(dfb::gamma);
    DataflowBuffer dfb_times_gamma(dfb_times_gamma_out);
#endif
#ifdef FUSE_BETA
    DataflowBuffer dfb_beta(dfb::beta);
    DataflowBuffer dfb_out(dfb::out);
#ifdef FUSE_GAMMA
    auto& dfb_in_beta_obj = dfb_times_gamma;
#else
    auto& dfb_in_beta_obj = dfb_normed_output;
#endif
#endif

    dfb_reduce.wait_front(1);  // comes from the reader
    dfb_eps.wait_front(1);     // comes from the reader

    for (uint32_t ncht = 0; ncht < NCHt; ncht++) {
        constexpr int dst0 = 0;

        /*
         * Reduce stats input.
         * dfb::stats = [sum(x0**2), sum(x1**2), ...]
         * RMSNorm reduces sum(x**2) directly into dfb::var for the rsqrt computation.
         * Uses auto-batched STREAMING mode - library handles buffer lifecycle.
         */
        compute_kernel_lib::reduce<PoolType::AVG, ReduceDim::REDUCE_ROW, dfb::stats, dfb::reduce, dfb::var>(
            dfb_stats, dfb_reduce, dfb_var, compute_kernel_lib::ReduceInputBlockShape::row(stats_tiles_cols));

        /*
         * 1/sqrt(var + eps)
         */
        dfb_var.wait_front(1);
        dfb_recip_sqrt_var.reserve_back(1);
        reconfig_data_format(dfb::var, dfb::eps);
        pack_reconfig_data_format(dfb::recip_sqrt_var);

        add_init(dfb::var, dfb::eps);
        ACQ();
        add_tiles(dfb::var, dfb::eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        pack_tile(0, dfb::recip_sqrt_var);
        REL();
        dfb_recip_sqrt_var.push_back(1);
        dfb_var.pop_front(1);

        dfb_recip_sqrt_var.wait_front(1);
        for (uint32_t chunk = 0; chunk < num_chunks; chunk++) {
            /*
             * norm x
             * RMSNorm: X * 1/sqrt(E[X**2] + eps)
             */
            reconfig_data_format(dfb_norm_x_input, dfb::recip_sqrt_var);
            pack_reconfig_data_format(normed_output_dfb);
            mul_bcast_cols_init(dfb_norm_x_input, dfb::recip_sqrt_var);
            for (uint32_t wt = 0; wt < dfb_length; wt += blk) {
                dfb_norm_x.wait_front(blk);
                dfb_normed_output.reserve_back(blk);
                ACQ();
                for (uint32_t wtr = 0; wtr < blk; wtr++) {
                    mul_tiles_bcast_cols(dfb_norm_x_input, dfb::recip_sqrt_var, wtr, 0, wtr);
                    pack_tile(wtr, normed_output_dfb);
                }
                REL();
                dfb_normed_output.push_back(blk);
                dfb_norm_x.pop_front(blk);
            }

#ifdef FUSE_GAMMA
            /*
             * x_normed * gamma
             */
            reconfig_data_format(dfb::x_normed, dfb::gamma);
            pack_reconfig_data_format(dfb_times_gamma_out);
            dfb_gamma.wait_front(dfb_length);
            mul_bcast_rows_init(dfb::x_normed, dfb::gamma);
            for (uint32_t wt = 0; wt < dfb_length; wt += blk) {
                dfb_normed_output.wait_front(blk);
                dfb_times_gamma.reserve_back(blk);
                ACQ();
                for (uint32_t wtr = 0; wtr < blk; wtr++) {
                    mul_tiles_bcast_rows(dfb::x_normed, dfb::gamma, wtr, wt + wtr, wtr);
                    pack_tile(wtr, dfb_times_gamma_out);
                }
                REL();
                dfb_times_gamma.push_back(blk);
                dfb_normed_output.pop_front(blk);
            }
            if constexpr (!gamma_beta_resident) {
                dfb_gamma.pop_front(dfb_length);
            }
#endif

#ifdef FUSE_BETA
            /*
             * x_normed (* gamma) + beta
             */
            reconfig_data_format(dfb_in_beta, dfb::beta);
            pack_reconfig_data_format(dfb::out);
            dfb_beta.wait_front(dfb_length);
            add_bcast_rows_init(dfb_in_beta, dfb::beta);
            for (uint32_t wt = 0; wt < dfb_length; wt += blk) {
                dfb_in_beta_obj.wait_front(blk);
                dfb_out.reserve_back(blk);
                ACQ();
                for (uint32_t wtr = 0; wtr < blk; wtr++) {
                    add_tiles_bcast_rows(dfb_in_beta, dfb::beta, wtr, wt + wtr, wtr);
                    pack_tile(wtr, dfb::out);
                }
                REL();
                dfb_out.push_back(blk);
                dfb_in_beta_obj.pop_front(blk);
            }
            if constexpr (!gamma_beta_resident) {
                dfb_beta.pop_front(dfb_length);
            }
#endif
        }
        dfb_recip_sqrt_var.pop_front(1);
    }
    dfb_eps.pop_front(1);
    dfb_reduce.pop_front(1);
    if constexpr (gamma_beta_resident) {
#ifdef FUSE_GAMMA
        dfb_gamma.pop_front(Wt);
#endif
#ifdef FUSE_BETA
        dfb_beta.pop_front(Wt);
#endif
    }
}
