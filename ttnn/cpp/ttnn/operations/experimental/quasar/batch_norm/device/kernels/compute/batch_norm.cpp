// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar batch_norm (inference), streamed compute.
//
// Threading: the kernel runs on C compute units. Work split: see batch_norm_common.hpp. In step i unit u
// takes tile tile_start + u * steps + i, so every unit has tiles of its own and none is computed twice.
//
// Per fold (the first step, and whenever the unit's tile enters another plane; batch_norm_common.hpp) the
// reader delivers the channel's var, weight, mean and bias on dfb::params, one entry each with the value at
// element (0, 0). The unit folds them into
//     scale = weight * rsqrt(var + eps)          shift = bias - mean * scale
// scale stays a scalar tile (element (0, 0)); shift is broadcast to a full tile. Then every tile up to the
// next fold is one DST pass, block_size tiles per acquire:
//     DST = x * scale (scalar broadcast)         DST += shift (dest reuse)         pack to dfb::out
//
// Ring access: a block of dfb::in is waited for, read by tile index and popped as one; the unpack applies
// the STRIDED ring's stride to the index.
//
// Reader contract (dfb::in):     the unit's tiles, one per step.
// Reader contract (dfb::eps):    one bf16 scalar tile of eps per unit, once per kernel.
// Reader contract (dfb::params): per fold var, weight (FUSE_WEIGHT), mean, bias (FUSE_BIAS), in that order.
// Writer contract (dfb::out):    the unit's tiles, one per step, in order.
//
// Compile-time args: HtWt, block_size, window, compute_threads, reader_threads
// Runtime args:      tile_start, num_tiles
// Defines:           FUSE_WEIGHT, FUSE_BIAS
//
// The pack destination is baked at pack_init; every pack-target switch re-inits. The tile loop packs only
// to dfb::out, so that init is issued once per fold.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/batch_norm/device/kernels/batch_norm_common.hpp"

void kernel_main() {
    const uint32_t tile_start = get_arg(args::tile_start);
    const uint32_t num_tiles = get_arg(args::num_tiles);
    constexpr uint32_t HtWt = get_arg(args::HtWt);
    constexpr uint32_t blk = get_arg(args::block_size);
    constexpr uint32_t window = get_arg(args::window);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t R = get_arg(args::reader_threads);

    static_assert(HtWt > 0 && blk > 0 && C > 0 && R > 0 && window > 0, "bad geometry");
    static_assert(blk <= 4, "block is limited by DST capacity (fp32 acc)");

    constexpr auto dfb_in = dfb::in;
    constexpr auto dfb_eps = dfb::eps;
    constexpr auto dfb_params = dfb::params;
    constexpr auto dfb_scale = dfb::scale;
    constexpr auto dfb_shift = dfb::shift;
    constexpr auto dfb_tmp = dfb::tmp;
    constexpr auto dfb_out = dfb::out;
#ifdef FUSE_WEIGHT
    constexpr bool do_weight = true;
#else
    constexpr bool do_weight = false;
#endif
#ifdef FUSE_BIAS
    constexpr bool do_bias = true;
#else
    constexpr bool do_bias = false;
#endif

    // One object per buffer for the whole kernel (the drains run in ~DataflowBuffer, so no locals).
    DataflowBuffer in(dfb_in);
    DataflowBuffer eps(dfb_eps);
    DataflowBuffer params(dfb_params);
    DataflowBuffer scale(dfb_scale);
    DataflowBuffer shift(dfb_shift);
    DataflowBuffer tmp(dfb_tmp);
    DataflowBuffer out(dfb_out);

    constexpr uint32_t dst0 = 0;
    const uint32_t unit = get_my_thread_id();
    const uint32_t steps = num_tiles / C;

    compute_kernel_hw_startup(dfb_in, dfb_params, dfb_out);
    eps.wait_front(1);  // pushed once by the reader, popped after its last use

    // Pack DST tile 0 into `dst_dfb` (a per-unit scalar ring).
    // `auto&`: DataflowBuffer is a class template (one type per access-pattern pair).
    auto pack_scalar = [&](uint32_t dst_dfb, auto& dst_obj) __attribute__((always_inline)) {
        dst_obj.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(dst_dfb);
        pack_init(dst_dfb);  // BFD destination is baked at pack_init, not by the format reconfig
        pack_tile(dst0, dst_dfb);
        tile_regs_release();
        dst_obj.push_back(1);
    };

    uint32_t window_fill = 0;  // tiles taken from dfb::in and packed to dfb::out so far, modulo the window
    uint32_t step = 0;
    while (step < steps) {
        // The steps this fold serves: up to the unit's next fold.
        uint32_t run_end = step + 1;
        while (run_end < steps && !batch_norm::folds_at<HtWt, C, R>(tile_start, steps, unit, run_end)) {
            ++run_end;
        }

        // ---------------------------------------------------------- per-channel scale / shift
        // rstd = rsqrt(var + eps). Only element (0, 0) is a value, so the SFPU takes the row vector only.
        tile_regs_acquire();
        reconfig_data_format(dfb_params, dfb_eps);
        add_init(dfb_params, dfb_eps);
        params.wait_front(1);
        add_tiles(dfb_params, dfb_eps, 0, 0, dst0);
        params.pop_front(1);
        if (run_end == steps) {
            eps.pop_front(1);  // last use: release it so the reader's drain of that ring can finish
        }
        rsqrt_tile_init();
        rsqrt_tile(dst0, VectorMode::R);
        tile_regs_commit();
        if constexpr (do_weight) {
            // scale = rstd * weight. Through the scratch ring: a multi-phase (HiFi) multiply takes both
            // operands from the unpacker, so the product cannot reuse the 32-bit DST tile in place.
            pack_scalar(dfb_tmp, tmp);
            tile_regs_acquire();
            reconfig_data_format(dfb_tmp, dfb_params);
            mul_init(dfb_tmp, dfb_params);
            tmp.wait_front(1);
            params.wait_front(1);
            mul_tiles(dfb_tmp, dfb_params, 0, 0, dst0);
            tmp.pop_front(1);
            params.pop_front(1);
            tile_regs_commit();
        }
        pack_scalar(dfb_scale, scale);
        scale.wait_front(1);

        // shift = bias - mean * scale   (or -(mean * scale) without bias), in one DST pass: the bias unpacks
        // to SrcA like the mean, and the product moves from DST to SrcB (dest reuse).
        tile_regs_acquire();
        reconfig_data_format(dfb_params, dfb_scale);
        mul_init(dfb_params, dfb_scale);
        params.wait_front(1);
        mul_tiles(dfb_params, dfb_scale, 0, 0, dst0);
        params.pop_front(1);
        if constexpr (do_bias) {
            sub_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(dfb_params);
            params.wait_front(1);
            sub_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(dfb_params, 0, dst0);
            params.pop_front(1);
        } else {
            negative_tile_init();
            negative_tile(dst0);
        }
        tile_regs_commit();
        // Broadcast the scalar to a full tile: the dest-reuse add below takes whole tiles.
        pack_scalar(dfb_tmp, tmp);
        tile_regs_acquire();
        reconfig_data_format_srca(dfb_tmp);
        unary_bcast_init<BroadcastType::SCALAR>(dfb_tmp);
        tmp.wait_front(1);
        unary_bcast<BroadcastType::SCALAR>(dfb_tmp, 0, dst0);
        tmp.pop_front(1);
        tile_regs_commit();
        pack_scalar(dfb_shift, shift);
        shift.wait_front(1);

        // ---------------------------------------------------------- out = x * scale + shift
        // Set once per fold: the pack target, and the unpack formats. x unpacks to SrcA; scale and shift
        // have one format and both unpack to SrcB (the add moves DST to SrcA), so the two ops of a block
        // need no format change between them. Only their op inits alternate.
        pack_reconfig_data_format(dfb_out);
        pack_init(dfb_out);
        reconfig_data_format(dfb_in, dfb_scale);
        while (step < run_end) {
            // A block is read and packed linearly, so it must not run past the end of the unit's window
            // (dfb::in and dfb::out have the same window and move in step).
            uint32_t nb = run_end - step;
            nb = nb < blk ? nb : blk;
            nb = nb < window - window_fill ? nb : window - window_fill;
            const auto nb16 = static_cast<uint16_t>(nb);

            tile_regs_acquire();
            mul_bcast_scalar_init(dfb_in, dfb_scale);
            in.wait_front(nb16);
            for (uint32_t i = 0; i < nb; ++i) {
                mul_tiles_bcast_scalar(dfb_in, dfb_scale, i, 0, i);
            }
            in.pop_front(nb16);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_shift);
            for (uint32_t i = 0; i < nb; ++i) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_shift, 0, i);
            }
            tile_regs_commit();

            out.reserve_back(nb16);
            tile_regs_wait();
            for (uint32_t i = 0; i < nb; ++i) {
                pack_tile(i, dfb_out);
            }
            tile_regs_release();
            out.push_back(nb16);

            window_fill = (window_fill + nb) % window;
            step += nb;
        }

        scale.pop_front(1);
        shift.pop_front(1);
    }
}
