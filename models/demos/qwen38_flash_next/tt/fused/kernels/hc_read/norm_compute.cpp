// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection read (tt/fused/hc_read.py), stream norm, compute (fp32 dest):
//   0. fuse_write only (Task 113, the boundary's write stage): h' = h + 2 g y per tile (the write's addcmul, rounded to
//      bf16 to nearest even as the bf16-dest addcmul of tt/fused/hc_write.py: write_addcmul.h) -> cb_x, the norm's
//      input below, and cb_hout, which the writer writes to the new residual. block_fp32: y is fp32 (the GDN's output),
//      unpacked straight into the fp32 dest and rounded to bf16 by ttnn.typecast's own SFPU conversion (fp32 -> bf16,
//      round to nearest even) before the multiply: the rounding point of the separate typecast, without its program;
//   1. the partial sum of squares of the worker's tpc tiles, row by row (x^2 in fp32, then an accurate fp32 row sum)
//      -> cb_part, a column tile the writer sends to the stream's reducer;
//   2. on the reducer: the cps partials summed the same way, then 1 / sqrt(sum / H + eps) -> cb_r;
//   3. xn = x * (1 / rms) * scale, the scale broadcast along the rows, rounded to bf16 once -> cb_out (and cb_xn);
//   4. the worker's partial of di = xn @ W_di (its tpc rows of W_di), fp32 -> cb_dpart, ndi tiles.
//   5. fuse_gate only (the merged read, QWEN38_HC_READ_V2): program B's compute on the same core, its LLK sequence
//      (gate_steps.h, shared with gate_compute.cpp): gate = bf16(sigmoid(act @ W_up[:, own columns])) from the act
//      tiles the di roots multicast, gated = bf16(gate * xn) with xn still in cb_xn (not written out: no cb_out), and
//      on the owner of the hidden columns x = bf16(fp32 stream sum, stream 0 first) -> cb_mixed (batched copies, the
//      same sums).
// Named compile-time args: tpc, cps, ndi, cb_x, cb_w, cb_scaler, cb_sq, cb_part, cb_gather, cb_r, cb_rin, cb_t,
// cb_out, cb_xn, cb_wdi, cb_dpart, inv_h (fp32 bits of 1 / H), eps (fp32 bits), fuse_write, block_fp32, cb_res,
// cb_block, cb_gain, cb_hout, fuse_gate, nlr, streams, cb_act, cb_wup, cb_gate, cb_gated, cb_sgather, cb_mixed.
// Runtime args: 0 is reducer; fuse_gate: 1 is owner.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "tools/profiler/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "write_addcmul.h"
#include "gate_steps.h"

using namespace ckernel;
namespace ckl = compute_kernel_lib;

void kernel_main() {
    const bool is_reducer = get_arg_val<uint32_t>(0) != 0;
    constexpr uint32_t tpc = get_named_compile_time_arg_val("tpc");
    constexpr uint32_t cps = get_named_compile_time_arg_val("cps");
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t cb_sq = get_named_compile_time_arg_val("cb_sq");
    constexpr uint32_t cb_part = get_named_compile_time_arg_val("cb_part");
    constexpr uint32_t cb_gather = get_named_compile_time_arg_val("cb_gather");
    constexpr uint32_t cb_r = get_named_compile_time_arg_val("cb_r");
    constexpr uint32_t cb_rin = get_named_compile_time_arg_val("cb_rin");
    constexpr uint32_t cb_t = get_named_compile_time_arg_val("cb_t");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t inv_h = get_named_compile_time_arg_val("inv_h");
    constexpr uint32_t eps = get_named_compile_time_arg_val("eps");
    constexpr uint32_t cb_xn = get_named_compile_time_arg_val("cb_xn");
    constexpr uint32_t cb_wdi = get_named_compile_time_arg_val("cb_wdi");
    constexpr uint32_t cb_dpart = get_named_compile_time_arg_val("cb_dpart");
    constexpr uint32_t ndi = get_named_compile_time_arg_val("ndi");
    constexpr uint32_t dst_tiles = 4;
    constexpr bool fuse_write = get_named_compile_time_arg_val("fuse_write") != 0;
    constexpr bool block_fp32 = get_named_compile_time_arg_val("block_fp32") != 0;
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_gain = get_named_compile_time_arg_val("cb_gain");
    constexpr uint32_t cb_hout = get_named_compile_time_arg_val("cb_hout");
    constexpr bool fuse_gate = get_named_compile_time_arg_val("fuse_gate") != 0;

    // 0. The write: h' = h + 2 * y * gain, the gain broadcast along the rows from column 0 (the reader put the worker's
    //    stream there), bf16 once; packed twice, as the norm's input and for the new residual.
    if constexpr (fuse_write) {
        DeviceZoneScopedN("A-write");
        constexpr uint32_t dst_res = 0, dst_block = 1, dst_gain = 2;
        constexpr uint32_t two = 0x40000000;  // 2.0f: the factor of 2 sigmoid(.) (exact)
        unary_op_init_common(cb_res, cb_x);
        cb_wait_front(cb_res, tpc);
        cb_wait_front(cb_block, tpc);
        cb_wait_front(cb_gain, 1);
        cb_reserve_back(cb_x, tpc);
        cb_reserve_back(cb_hout, tpc);
        for (uint32_t i = 0; i < tpc; ++i) {
            tile_regs_acquire();
            copy_tile_init(cb_res);
            copy_tile(cb_res, i, dst_res);
            if constexpr (block_fp32) {
                // fp32 y: unpacked to the dest exactly (unpack_to_dest, set for cb_block by hc_read.read_a_program),
                // then rounded to bf16 in place, as ttnn.typecast(y, bfloat16) makes it.
                constexpr uint32_t fp32 = static_cast<uint32_t>(DataFormat::Float32);
                constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
                copy_tile_to_dst_init_short_with_dt(cb_res, cb_block);
                copy_tile(cb_block, i, dst_block);
                typecast_tile_init<fp32, bf16>();
                typecast_tile<fp32, bf16>(dst_block);
            } else {
                copy_tile_init(cb_block);
                copy_tile(cb_block, i, dst_block);
            }
            // The broadcast type changes (as in hc_write/compute.cpp), and with block_fp32 the unpacker's format (fp32
            // y -> bf16 gains): reconfigure_unary_bcast reconfigures it when the two CBs' formats differ.
            reconfigure_unary_bcast<BroadcastType::NONE, BroadcastType::COL>(cb_block, cb_gain, cb_x, cb_x);
            unary_bcast<BroadcastType::COL>(cb_gain, 0, dst_gain);
            unary_bcast_uninit<BroadcastType::COL>(cb_gain);
            addcmul_tile_init();
            hc_write_addcmul_bf16_tile(dst_res, dst_block, dst_gain, dst_res, two);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(dst_res, cb_x);
            pack_tile(dst_res, cb_hout);
            tile_regs_release();
        }
        cb_push_back(cb_x, tpc);
        cb_push_back(cb_hout, tpc);
        cb_pop_front(cb_res, tpc);
        cb_pop_front(cb_block, tpc);
        cb_pop_front(cb_gain, 1);
    }

    // 1. x^2 (fp32), then its row sum over the worker's tiles.
    {
        DeviceZoneScopedN("A-sq");
        binary_op_init_common(cb_x, cb_x, cb_sq);
        cb_wait_front(cb_x, tpc);
        cb_reserve_back(cb_sq, tpc);
        mul_tiles_init(cb_x, cb_x);
        for (uint32_t i = 0; i < tpc; ++i) {
            tile_regs_acquire();
            mul_tiles(cb_x, cb_x, i, i, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sq);
            tile_regs_release();
        }
        cb_push_back(cb_sq, tpc);
        ckl::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_ROW,
            cb_sq,
            cb_scaler,
            cb_part,
            ckl::ReduceInputPolicy::BulkWaitBulkPop,
            ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            ReduceFp32Mode::Fast>(ckl::ReduceInputBlockShape::row(tpc));
    }

    // 2. The stream's sum of squares and its 1 / rms (column 0 of each partial; the other columns are zero).
    {
        DeviceZoneScopedN("A-rms");
        if (is_reducer) {
            ckl::reduce<
                PoolType::SUM,
                ReduceDim::REDUCE_ROW,
                cb_gather,
                cb_scaler,
                cb_r,
                ckl::ReduceInputPolicy::BulkWaitBulkPop,
                ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                ReduceFp32Mode::Fast>(
                ckl::ReduceInputBlockShape::row(cps),
                ckl::ReduceInputMemoryLayout::contiguous(),
                ckl::NoAccumulation{},
                [](uint32_t dst) {
                    binop_with_scalar_tile_init();
                    mul_unary_tile(dst, inv_h);
                    add_unary_tile(dst, eps);
                    rsqrt_tile_init();
                    rsqrt_tile<true>(dst);
                });
        }
    }

    // 3. xn = (x * 1/rms) * scale: fp32 in between, bf16 once at the end.
    {
        DeviceZoneScopedN("A-xn");
        cb_wait_front(cb_rin, 1);
        reconfig_data_format(cb_x, cb_rin);
        pack_reconfig_data_format(cb_t);
        mul_bcast_cols_init_short(cb_x, cb_rin);
        cb_reserve_back(cb_t, tpc);
        for (uint32_t i = 0; i < tpc; ++i) {
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_x, cb_rin, i, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_t);
            tile_regs_release();
        }
        cb_push_back(cb_t, tpc);
        cb_pop_front(cb_x, tpc);
        cb_pop_front(cb_rin, 1);

        cb_wait_front(cb_t, tpc);
        cb_wait_front(cb_w, tpc);
        reconfig_data_format(cb_t, cb_w);
        // The bf16 xn format (cb_out does not exist with fuse_gate: its format is cb_xn's).
        pack_reconfig_data_format(fuse_gate ? cb_xn : cb_out);
        mul_bcast_rows_init_short(cb_t, cb_w);
        if constexpr (!fuse_gate) {
            cb_reserve_back(cb_out, tpc);
        }
        cb_reserve_back(cb_xn, tpc);
        for (uint32_t i = 0; i < tpc; ++i) {
            tile_regs_acquire();
            mul_tiles_bcast_rows(cb_t, cb_w, i, i, 0);
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (!fuse_gate) {
                pack_tile(0, cb_out);  // to DRAM (the writer)
            }
            pack_tile(0, cb_xn);  // kept for the W_di product below (and, with fuse_gate, the gate stage)
            tile_regs_release();
        }
        if constexpr (!fuse_gate) {
            cb_push_back(cb_out, tpc);
        }
        cb_push_back(cb_xn, tpc);
        cb_pop_front(cb_t, tpc);
        cb_pop_front(cb_w, tpc);
    }

    // 4. This worker's share of di = xn @ W_di: its tpc xn tiles times its tpc rows of W_di (ndi tiles each), fp32,
    //    up to dst_tiles output tiles per pass (the fp32 dest holds 4). The reducers sum the workers' partials.
    {
        DeviceZoneScopedN("A-di");
        cb_wait_front(cb_xn, tpc);
        cb_wait_front(cb_wdi, tpc * ndi);
        reconfig_data_format(cb_wdi, cb_xn);
        pack_reconfig_data_format(cb_dpart);
        matmul_init(cb_xn, cb_wdi);
        cb_reserve_back(cb_dpart, ndi);
        for (uint32_t j0 = 0; j0 < ndi; j0 += dst_tiles) {
            const uint32_t m = (ndi - j0) < dst_tiles ? (ndi - j0) : dst_tiles;
            tile_regs_acquire();
            for (uint32_t i = 0; i < tpc; ++i) {
                for (uint32_t j = 0; j < m; ++j) {
                    matmul_tiles(cb_xn, cb_wdi, i, i * ndi + j0 + j, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < m; ++j) {
                pack_tile(j, cb_dpart);
            }
            tile_regs_release();
        }
        cb_push_back(cb_dpart, ndi);
        if constexpr (!fuse_gate) {
            cb_pop_front(cb_xn, tpc);  // with fuse_gate the gated product below takes (and pops) xn
        }
        cb_pop_front(cb_wdi, tpc * ndi);
    }

    // 5. The gate stage (program B's LLK sequence, gate_steps.h).
    if constexpr (fuse_gate) {
        const bool is_owner = get_arg_val<uint32_t>(1) != 0;
        constexpr uint32_t nlr = get_named_compile_time_arg_val("nlr");
        constexpr uint32_t streams = get_named_compile_time_arg_val("streams");
        constexpr uint32_t cb_act = get_named_compile_time_arg_val("cb_act");
        constexpr uint32_t cb_wup = get_named_compile_time_arg_val("cb_wup");
        constexpr uint32_t cb_gate = get_named_compile_time_arg_val("cb_gate");
        constexpr uint32_t cb_gated = get_named_compile_time_arg_val("cb_gated");
        constexpr uint32_t cb_sgather = get_named_compile_time_arg_val("cb_sgather");
        constexpr uint32_t cb_mixed = get_named_compile_time_arg_val("cb_mixed");
        // Program B starts with compute_kernel_hw_startup(cb_wup, cb_act, cb_gate): the same formats from here (W_up
        // to srcA, act to srcB, the bf16 gate out of the fp32 dest).
        reconfig_data_format(cb_wup, cb_act);
        pack_reconfig_data_format(cb_gate);
        hc_gate::hc_gate_tiles<cb_act, cb_wup, cb_gate, nlr, tpc>();
        hc_gate::hc_gated_tiles<cb_gate, cb_xn, cb_gated, tpc>();
        if (is_owner) {
            hc_gate::hc_stream_sum_tiles<cb_gated, cb_sgather, cb_mixed, streams, tpc, true>();
        }
    }
}
