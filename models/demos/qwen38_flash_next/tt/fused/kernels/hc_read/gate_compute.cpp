// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection read (tt/fused/hc_read.py), program B, compute (fp32 dest), with the chain's rounding points (act
// = bf16(silu(di)) and the gains come from program A's di reducers):
//   1. gate = bf16(sigmoid(act @ W_up[:, own columns])) (fp32 accumulation, sigmoid on the fp32 dest);
//   2. gated = bf16(gate * xn) for its tpc tiles;
//   3. the owner of a hidden column: x = bf16(sum over the streams of gated) (fp32 sum, stream 0 first).
// Named compile-time args: tpc, nlr, streams, cb_act, cb_wup, cb_xn, cb_gate, cb_gated, cb_sgather, cb_x.
// Runtime args: 0 is owner.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "tools/profiler/kernel_profiler.hpp"

using namespace ckernel;

void kernel_main() {
    const bool is_owner = get_arg_val<uint32_t>(0) != 0;
    constexpr uint32_t tpc = get_named_compile_time_arg_val("tpc");
    constexpr uint32_t nlr = get_named_compile_time_arg_val("nlr");
    constexpr uint32_t streams = get_named_compile_time_arg_val("streams");
    constexpr uint32_t cb_act = get_named_compile_time_arg_val("cb_act");
    constexpr uint32_t cb_wup = get_named_compile_time_arg_val("cb_wup");
    constexpr uint32_t cb_xn = get_named_compile_time_arg_val("cb_xn");
    constexpr uint32_t cb_gate = get_named_compile_time_arg_val("cb_gate");
    constexpr uint32_t cb_gated = get_named_compile_time_arg_val("cb_gated");
    constexpr uint32_t cb_sgather = get_named_compile_time_arg_val("cb_sgather");
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");

    // 1. gate for the worker's tpc columns: act [1 x nlr] @ W_up [nlr x tpc], sigmoid on the fp32 dest.
    compute_kernel_hw_startup(cb_wup, cb_act, cb_gate);
    cb_wait_front(cb_act, nlr);
    cb_wait_front(cb_wup, nlr * tpc);
    {
        DeviceZoneScopedN("B-gate");
        matmul_init(cb_act, cb_wup);
        cb_reserve_back(cb_gate, tpc);
        tile_regs_acquire();
        for (uint32_t r = 0; r < nlr; ++r) {
            for (uint32_t i = 0; i < tpc; ++i) {
                matmul_tiles(cb_act, cb_wup, r, r * tpc + i, i);
            }
        }
        sigmoid_tile_init();
        for (uint32_t i = 0; i < tpc; ++i) {
            sigmoid_tile(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < tpc; ++i) {
            pack_tile(i, cb_gate);
        }
        tile_regs_release();
        cb_push_back(cb_gate, tpc);
    }
    cb_pop_front(cb_act, nlr);
    cb_pop_front(cb_wup, nlr * tpc);

    // 2. gated = gate * xn (bf16 operands, rounded to bf16).
    cb_wait_front(cb_gate, tpc);
    cb_wait_front(cb_xn, tpc);
    {
        DeviceZoneScopedN("B-gated");
        reconfig_data_format(cb_gate, cb_xn);
        pack_reconfig_data_format(cb_gated);
        mul_tiles_init(cb_gate, cb_xn);
        cb_reserve_back(cb_gated, tpc);
        for (uint32_t i = 0; i < tpc; ++i) {
            tile_regs_acquire();
            mul_tiles(cb_gate, cb_xn, i, i, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_gated);
            tile_regs_release();
        }
        cb_push_back(cb_gated, tpc);
    }
    cb_pop_front(cb_gate, tpc);
    cb_pop_front(cb_xn, tpc);

    // 3. The owner sums the streams' gated tiles in fp32 (stream 0 = its own, then 1, 2, ...), bf16 once.
    if (is_owner) {
        cb_wait_front(cb_gated, tpc);
        cb_wait_front(cb_sgather, (streams - 1) * tpc);
        DeviceZoneScopedN("B-sum");
        reconfig_data_format_srca(cb_gated);
        pack_reconfig_data_format(cb_x);
        cb_reserve_back(cb_x, tpc);
        for (uint32_t i = 0; i < tpc; ++i) {
            tile_regs_acquire();
            copy_tile_init(cb_gated);
            copy_tile(cb_gated, i, 0);
            for (uint32_t s = 1; s < streams; ++s) {
                copy_tile_init(cb_sgather);
                copy_tile(cb_sgather, (s - 1) * tpc + i, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_x);
            tile_regs_release();
        }
        cb_push_back(cb_x, tpc);
        cb_pop_front(cb_gated, tpc);
        cb_pop_front(cb_sgather, (streams - 1) * tpc);
    }
}
