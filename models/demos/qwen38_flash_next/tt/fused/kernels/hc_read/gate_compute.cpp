// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection read (tt/fused/hc_read.py), program B, compute (fp32 dest), with the chain's rounding points (act
// = bf16(silu(di)) and the gains come from program A's di reducers):
//   1. gate = bf16(sigmoid(act @ W_up[:, own columns])) (fp32 accumulation, sigmoid on the fp32 dest);
//   2. gated = bf16(gate * xn) for its tpc tiles;
//   3. the owner of a hidden column: x = bf16(sum over the streams of gated) (fp32 sum, stream 0 first).
// The steps are gate_steps.h's, shared with the merged read (norm_compute.cpp with fuse_gate, QWEN38_HC_READ_V2).
// Named compile-time args: tpc, nlr, streams, cb_act, cb_wup, cb_xn, cb_gate, cb_gated, cb_sgather, cb_x.
// Runtime args: 0 is owner.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "gate_steps.h"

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
    hc_gate::hc_gate_tiles<cb_act, cb_wup, cb_gate, nlr, tpc>();
    // 2. gated = gate * xn (bf16 operands, rounded to bf16).
    hc_gate::hc_gated_tiles<cb_gate, cb_xn, cb_gated, tpc>();
    // 3. The owner sums the streams' gated tiles in fp32 (stream 0 = its own, then 1, 2, ...), bf16 once.
    if (is_owner) {
        hc_gate::hc_stream_sum_tiles<cb_gated, cb_sgather, cb_x, streams, tpc, false>();
    }
}
