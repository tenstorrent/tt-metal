// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The compute kernel of a merge core in program P2 of the attention half (fused/layer_attn/program.py), derived
// from fused/merges/kernels/lse_merge_compute.cpp: a chain of pairwise log-sum-exp merges of partials (O, max, sum)
// of one user and one head group with the flash-attention tail LLK (api/compute/experimental/sdpa.h sdpa_tail):
//
//     m = max(m1, m2);  P1 = exp(scale (m1 - m));  P2 = exp(scale (m2 - m));  s = s1 P1 + s2 P2;  O = O1 P1 + O2 P2
//
//   column stage   the running partial (cb_acc: this chip's own partial at first) with n_col partials of the chips
//                  of the column, in the order the data-movement kernel delivers them (the order they landed in)
//   row stage      then with n_row partials of the chips of the row; the column result is in cb_send (the
//                  data-movement kernel reads it for the row's sender before it delivers the first row partial)
//   sink           then with the sink peer, and the result divided by the sum: ctx [8 heads, 512] -> cb_final
// A partial arrives as [max / sum tile | 16 O tiles] in cb_in: the one buffer is the LLK's max / sum input and its
// O input. What differs from the merges piece's kernel: no landing with two parities and a slot per chip; the
// partials come one by one through cb_in, so a merge starts when its partial is there.
//
// Compile-time args: n_col, n_row, cb_acc_ms, cb_acc_o, cb_send_ms, cb_send_o, cb_sink, cb_final, cb_in, scale (fp32
// bits).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/experimental/sdpa.h"

constexpr uint32_t n_col = get_compile_time_arg_val(0);
constexpr uint32_t n_row = get_compile_time_arg_val(1);
constexpr uint32_t cb_acc_ms = get_compile_time_arg_val(2);
constexpr uint32_t cb_acc_o = get_compile_time_arg_val(3);
constexpr uint32_t cb_send_ms = get_compile_time_arg_val(4);
constexpr uint32_t cb_send_o = get_compile_time_arg_val(5);
constexpr uint32_t cb_sink = get_compile_time_arg_val(6);
constexpr uint32_t cb_final = get_compile_time_arg_val(7);
constexpr uint32_t cb_in = get_compile_time_arg_val(8);
constexpr uint32_t scale_fp32 = get_compile_time_arg_val(9);
constexpr bool exp_approx_mode = false;
constexpr uint32_t O_TILES = 16;
constexpr uint32_t num_blocks = 2;
constexpr uint32_t block_size = O_TILES / num_blocks;
static_assert(cb_acc_o == 0, "the hardware startup is seeded from circular buffer 0");

namespace {
// worker (a delivered partial or the sink) merged into prev; the result goes to cur.
template <bool normalize>
ALWI void merge(uint32_t worker, uint32_t prev_ms, uint32_t prev_o, uint32_t cur_ms, uint32_t cur_o) {
    sdpa_tail<exp_approx_mode, normalize, block_size, num_blocks, scale_fp32, VectorMode::C>(
        worker, prev_ms, cur_ms, worker, prev_o, cur_o);
}
}  // namespace

void kernel_main() {
    deepseek_compute_kernel_init();
    reconfig_full_operand_srca(cb_sink);
    exp_tile_init<exp_approx_mode, scale_fp32>();

    for (uint32_t i = 0; i < n_col; ++i) {
        const bool to_send = n_row > 0 && i + 1 == n_col;
        merge<false>(cb_in, cb_acc_ms, cb_acc_o, to_send ? cb_send_ms : cb_acc_ms, to_send ? cb_send_o : cb_acc_o);
    }
    for (uint32_t i = 0; i < n_row; ++i) {
        merge<false>(cb_in, i == 0 ? cb_send_ms : cb_acc_ms, i == 0 ? cb_send_o : cb_acc_o, cb_acc_ms, cb_acc_o);
    }
    merge<true>(cb_sink, cb_acc_ms, cb_acc_o, cb_acc_ms, cb_final);
}
