// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The compute kernel of a chain core of X4 in its four-link form (fused/layer_attn/program.py AttnLayer(x4="quad");
// kernels/attn_x4q_coord.cpp says what goes where). It is attn_merge_compute.cpp's chain of pairwise log-sum-exp
// merges, the same LLK call (sdpa_tail on [max / sum tile | 16 O tiles] partials) with the same buffers and the same
// rules (one producer per circular buffer: the own partial and the delivered ones are written by the data-movement
// kernel only, every result by the pack thread only), with the lengths as arguments:
//
//   for each of `passes` (a pass = one quad of 4 users; the partial's 8 tile rows are (user of the quad, head)):
//       running = the local partial (cb_local)
//       `inputs` times: running = merge(the next delivered partial (cb_in), running)
//           into cb_t0 / cb_t1 in turn; the last one into cb_out when the chain is not the final one
//       final: cb_final = merge(sink peer, running) / sum
// A chain that is not final and has no input does nothing here (its data-movement kernel passes the local partial
// on itself and never pushes it).
//   group core (merge core g)   passes 2, inputs = the row neighbours that take part (2), not final
//   opposite core               passes 1, inputs = the column partners (7), not final
//   final core                  passes 1, inputs = the column partners + the opposite chip (8), final
//
// Compile-time args: passes, inputs, final (0 / 1), cb_local_ms, cb_local_o, cb_out_ms, cb_out_o, cb_sink, cb_final,
// cb_in, cb_t0_ms, cb_t0_o, cb_t1_ms, cb_t1_o, scale (fp32 bits).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/experimental/sdpa.h"

constexpr uint32_t passes = get_compile_time_arg_val(0);
constexpr uint32_t inputs = get_compile_time_arg_val(1);
constexpr bool final_chain = get_compile_time_arg_val(2) != 0;
constexpr uint32_t cb_local_ms = get_compile_time_arg_val(3);
constexpr uint32_t cb_local_o = get_compile_time_arg_val(4);
constexpr uint32_t cb_out_ms = get_compile_time_arg_val(5);
constexpr uint32_t cb_out_o = get_compile_time_arg_val(6);
constexpr uint32_t cb_sink = get_compile_time_arg_val(7);
constexpr uint32_t cb_final = get_compile_time_arg_val(8);
constexpr uint32_t cb_in = get_compile_time_arg_val(9);
constexpr uint32_t cb_t_ms[2] = {get_compile_time_arg_val(10), get_compile_time_arg_val(12)};
constexpr uint32_t cb_t_o[2] = {get_compile_time_arg_val(11), get_compile_time_arg_val(13)};
constexpr uint32_t scale_fp32 = get_compile_time_arg_val(14);
constexpr bool exp_approx_mode = false;
constexpr uint32_t O_TILES = 16;
// (attn_merge_compute.cpp: a Float32 DEST keeps sums and weights Float32; the LLK then takes blocks of 4 tiles)
constexpr uint32_t num_blocks = DST_ACCUM_MODE ? 4 : 2;
constexpr uint32_t block_size = O_TILES / num_blocks;
static_assert(block_size * num_blocks == O_TILES, "a partial's O is 16 tiles whatever the block size");
static_assert(cb_local_o == 0, "the hardware startup is seeded from circular buffer 0");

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

    for (uint32_t p = 0; p < passes; ++p) {
        uint32_t run_ms = cb_local_ms;
        uint32_t run_o = cb_local_o;
        for (uint32_t i = 0; i < inputs; ++i) {
            const bool to_out = !final_chain && i + 1 == inputs;
            const uint32_t cur_ms = to_out ? cb_out_ms : cb_t_ms[i & 1u];
            const uint32_t cur_o = to_out ? cb_out_o : cb_t_o[i & 1u];
            merge<false>(cb_in, run_ms, run_o, cur_ms, cur_o);
            run_ms = cur_ms;
            run_o = cur_o;
        }
        if constexpr (final_chain) {
            merge<true>(cb_sink, run_ms, run_o, run_ms, cb_final);
        }
    }
}
