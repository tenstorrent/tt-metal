// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Hash-gate compute: activation -> normalize -> scale. Expert selection (cb_out_indices) is produced
// by the reader (tid2eid[input_ids] lookup), and the unbiased-score gather runs in the writer, so the
// compute kernel only needs the shared apply_score_func / normalize_scores / scale blocks.
#include "experimental/kernel_args.h"
#include "ttnn/operations/experimental/quasar/deepseek_prefill/moe_grouped_topk/device/kernels/compute/moe_gate_common_compute.hpp"

void kernel_main() {
    DataflowBuffer cb_in_scores(dfb::in_scores);
    DataflowBuffer cb_sigmoid_scores(dfb::sigmoid_scores);
    DataflowBuffer cb_out_weights(dfb::out_weights);
    constexpr uint32_t width_tiles = get_arg(args::width_tiles);
    DataflowBuffer cb_reduce_intermediate(dfb::reduce_intermediate);
    DataflowBuffer cb_reduce_ones_scalar(dfb::reduce_ones_scalar);
    DataflowBuffer cb_epsilon_scalar(dfb::epsilon_scalar);
    DataflowBuffer cb_route_scale_scalar(dfb::route_scale_scalar);
    DataflowBuffer cb_normalized_scores(dfb::normalized_scores);
    DataflowBuffer cb_reciprocal_sums(dfb::reciprocal_sums);
    DataflowBuffer cb_gathered_sigmoid(dfb::gathered_sigmoid);
    constexpr uint32_t score_func = get_arg(args::score_func);

    const uint32_t start_height_tile = get_arg(args::start_height_tile);
    const uint32_t end_height_tile = get_arg(args::end_height_tile);
    compute_kernel_hw_startup(dfb::in_scores, dfb::reduce_ones_scalar, dfb::out_weights);

    for (uint32_t height_tile = start_height_tile; height_tile < end_height_tile; height_tile++) {
        // Activation over all experts. cb_sigmoid_scores is NOT popped here - the writer pops it after gather.
        blocks::apply_score_func<score_func>(cb_in_scores, cb_sigmoid_scores, width_tiles);

        // Weights = scale * normalize(gather(activated_scores, hash_indices)). The gather (writer) fills
        // cb_gathered_sigmoid; normalize_scores waits on it.
        blocks::normalize_scores<
            dfb::gathered_sigmoid,
            dfb::reduce_ones_scalar,
            dfb::reduce_intermediate,
            dfb::reciprocal_sums,
            dfb::epsilon_scalar,
            dfb::normalized_scores>(
            cb_gathered_sigmoid,
            cb_reduce_ones_scalar,
            cb_reduce_intermediate,
            cb_reciprocal_sums,
            cb_epsilon_scalar,
            cb_normalized_scores);
        blocks::scale(cb_normalized_scores, cb_route_scale_scalar, cb_out_weights);
    }

    // The writer pushes each scalar once; pop them so every DFB is left balanced (Quasar's kernel exit waits
    // for every bound DFB to drain).
    cb_reduce_ones_scalar.wait_front(1);
    cb_reduce_ones_scalar.pop_front(1);
    cb_epsilon_scalar.wait_front(1);
    cb_epsilon_scalar.pop_front(1);
    cb_route_scale_scalar.wait_front(1);
    cb_route_scale_scalar.pop_front(1);
}
