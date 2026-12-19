// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Grouped-topk gate compute: activation -> add_bias -> per-group sort -> group top-k -> expert top-k ->
// normalize -> scale. All stages live in the shared moe_gate_common_compute.hpp blocks, which are also
// used by moe_hash_gate so the activation/normalize/scale logic exists in exactly one place.
#include "experimental/kernel_args.h"
#include "ttnn/operations/experimental/quasar/deepseek_prefill/moe_grouped_topk/device/kernels/compute/moe_gate_common_compute.hpp"

void kernel_main() {
    // Dataflow buffers
    DataflowBuffer cb_in_scores(dfb::in_scores);
    DataflowBuffer cb_in_bias(dfb::in_bias);
    DataflowBuffer cb_sigmoid_scores(dfb::sigmoid_scores);
    DataflowBuffer cb_biased_scores(dfb::biased_scores);
#ifdef DUMP_BIASED_SCORES
    DataflowBuffer cb_biased_dump(dfb::biased_dump);
    constexpr uint32_t dump_biased_scores = 1;
#else
    auto& cb_biased_dump = cb_biased_scores;
    constexpr uint32_t dump_biased_scores = 0;
#endif
    DataflowBuffer cb_out_weights(dfb::out_weights);
    DataflowBuffer cb_out_indices(dfb::out_indices);
    constexpr uint32_t width_tiles = get_arg(args::width_tiles);
    constexpr uint32_t scores_page_size = get_arg(args::scores_page_size);
    constexpr uint32_t bias_page_size = get_arg(args::bias_page_size);
    DataflowBuffer cb_sorted_group_scores(dfb::sorted_group_scores);
    DataflowBuffer cb_sorted_expert_indices_temp(dfb::sorted_expert_indices_temp);
    DataflowBuffer cb_expert_index_template(dfb::expert_index_template);
    DataflowBuffer cb_winning_group_scores(dfb::winning_group_scores);
    DataflowBuffer cb_winning_group_indices(dfb::winning_group_indices);

    constexpr uint32_t log_group_size = get_arg(args::log_group_size);
    constexpr uint32_t group_size = get_arg(args::group_size);
    constexpr uint32_t log_topk_groups = get_arg(args::log_topk_groups);
    constexpr uint32_t topk_groups = get_arg(args::topk_groups);
    constexpr uint32_t n_activated_experts = get_arg(args::n_activated_experts);
    constexpr uint32_t n_activated_expert_tiles = get_arg(args::n_activated_expert_tiles);

    DataflowBuffer cb_group_index_template(dfb::group_index_template);
    DataflowBuffer cb_top_experts_per_group(dfb::top_experts_per_group);
    DataflowBuffer cb_group_summed_scores(dfb::group_summed_scores);
    constexpr uint32_t summed_experts_per_group = get_arg(args::summed_experts_per_group);
    DataflowBuffer cb_sorted_group_order(dfb::sorted_group_order);
    DataflowBuffer cb_reduce_intermediate(dfb::reduce_intermediate);
    DataflowBuffer cb_final_indices_transposed(dfb::final_indices_transposed);
    DataflowBuffer cb_reduce_ones_scalar(dfb::reduce_ones_scalar);
    DataflowBuffer cb_epsilon_scalar(dfb::epsilon_scalar);
    DataflowBuffer cb_route_scale_scalar(dfb::route_scale_scalar);
    DataflowBuffer cb_normalized_scores(dfb::normalized_scores);
    DataflowBuffer cb_reciprocal_sums(dfb::reciprocal_sums);
    DataflowBuffer cb_gathered_sigmoid(dfb::gathered_sigmoid);

    constexpr uint32_t n_groups = get_arg(args::n_groups);
    constexpr uint32_t log_n_groups = get_arg(args::log_n_groups);
    constexpr uint32_t log_width_tiles = get_arg(args::log_width_tiles);
    constexpr bool stable_sort = get_arg(args::stable_sort) != 0;
    constexpr uint32_t score_func = get_arg(args::score_func);
    // The sort keys are full fp32 (the factory unpacks the score DFBs straight to DEST); the rank-tag sorts
    // compare them at 23 - GATE_TAG_BITS = 17 mantissa bits (exact ties keep the index order).
    constexpr bool rank_tag = stable_sort;

    constexpr uint32_t end_phase = log_group_size - 1;

    const uint32_t start_height_tile = get_arg(args::start_height_tile);
    const uint32_t end_height_tile = get_arg(args::end_height_tile);
    compute_kernel_hw_startup(dfb::in_scores, dfb::in_bias, dfb::biased_scores);

    for (uint32_t height_tile = start_height_tile; height_tile < end_height_tile; height_tile++) {
        // Activation and bias add in one pass straight from the raw inputs (no fp32 upcast pass), with the
        // bias added in full fp32 on the SFPU. The keys stay full fp32 through every sort.
        blocks::apply_score_func_add_bias<score_func, dump_biased_scores != 0>(
            cb_in_scores, cb_in_bias, cb_sigmoid_scores, cb_biased_scores, width_tiles, cb_biased_dump);
        // Note: cb_sigmoid_scores is NOT popped here - writer will pop it after gather

        if constexpr (n_groups == 1) {
            // Single expert group: grouping is a no-op, so select the top-k directly over the full
            // expert axis. blocks::topk is a general cross-tile top-k; feed it all width_tiles of
            // biased scores together with the identity expert-index template (0..experts-1).
            blocks::topk<
                stable_sort,
                /*indices_pretransposed=*/true,
                rank_tag,
                dfb::biased_scores,
                dfb::expert_index_template,
                dfb::final_indices_transposed,
                dfb::out_indices>(
                cb_biased_scores,
                cb_expert_index_template,
                cb_final_indices_transposed,
                cb_out_indices,
                width_tiles,
                log_width_tiles,
                n_activated_experts);
        } else {
            // Transpose tiles into dest and then perform topk_local_sort
            blocks::process_and_sort_tiles<stable_sort>(
                cb_biased_scores,
                cb_expert_index_template,
                cb_sorted_group_scores,
                cb_sorted_expert_indices_temp,
                width_tiles,
                false,
                false,
                end_phase);
            blocks::sum_top_experts_per_group(
                cb_top_experts_per_group, cb_group_summed_scores, summed_experts_per_group);
            blocks::topk_group_scores<stable_sort, rank_tag>(
                cb_group_summed_scores, cb_group_index_template, cb_sorted_group_order, false, false, log_n_groups - 1);
            // Winning-group tiles arrive in group-sum order, so positional rank tags are not an option here.
            blocks::topk<
                stable_sort,
                /*indices_pretransposed=*/false,
                /*rank_tag=*/false,
                dfb::winning_group_scores,
                dfb::winning_group_indices,
                dfb::final_indices_transposed,
                dfb::out_indices>(
                cb_winning_group_scores,
                cb_winning_group_indices,
                cb_final_indices_transposed,
                cb_out_indices,
                topk_groups,
                log_topk_groups,
                n_activated_experts);
        }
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

    // The writer pushes the scalars, and on the grouped path the index templates, once; pop them so every DFB
    // is left balanced (Quasar's kernel exit waits for every bound DFB to drain).
    cb_reduce_ones_scalar.wait_front(1);
    cb_reduce_ones_scalar.pop_front(1);
    cb_epsilon_scalar.wait_front(1);
    cb_epsilon_scalar.pop_front(1);
    cb_route_scale_scalar.wait_front(1);
    cb_route_scale_scalar.pop_front(1);
    if constexpr (n_groups != 1) {
        cb_expert_index_template.wait_front(width_tiles);
        cb_expert_index_template.pop_front(width_tiles);
        cb_group_index_template.wait_front(1);
        cb_group_index_template.pop_front(1);
    }
}
