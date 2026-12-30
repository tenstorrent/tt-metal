// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/topk.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "ttnn/operations/reduction/topk/device/kernels/compute/topk_common_funcs.hpp"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

namespace blocks {
template <uint32_t cb_in_scores, uint32_t cb_sigmoid_scores, typename ScoresDFB, typename SigmoidDFB>
void sigmoid(ScoresDFB& cb_scores, SigmoidDFB& cb_sigmoid, uint32_t width_tiles) {
    // Perform sigmoid on scores
    // Reconfigure pack/unpack for bfloat16 after topk operations used UInt16
    for (uint32_t width_tile = 0; width_tile < width_tiles; width_tile++) {
        cb_scores.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_in_scores);
        // copy tile from scores cb to destination register 0
        copy_init(cb_in_scores);
        copy_tile(cb_in_scores, 0, 0);
        // perform sigmoid on tile
        sigmoid_tile_init();
        sigmoid_tile(0);
        tile_regs_commit();
        cb_scores.pop_front(1);

        cb_sigmoid.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_sigmoid_scores);
        pack_tile(0, cb_sigmoid_scores);
        tile_regs_release();
        cb_sigmoid.push_back(1);
    }
}

template <
    uint32_t cb_sigmoid_scores,
    uint32_t cb_in_bias,
    uint32_t cb_biased_scores,
    typename SigmoidDFB,
    typename BiasDFB,
    typename BiasedDFB>
void add_bias(SigmoidDFB& cb_sigmoid, BiasDFB& cb_bias, BiasedDFB& cb_biased, uint32_t width_tiles) {
    // Perform add bias on sigmoid scores
    add_init(cb_sigmoid_scores, cb_in_bias, false);
    cb_sigmoid.wait_front(width_tiles);
    for (uint32_t width_tile = 0; width_tile < width_tiles; width_tile++) {
        cb_bias.wait_front(1);
        tile_regs_acquire();
        add_tiles(cb_sigmoid_scores, cb_in_bias, width_tile, 0, 0);
        tile_regs_commit();
        cb_bias.pop_front(1);

        cb_biased.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_biased_scores);
        tile_regs_release();
        cb_biased.push_back(1);
    }
}

template <
    uint32_t cb_biased_scores,
    uint32_t cb_expert_index_template,
    uint32_t cb_sorted_group_scores,
    uint32_t cb_sorted_expert_indices_temp,
    typename BiasedDFB,
    typename ExpertIndexDFB,
    typename SortedScoresDFB,
    typename SortedIndicesTempDFB>
void process_and_sort_tiles(
    BiasedDFB& cb_biased,
    ExpertIndexDFB& cb_expert_index,
    SortedScoresDFB& cb_sorted_scores,
    SortedIndicesTempDFB& cb_sorted_indices_temp,
    uint32_t Wt,
    bool switch_dir,
    bool ascending,
    int end_phase) {
    topk_tile_init();
    // streaming in input and index tiles to transpose and bitonic local sort them, two tiles at a time
    cb_expert_index.wait_front(Wt);
    cb_biased.wait_front(Wt);
    for (uint32_t wt = 0; wt < Wt; wt += 2) {
        tile_regs_acquire();
        // transpose and unpack into dest regs
        reconfig_data_format_srca(cb_biased_scores);
        transpose_init(cb_biased_scores);
        transpose_tile(cb_biased_scores, wt, 0);
        transpose_tile(cb_biased_scores, wt + 1, 1);

        // transpose and unpack into dest regs
        reconfig_data_format_srca(cb_expert_index_template);
        transpose_init(cb_expert_index_template);
        transpose_tile(cb_expert_index_template, wt, 2);
        transpose_tile(cb_expert_index_template, wt + 1, 3);

        // llk_topk_sort -> inplace
        ckernel::topk_local_sort(0, (int)ascending, end_phase);
        tile_regs_commit();

        tile_regs_wait();
        // pack sorted score tiles
        pack_reconfig_data_format(cb_sorted_group_scores);
        cb_sorted_scores.reserve_back(1);
        pack_tile(0, cb_sorted_group_scores);
        cb_sorted_scores.push_back(1);

        cb_sorted_scores.reserve_back(1);
        pack_tile(1, cb_sorted_group_scores);
        cb_sorted_scores.push_back(1);

        // pack sorted index tiles
        pack_reconfig_data_format(cb_sorted_expert_indices_temp);
        cb_sorted_indices_temp.reserve_back(1);
        pack_tile(2, cb_sorted_expert_indices_temp);
        cb_sorted_indices_temp.push_back(1);

        cb_sorted_indices_temp.reserve_back(1);
        pack_tile(3, cb_sorted_expert_indices_temp);
        cb_sorted_indices_temp.push_back(1);

        cb_sorted_indices_temp.wait_front(2);
        cb_sorted_indices_temp.pop_front(2);

        tile_regs_release();
        ascending = switch_dir ? !ascending : ascending;
    }
}

template <
    uint32_t cb_top_experts_per_group,
    uint32_t cb_group_summed_scores,
    typename TopExpertsDFB,
    typename GroupSummedDFB>
void sum_top_experts_per_group(
    TopExpertsDFB& cb_top_experts, GroupSummedDFB& cb_group_summed, uint32_t summed_experts_per_group) {
    // sum the top experts_per_group rows for each group
    reconfig_data_format(cb_top_experts_per_group, cb_top_experts_per_group);
    add_init(cb_top_experts_per_group, cb_top_experts_per_group, true);
    cb_top_experts.wait_front(summed_experts_per_group);

    tile_regs_acquire();
    for (uint32_t i = 0; i < summed_experts_per_group; i += 2) {
        add_tiles(cb_top_experts_per_group, cb_top_experts_per_group, i, i + 1, 0);
    }
    tile_regs_commit();

    cb_top_experts.pop_front(summed_experts_per_group);

    cb_group_summed.reserve_back(1);

    tile_regs_wait();
    pack_reconfig_data_format(cb_group_summed_scores);
    pack_tile(0, cb_group_summed_scores);
    tile_regs_release();

    cb_group_summed.push_back(1);
}

template <
    uint32_t cb_group_summed_scores,
    uint32_t cb_group_index_template,
    uint32_t cb_sorted_group_order,
    typename GroupSummedDFB,
    typename GroupIndexDFB,
    typename SortedOrderDFB>
void topk_group_scores(
    GroupSummedDFB& cb_group_summed,
    GroupIndexDFB& cb_group_index,
    SortedOrderDFB& cb_sorted_order,
    bool switch_dir,
    bool ascending,
    int log_topk_groups) {
    topk_tile_init();

    // Sort single input and index tile that have already ben transposed.
    // local sort into k groups
    cb_group_summed.wait_front(1);
    cb_group_index.wait_front(1);

    tile_regs_acquire();
    // copy scores tiles to dest reg 0 and index tiles to dest reg 2
    copy_init(cb_group_summed_scores);
    copy_tile(cb_group_summed_scores, 0, 0);
    reconfig_data_format_srca(cb_group_summed_scores, cb_group_index_template);
    copy_init(cb_group_index_template);
    copy_tile(cb_group_index_template, 0, 2);

    // llk_topk_sort -> inplace
    ckernel::topk_local_sort(0, (int)ascending, log_topk_groups);

    tile_regs_commit();

    cb_group_summed.pop_front(1);
    // don't pop group indices as it gets reused for the next tile heights

    cb_sorted_order.reserve_back(1);

    tile_regs_wait();
    // pack index tile into cb_sorted_group_order
    pack_reconfig_data_format(cb_sorted_group_order);
    pack_tile(2, cb_sorted_group_order);
    tile_regs_release();

    cb_sorted_order.push_back(1);
}

template <uint32_t input_cb_index, uint32_t output_cb_index, typename InputDFB, typename OutputDFB>
void transpose_and_pack(InputDFB& cb_input, OutputDFB& cb_output, const uint32_t tiles) {
    reconfig_data_format_srca(input_cb_index);
    transpose_init(input_cb_index);
    pack_reconfig_data_format(output_cb_index);
    for (uint32_t i = 0; i < tiles; i++) {
        cb_input.wait_front(1);

        tile_regs_acquire();
        transpose_tile(input_cb_index, 0, 0);
        tile_regs_commit();

        cb_input.pop_front(1);

        cb_output.reserve_back(1);

        tile_regs_wait();
        pack_tile(0, output_cb_index);
        tile_regs_release();

        cb_output.push_back(1);
    }
}

template <
    uint32_t cb_winning_group_scores,
    uint32_t cb_winning_group_indices,
    uint32_t cb_final_indices_transposed,
    uint32_t cb_out_indices,
    typename WinningScoresDFB,
    typename WinningIndicesDFB,
    typename FinalIndicesDFB,
    typename OutIndicesDFB>
// Out of line, as main's untemplated topk was: inlined into the per-row loop it costs about 6% device time on WH.
__attribute__((noinline)) void topk(
    WinningScoresDFB& cb_winning_scores,
    WinningIndicesDFB& cb_winning_indices,
    FinalIndicesDFB& cb_final_indices,
    OutIndicesDFB& cb_indices,
    const uint32_t tiles,
    const uint32_t log_tiles,
    const uint32_t k,
    const uint32_t logk) {
    bool switch_dir = (k == 64);
    bool ascending = false;
    int end_phase = (tiles <= 2) ? log_tiles - 1 : 5;

    topk_tile_init();
    cb_winning_scores.wait_front(tiles);
    cb_winning_indices.wait_front(tiles);

    tile_regs_acquire();
    // local sort first two tiles:

    // transpose and unpack into dest regs
    reconfig_data_format_srca(cb_winning_group_scores);
    transpose_init(cb_winning_group_scores);
    transpose_tile(cb_winning_group_scores, 0, 0);
    transpose_tile(cb_winning_group_scores, 1, 1);

    // transpose and unpack into dest regs
    reconfig_data_format_srca(cb_winning_group_indices);
    transpose_init(cb_winning_group_indices);
    transpose_tile(cb_winning_group_indices, 0, 2);
    transpose_tile(cb_winning_group_indices, 1, 3);
    // llk_topk_sort -> inplace
    ckernel::topk_local_sort(0, (int)ascending, 4);
    ckernel::topk_merge(0, 0, 32);

    // Use insertion sort; discard lower half and keep upper half
    // Compare upper half with the next tile; insert into correct position
    for (uint32_t j = 2; j < tiles; j++) {
        reconfig_data_format_srca(cb_winning_group_scores);
        transpose_init(cb_winning_group_scores);
        transpose_tile(cb_winning_group_scores, j, 1);

        reconfig_data_format_srca(cb_winning_group_indices);
        transpose_init(cb_winning_group_indices);
        transpose_tile(cb_winning_group_indices, j, 3);

        ckernel::topk_local_sort(0, (int)ascending, 4);
        ckernel::topk_merge(0, 0, 32);
    }
    ckernel::topk_rebuild(0, (int)ascending, 0, 32, 5, true);
    tile_regs_commit();

    cb_winning_scores.pop_front(tiles);
    cb_winning_indices.pop_front(tiles);

    cb_final_indices.reserve_back(1);

    tile_regs_wait();
    pack_reconfig_data_format(cb_final_indices_transposed);
    pack_tile(2, cb_final_indices_transposed);
    tile_regs_release();

    cb_final_indices.push_back(1);

    transpose_and_pack<cb_final_indices_transposed, cb_out_indices>(cb_final_indices, cb_indices, 1);
}

template <
    uint32_t cb_gathered_sigmoid,
    uint32_t cb_reduce_ones_scalar,
    uint32_t cb_reduce_intermediate,
    uint32_t cb_reciprocal_sums,
    uint32_t cb_epsilon_scalar,
    uint32_t cb_normalized_scores,
    typename GatheredDFB,
    typename ReduceOnesDFB,
    typename ReduceInterDFB,
    typename ReciprocalDFB,
    typename EpsilonDFB,
    typename NormalizedDFB>
void normalize_scores(
    GatheredDFB& cb_gathered,
    ReduceOnesDFB& cb_reduce_ones,
    ReduceInterDFB& cb_reduce_inter,
    ReciprocalDFB& cb_reciprocal,
    EpsilonDFB& cb_epsilon,
    NormalizedDFB& cb_normalized) {
    // 1. Sum row (experts) to get row vector of sums [1, 32]
    compute_kernel_lib::reduce<
        PoolType::SUM,
        ReduceDim::REDUCE_ROW,
        cb_gathered_sigmoid,
        cb_reduce_ones_scalar,
        cb_reduce_intermediate,
        compute_kernel_lib::ReduceInputPolicy::WaitUpfrontNoPop>(
        cb_gathered, cb_reduce_ones, cb_reduce_inter, compute_kernel_lib::ReduceInputBlockShape::single());

    // 2. Add epsilon to intermediate results
    cb_epsilon.wait_front(1);
    cb_reduce_inter.wait_front(1);

    reconfig_data_format(cb_reduce_intermediate, cb_epsilon_scalar);

    tile_regs_acquire();
    add_bcast_scalar_init(cb_reduce_intermediate, cb_epsilon_scalar);
    add_tiles_bcast<BroadcastType::SCALAR>(cb_reduce_intermediate, cb_epsilon_scalar, 0, 0, 0);

    // 4. Recip
    recip_tile_init();
    recip_tile(0);
    tile_regs_commit();

    cb_reduce_inter.pop_front(1);

    cb_reciprocal.reserve_back(1);

    // 5. Pack reciprocals
    tile_regs_wait();
    pack_reconfig_data_format(cb_reciprocal_sums);
    pack_tile(0, cb_reciprocal_sums);
    tile_regs_release();

    cb_reciprocal.push_back(1);

    // 6. Broadcast multiply
    cb_reciprocal.wait_front(1);

    tile_regs_acquire();
    mul_bcast_cols_init(cb_gathered_sigmoid, cb_reciprocal_sums);
    mul_tiles_bcast<BroadcastType::COL>(cb_gathered_sigmoid, cb_reciprocal_sums, 0, 0, 0);  // tile *= 1/(sum_col(tile))
    tile_regs_commit();

    cb_reciprocal.pop_front(1);
    cb_gathered.pop_front(1);

    cb_normalized.reserve_back(1);

    tile_regs_wait();
    pack_reconfig_data_format(cb_normalized_scores);
    pack_tile(0, cb_normalized_scores);
    tile_regs_release();

    cb_normalized.push_back(1);
}

template <
    uint32_t cb_normalized_scores,
    uint32_t cb_route_scale_scalar,
    uint32_t cb_out_weights,
    typename NormalizedDFB,
    typename RouteScaleDFB,
    typename OutDFB>
void scale(NormalizedDFB& cb_normalized, RouteScaleDFB& cb_route_scale, OutDFB& cb_out) {
    cb_normalized.wait_front(1);
    cb_route_scale.wait_front(1);
    mul_bcast_scalar_init(cb_normalized_scores, cb_route_scale_scalar);

    tile_regs_acquire();
    mul_tiles_bcast<BroadcastType::SCALAR>(cb_normalized_scores, cb_route_scale_scalar, 0, 0, 0);
    tile_regs_commit();

    cb_normalized.pop_front(1);

    cb_out.reserve_back(1);

    tile_regs_wait();
    pack_tile(0, cb_out_weights);
    tile_regs_release();

    cb_out.push_back(1);
}

}  // namespace blocks

void kernel_main() {
    // Dataflow buffer indices
    constexpr uint32_t cb_in_scores = dfb::in_scores;
    constexpr uint32_t cb_in_bias = dfb::in_bias;
    constexpr uint32_t cb_sigmoid_scores = dfb::sigmoid_scores;
    constexpr uint32_t cb_biased_scores = dfb::biased_scores;
    constexpr uint32_t cb_out_weights = dfb::out_weights;
    constexpr uint32_t cb_out_indices = dfb::out_indices;
    constexpr uint32_t width_tiles = get_arg(args::width_tiles);
    constexpr uint32_t scores_page_size = get_arg(args::scores_page_size);
    constexpr uint32_t bias_page_size = get_arg(args::bias_page_size);
    constexpr uint32_t cb_sorted_group_scores = dfb::sorted_group_scores;
    constexpr uint32_t cb_sorted_expert_indices_temp = dfb::sorted_expert_indices_temp;
    constexpr uint32_t cb_expert_index_template = dfb::expert_index_template;
    constexpr uint32_t cb_winning_group_scores = dfb::winning_group_scores;
    constexpr uint32_t cb_winning_group_indices = dfb::winning_group_indices;

    constexpr uint32_t log_group_size = get_arg(args::log_group_size);
    constexpr uint32_t group_size = get_arg(args::group_size);
    constexpr uint32_t log_topk_groups = get_arg(args::log_topk_groups);
    constexpr uint32_t topk_groups = get_arg(args::topk_groups);
    constexpr uint32_t n_activated_experts = get_arg(args::n_activated_experts);
    constexpr uint32_t log_n_activated_experts = get_arg(args::log_n_activated_experts);
    constexpr uint32_t n_activated_expert_tiles = get_arg(args::n_activated_expert_tiles);

    constexpr uint32_t cb_group_index_template = dfb::group_index_template;
    constexpr uint32_t cb_top_experts_per_group = dfb::top_experts_per_group;
    constexpr uint32_t cb_group_summed_scores = dfb::group_summed_scores;
    constexpr uint32_t summed_experts_per_group = get_arg(args::summed_experts_per_group);
    constexpr uint32_t cb_sorted_group_order = dfb::sorted_group_order;
    constexpr uint32_t cb_reduce_intermediate = dfb::reduce_intermediate;
    constexpr uint32_t cb_final_indices_transposed = dfb::final_indices_transposed;
    constexpr uint32_t cb_reduce_ones_scalar = dfb::reduce_ones_scalar;
    constexpr uint32_t cb_epsilon_scalar = dfb::epsilon_scalar;
    constexpr uint32_t cb_route_scale_scalar = dfb::route_scale_scalar;
    constexpr uint32_t cb_normalized_scores = dfb::normalized_scores;
    constexpr uint32_t cb_reciprocal_sums = dfb::reciprocal_sums;
    constexpr uint32_t cb_gathered_sigmoid = dfb::gathered_sigmoid;

    constexpr uint32_t n_groups = get_arg(args::n_groups);
    constexpr uint32_t log_n_groups = get_arg(args::log_n_groups);

    constexpr uint32_t end_phase = log_group_size - 1;

    const uint32_t start_height_tile = get_arg(args::start_height_tile);
    const uint32_t end_height_tile = get_arg(args::end_height_tile);

    DataflowBuffer cb_scores(cb_in_scores);
    DataflowBuffer cb_bias(cb_in_bias);
    DataflowBuffer cb_sigmoid(cb_sigmoid_scores);
    DataflowBuffer cb_biased(cb_biased_scores);
    DataflowBuffer cb_out(cb_out_weights);
    DataflowBuffer cb_indices(cb_out_indices);
    DataflowBuffer cb_sorted_scores(cb_sorted_group_scores);
    DataflowBuffer cb_sorted_indices_temp(cb_sorted_expert_indices_temp);
    DataflowBuffer cb_expert_index(cb_expert_index_template);
    DataflowBuffer cb_winning_scores(cb_winning_group_scores);
    DataflowBuffer cb_winning_indices(cb_winning_group_indices);
    DataflowBuffer cb_group_index(cb_group_index_template);
    DataflowBuffer cb_top_experts(cb_top_experts_per_group);
    DataflowBuffer cb_group_summed(cb_group_summed_scores);
    DataflowBuffer cb_sorted_order(cb_sorted_group_order);
    DataflowBuffer cb_reduce_inter(cb_reduce_intermediate);
    DataflowBuffer cb_final_indices(cb_final_indices_transposed);
    DataflowBuffer cb_reduce_ones(cb_reduce_ones_scalar);
    DataflowBuffer cb_epsilon(cb_epsilon_scalar);
    DataflowBuffer cb_route_scale(cb_route_scale_scalar);
    DataflowBuffer cb_normalized(cb_normalized_scores);
    DataflowBuffer cb_reciprocal(cb_reciprocal_sums);
    DataflowBuffer cb_gathered(cb_gathered_sigmoid);

    compute_kernel_hw_startup(cb_in_scores, cb_in_bias, cb_biased_scores);

    for (uint32_t height_tile = start_height_tile; height_tile < end_height_tile; height_tile++) {
        blocks::sigmoid<cb_in_scores, cb_sigmoid_scores>(cb_scores, cb_sigmoid, width_tiles);

        // Perform add bias on sigmoid scores
        blocks::add_bias<cb_sigmoid_scores, cb_in_bias, cb_biased_scores>(cb_sigmoid, cb_bias, cb_biased, width_tiles);
        // Note: cb_sigmoid_scores is NOT popped here - writer will pop it after gather
        // Transpose tiles into dest and then perform topk_local_sort
        blocks::process_and_sort_tiles<
            cb_biased_scores,
            cb_expert_index_template,
            cb_sorted_group_scores,
            cb_sorted_expert_indices_temp>(
            cb_biased, cb_expert_index, cb_sorted_scores, cb_sorted_indices_temp, width_tiles, false, false, end_phase);
        blocks::sum_top_experts_per_group<cb_top_experts_per_group, cb_group_summed_scores>(
            cb_top_experts, cb_group_summed, summed_experts_per_group);
        blocks::topk_group_scores<cb_group_summed_scores, cb_group_index_template, cb_sorted_group_order>(
            cb_group_summed, cb_group_index, cb_sorted_order, false, false, log_n_groups - 1);
        blocks::topk<cb_winning_group_scores, cb_winning_group_indices, cb_final_indices_transposed, cb_out_indices>(
            cb_winning_scores,
            cb_winning_indices,
            cb_final_indices,
            cb_indices,
            topk_groups,
            log_topk_groups,
            n_activated_experts,
            log_n_activated_experts);
        blocks::normalize_scores<
            cb_gathered_sigmoid,
            cb_reduce_ones_scalar,
            cb_reduce_intermediate,
            cb_reciprocal_sums,
            cb_epsilon_scalar,
            cb_normalized_scores>(
            cb_gathered, cb_reduce_ones, cb_reduce_inter, cb_reciprocal, cb_epsilon, cb_normalized);
        blocks::scale<cb_normalized_scores, cb_route_scale_scalar, cb_out_weights>(
            cb_normalized, cb_route_scale, cb_out);
    }

    // The writer pushes the index templates and scalars once for every row: release them at exit so every DFB drains.
    cb_expert_index.wait_front(width_tiles);
    cb_expert_index.pop_front(width_tiles);
    cb_group_index.wait_front(1);
    cb_group_index.pop_front(1);
    cb_reduce_ones.wait_front(1);
    cb_reduce_ones.pop_front(1);
    cb_epsilon.wait_front(1);
    cb_epsilon.pop_front(1);
    cb_route_scale.wait_front(1);
    cb_route_scale.pop_front(1);
}
