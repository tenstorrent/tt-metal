// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_cyclic_sdpa_bw_program_factory.hpp"

#include <vector>

#include "metal/ops/common/ring_sdpa_utils.hpp"
#include "metal/ops/cyclic_sdpa_bw/device/cyclic_sdpa_bw_device_operation_types.hpp"

namespace ttml::metal::ops::ring_cyclic_sdpa_bw {

namespace {

namespace cyclic = ttml::metal::ops::cyclic_sdpa_bw::device;

// What this chip computes at this ring step, and with which schedule.
//
// The decision is the same one ring_sdpa_bw makes, from the same helper, so
// the two implementations skip exactly the same (chip, step) pairs and a
// comparison between them is not quietly comparing different work. What
// differs is only what an executing chip runs: the causal schedule on the
// diagonal chunk pair, the dense one on an earlier chunk.
struct StepPlan {
    bool execute{};
    AttentionMaskType mask_type{AttentionMaskType::Causal};
    // ZigZag only: the chunk pairs this chip runs, as slices of one program.
    uint32_t sequence_chunks{1U};
    std::vector<uint32_t> row_chunks{};
    std::vector<uint32_t> col_chunks{};
};

// The chunk pairs (row = local Q chunk, col = visiting K/V chunk) of one
// zig-zag launch on this chip. The same work as ring_attention_sdpa's
// zig-zag path issues as a cross call plus a ZigZag ring_sdpa_bw call, from
// the same helpers, so the two backends cannot pick different pairs.
StepPlan zigzag_plan(const operation_attributes_t& args, uint32_t device_ring_id) {
    StepPlan plan{.execute = true, .mask_type = args.mask_type, .sequence_chunks = 2U};
    const auto add = [&](uint32_t row, uint32_t col) {
        plan.row_chunks.push_back(row);
        plan.col_chunks.push_back(col);
    };
    if (args.step == 0U) {
        // Every chip holds its own K/V: two causal triangles and the full
        // block of chunk 1's queries over chunk 0's keys.
        if (args.mask_type == AttentionMaskType::Causal) {
            add(0U, 0U);
            add(1U, 1U);
        } else {
            add(1U, 0U);
        }
        return plan;
    }
    TT_FATAL(
        args.mask_type == AttentionMaskType::None,
        "Zig-zag ring step {} has only full blocks; launch it with mask None",
        args.step);
    // (1, 0) first: a caller running one pair per launch would issue it on
    // every chip; the diagonal pair is the one that depends on the source.
    add(1U, 0U);
    const auto work = ops::get_ring_step_work(
        device_ring_id,
        args.step,
        args.ring_size,
        AttentionMaskType::Causal,
        args.ring_direction,
        RingLoadBalancing::ZigZag);
    add(work.chunk, work.chunk);
    return plan;
}

StepPlan plan_for(const operation_attributes_t& args, uint32_t device_ring_id) {
    if (args.load_balancing == RingLoadBalancing::ZigZag) {
        return zigzag_plan(args, device_ring_id);
    }
    const auto [should_execute, effective_mask_type] = ops::get_device_execution_info(
        device_ring_id, args.step, args.ring_size, args.mask_type, args.ring_direction);
    return {should_execute, effective_mask_type, 1U, {}, {}};
}

cyclic::operation_attributes_t cyclic_attrs(const operation_attributes_t& args, const StepPlan& plan) {
    return cyclic::operation_attributes_t{
        .rows_per_block_tiles = args.rows_per_block_tiles,
        .mask_type = plan.mask_type,
        .use_barrier = args.use_barrier,
        .accumulate_into_outputs = args.accumulate_into_outputs,
        .sequence_chunks = plan.sequence_chunks,
        .row_chunks = plan.row_chunks,
        .col_chunks = plan.col_chunks,
        .grad_query_in_tile_transposed = args.grad_query_in_tile_transposed,
        .grad_query_out_tile_transposed = args.grad_query_out_tile_transposed,
        .kv_partials = args.kv_partials};
}

cyclic::tensor_args_t cyclic_tensors(const tensor_args_t& t, tensor_return_value_t& out) {
    return cyclic::tensor_args_t{
        .query = t.query,
        .key = t.key,
        .value = t.value,
        .grad_output = t.grad_output,
        .log_sum_exp = t.log_sum_exp,
        .row_scalar = t.row_scalar,
        .preallocated_grad_query = out[0],
        .preallocated_grad_key = out[1],
        .preallocated_grad_value = out[2]};
}

}  // namespace

RingCyclicSDPABackwardProgramFactory::cached_mesh_workload_t
RingCyclicSDPABackwardProgramFactory::create_mesh_workload(
    const operation_attributes_t& args,
    const ttnn::MeshCoordinateRangeSet& /*tensor_coords*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    auto* mesh_device = tensor_args.query.device();
    const auto mesh_shape = mesh_device->shape();

    tt::tt_metal::distributed::MeshWorkload mesh_workload;
    std::unordered_map<tt::tt_metal::distributed::MeshCoordinateRange, shared_variables_t> shared_vars;

    for (const auto& mesh_coord : ttnn::MeshCoordinateRange(mesh_shape)) {
        const uint32_t device_ring_id = mesh_coord[args.ring_axis];
        const auto plan = plan_for(args, device_ring_id);
        if (!plan.execute) {
            // No program at all, not an empty one: a chip that receives
            // kernels but no runtime arguments waits forever on semaphores
            // nobody posts to.
            continue;
        }

        auto attrs = cyclic_attrs(args, plan);
        auto tensors = cyclic_tensors(tensor_args, tensor_return_value);
        auto cached_program =
            cyclic::CyclicSDPABackwardProgramFactory::create(attrs, tensors, tensor_return_value);

        ttnn::MeshCoordinateRange single_coord_range{mesh_coord};
        shared_vars[single_coord_range] = std::move(cached_program.shared_variables);
        mesh_workload.add_program(single_coord_range, std::move(cached_program.program));
    }

    return cached_mesh_workload_t(std::move(mesh_workload), std::move(shared_vars));
}

void RingCyclicSDPABackwardProgramFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    for (auto& [coord_range, program] : cached_workload.workload.get_programs()) {
        auto& shared = cached_workload.shared_variables.at(coord_range);
        const uint32_t device_ring_id = coord_range.start_coord()[args.ring_axis];
        const auto plan = plan_for(args, device_ring_id);

        auto attrs = cyclic_attrs(args, plan);
        auto tensors = cyclic_tensors(tensor_args, tensor_return_value);
        auto proxy = cyclic::CyclicSDPABackwardProgramFactory::cached_program_t::proxy(program, shared);
        cyclic::CyclicSDPABackwardProgramFactory::override_runtime_arguments(
            proxy, attrs, tensors, tensor_return_value);
    }
}

}  // namespace ttml::metal::ops::ring_cyclic_sdpa_bw
