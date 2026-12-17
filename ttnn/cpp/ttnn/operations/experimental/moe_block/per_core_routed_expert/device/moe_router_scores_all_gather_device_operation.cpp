// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_router_scores_all_gather_device_operation.hpp"

#include <array>
#include <optional>
#include <utility>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/operation.hpp"
#include "ttnn/operations/common/hash_without_rows.hpp"
#include "ttnn/operations/ccl/shared_with_host/ccl_runtime_args.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

namespace {

using ttnn::experimental::prim::AllGatherAsyncDeviceOperation;

MoeRouterScoresDeviceOperation::tensor_args_t scores_args(const MoeRouterScoresAllGatherInputs& t) {
    return {.x = t.x, .gate = t.gate, .bias = t.bias};
}

tt::tt_metal::ProgramDescriptor build_program_descriptor(
    const MoeRouterScoresAllGatherParams& op,
    const ttnn::MeshCoordinate& coord,
    const MoeRouterScoresAllGatherInputs& t,
    MoeRouterScoresAllGatherResult& out) {
    auto ag = all_gather_part_descriptor(op.all_gather, coord, t.rows, out[2]);
    const auto grid = t.x.device()->compute_with_storage_grid_size();
    MoeRouterScoresDeviceOperation::tensor_return_value_t scores_out{out[0], out[1]};
    const auto scores_desc =
        router_scores_descriptor(op.scores, scores_args(t), scores_out, CoreCoord(grid.x, ag.free_rows));
    // the router's reader, writer and compute first (kernels 0 .. 2: their row words are patched on a hit), the
    // all-gather's after them
    return tt::tt_metal::merge_program_descriptors({scores_desc, ag.desc});
}

constexpr size_t kRouterKernels = 3;
// The router kernels' first row word: after the reader's 3 and the writer's 1 buffer addresses (compute: none).
constexpr std::array<uint32_t, kRouterKernels> kRouterRowsArg = {3, 1, 0};

}  // namespace

tt::tt_metal::WorkloadDescriptor MoeRouterScoresAllGatherProgramFactory::create_workload_descriptor(
    const MoeRouterScoresAllGatherParams& op,
    const MoeRouterScoresAllGatherInputs& t,
    MoeRouterScoresAllGatherResult& out,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor workload;
    const auto coords = tensor_coords.coords();
    workload.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        workload.programs.push_back({ttnn::MeshCoordinateRange(coord), build_program_descriptor(op, coord, t, out)});
    }
    return workload;
}

MoeRouterScoresAllGatherMeshWorkloadFactory::cached_mesh_workload_t
MoeRouterScoresAllGatherMeshWorkloadFactory::create_mesh_workload(
    const MoeRouterScoresAllGatherParams& op,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const MoeRouterScoresAllGatherInputs& t,
    MoeRouterScoresAllGatherResult& out) {
    return descriptor_adapter_t::create_mesh_workload(op, tensor_coords, t, out);
}

void MoeRouterScoresAllGatherMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const MoeRouterScoresAllGatherParams& op,
    const MoeRouterScoresAllGatherInputs& t,
    MoeRouterScoresAllGatherResult& out) {
    descriptor_adapter_t::apply_descriptor(cached_workload, op, t, out);
    const auto rows = router_row_words(t.x);
    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        apply_all_gather_part_runtime_args(program, op.all_gather, op.all_gather_inputs.input_tensor, kRouterKernels);
        for (size_t k = 0; k < kRouterKernels; ++k) {
            auto& args = tt::tt_metal::GetCommonRuntimeArgs(program, k);
            for (uint32_t w = 0; w < rows.size(); ++w) {
                args[kRouterRowsArg[k] + w] = rows[w];
            }
        }
    }
}

void MoeRouterScoresAllGatherDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    MoeRouterScoresDeviceOperation::validate_on_program_cache_miss(op.scores, scores_args(t));
    AllGatherAsyncDeviceOperation::validate_on_program_cache_miss(op.all_gather, op.all_gather_inputs);
    TT_FATAL(
        AllGatherAsyncDeviceOperation::select_program_factory(op.all_gather, op.all_gather_inputs).index() == 0,
        "moe_router_scores_all_gather runs the minimal default all-gather only");
    TT_FATAL(!t.rows.memory_config().is_sharded(), "moe_router_scores_all_gather: the rows must be interleaved");
    TT_FATAL(!op.all_gather.sub_core_grid.has_value(), "moe_router_scores_all_gather takes no sub_core_grids");
}

void MoeRouterScoresAllGatherDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& op, const tensor_args_t& t) {
    validate_on_program_cache_miss(op, t);
}

MoeRouterScoresAllGatherDeviceOperation::spec_return_value_t
MoeRouterScoresAllGatherDeviceOperation::compute_output_specs(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto [scores, biased] = MoeRouterScoresDeviceOperation::compute_output_specs(op.scores, scores_args(t));
    return {
        scores, biased, AllGatherAsyncDeviceOperation::compute_output_specs(op.all_gather, op.all_gather_inputs)};
}

MoeRouterScoresAllGatherDeviceOperation::tensor_return_value_t
MoeRouterScoresAllGatherDeviceOperation::create_output_tensors(
    const operation_attributes_t& op, const tensor_args_t& t) {
    auto [scores, biased] = MoeRouterScoresDeviceOperation::create_output_tensors(op.scores, scores_args(t));
    return {
        scores, biased, AllGatherAsyncDeviceOperation::create_output_tensors(op.all_gather, op.all_gather_inputs)};
}

std::vector<tt::tt_metal::TensorTopology> MoeRouterScoresAllGatherDeviceOperation::compute_output_topologies(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto& x_topology = t.x.tensor_topology();
    return {
        x_topology,
        x_topology,
        AllGatherAsyncDeviceOperation::compute_output_topologies(op.all_gather, op.all_gather_inputs).front()};
}

ttsl::hash::hash_t MoeRouterScoresAllGatherDeviceOperation::compute_program_hash(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto& ag = op.all_gather;
    namespace common = ttnn::operations::common;
    // row-free: the router's and the gather's row counts are runtime words (override_runtime_arguments)
    return tt::tt_metal::operation::hash_operation<MoeRouterScoresAllGatherDeviceOperation>(
        common::hash_spec_without_rows(t.x),
        t.gate.tensor_spec(),
        t.bias.tensor_spec(),
        common::hash_spec_without_rows(t.rows),
        op.scores.apply_sigmoid,
        op.scores.top_k,
        op.scores.route_scale,
        ag.dim,
        ag.num_links,
        ag.ring_size,
        ag.output_mem_config,
        ag.topology,
        ag.cluster_axis,
        ag.barrier_semaphore.has_value(),
        ag.chunks_per_sync,
        ag.num_workers_per_link,
        ag.num_buffers_per_channel);
}

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn::prim {

std::vector<ttnn::Tensor> moe_router_scores_all_gather(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    bool apply_sigmoid,
    const ttnn::Tensor& rows,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel,
    uint32_t top_k,
    float route_scale) {
    namespace pc = ttnn::operations::experimental::moe_block::per_core_routed_expert;
    using Op = pc::MoeRouterScoresAllGatherDeviceOperation;
    auto [ag, ag_inputs] = pc::all_gather_part_args(
        rows,
        dim,
        cluster_axis,
        multi_device_global_semaphore,
        barrier_semaphore,
        num_links,
        topology,
        chunks_per_sync,
        num_workers_per_link,
        num_buffers_per_channel);
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .scores = {.apply_sigmoid = apply_sigmoid, .top_k = top_k, .route_scale = route_scale},
            .all_gather = std::move(ag),
            .all_gather_inputs = std::move(ag_inputs)},
        Op::tensor_args_t{.x = x, .gate = gate, .bias = bias, .rows = rows});
}

}  // namespace ttnn::prim
