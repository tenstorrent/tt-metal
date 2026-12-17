// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_routing_index_all_gather_device_operation.hpp"

#include <algorithm>
#include <optional>
#include <utility>

#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/operation.hpp"
#include "ttnn/operations/common/hash_without_rows.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/operations/ccl/shared_with_host/ccl_runtime_args.hpp"
#include "ttnn/operations/experimental/ccl/all_gather_async/device/all_gather_async_default_program_factory.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

namespace {

using ttnn::experimental::prim::AllGatherAsyncDeviceOperation;

// The all-gather's descriptor comes first in the merge, so its reader and writer are kernels 0 and 1 (the cache-hit
// semaphore refresh relies on it).
constexpr ttnn::AllGatherDescriptorArtifacts kAllGatherKernels{.reader_kernel_index = 0, .writer_kernel_index = 1};

// Rows of the compute grid the all-gather's worker and mux cores fill (row-major from the row offset).
uint32_t all_gather_rows(const ttnn::experimental::prim::AllGatherAsyncParams& ag, const Tensor& x, const Tensor& gathered) {
    const auto grid = x.device()->compute_with_storage_grid_size();
    const uint32_t workers = ttnn::experimental::prim::all_gather_async_num_workers_per_direction(
        ag, x, gathered.tensor_spec().compute_packed_buffer_size_bytes());
    const uint32_t cores = ag.num_links * 2 * (workers + (workers > 1 ? 1 : 0));
    return tt::div_up(cores, static_cast<uint32_t>(grid.x));
}

tt::tt_metal::ProgramDescriptor build_program_descriptor(
    const MoeRoutingIndexAllGatherParams& op,
    const ttnn::MeshCoordinate& coord,
    const MoeRoutingIndexAllGatherInputs& t,
    MoeRoutingIndexAllGatherResult& out) {
    auto ag = all_gather_part_descriptor(op.all_gather, coord, t.x, out[4]);
    const auto grid = t.x.device()->compute_with_storage_grid_size();
    MoeRoutingIndexDeviceOperation::tensor_return_value_t index_out{out[0], out[1], out[2], out[3]};
    const auto index_desc = routing_index_descriptor(
        op.index,
        {.indices = t.indices, .global_expert_idx_table = t.global_expert_idx_table},
        index_out,
        CoreCoord(grid.x, ag.free_rows));
    // the routing index's two kernels first (their row words are patched on a hit), the all-gather's after them
    return tt::tt_metal::merge_program_descriptors({index_desc, ag.desc});
}

constexpr size_t kIndexKernels = 2;

}  // namespace

AllGatherPart all_gather_part_descriptor(
    const ttnn::experimental::prim::AllGatherAsyncParams& ag,
    const ttnn::MeshCoordinate& coord,
    const Tensor& x,
    Tensor& gathered) {
    const auto grid = x.device()->compute_with_storage_grid_size();
    const uint32_t ag_rows = all_gather_rows(ag, x, gathered);
    TT_FATAL(ag_rows < grid.y, "the all-gather's cores ({} rows) leave no rows of the grid", ag_rows);
    const uint32_t free_rows = grid.y - ag_rows;

    const auto forward = ttnn::ccl::get_physical_neighbor_from_physical_coord(x, coord, 1, ag.topology, ag.cluster_axis);
    const auto backward =
        ttnn::ccl::get_physical_neighbor_from_physical_coord(x, coord, -1, ag.topology, ag.cluster_axis);
    const uint32_t ring_index = ttnn::ccl::get_linearized_index_from_physical_coord(x, coord, ag.cluster_axis);

    AllGatherPart part{.free_rows = free_rows};
    std::optional<ttnn::experimental::ccl::AllGatherFusedOpSignaler> no_signaler;
    const auto kernels = ttnn::build_all_gather_async_minimal_default_program_descriptor(
        part.desc,
        x,
        coord,
        forward,
        backward,
        gathered,
        ag.dim,
        ag.num_links,
        ag.ring_size,
        ring_index,
        ag.topology,
        ag.semaphore,
        ag.barrier_semaphore,
        ag.using_persistent_buffers,
        ag.sub_device_id,
        no_signaler,
        ag.chunks_per_sync,
        ag.num_workers_per_link,
        ag.num_buffers_per_channel,
        CoreCoord(0, free_rows),
        ag.reverse_order);
    TT_FATAL(
        kernels.reader_kernel_index == kAllGatherKernels.reader_kernel_index &&
            kernels.writer_kernel_index == kAllGatherKernels.writer_kernel_index,
        "the fused all-gather's reader / writer must be kernels 0 and 1 (got {}, {})",
        kernels.reader_kernel_index,
        kernels.writer_kernel_index);
    return part;
}

void apply_all_gather_part_runtime_args(
    tt::tt_metal::Program& program,
    const ttnn::experimental::prim::AllGatherAsyncParams& ag,
    const Tensor& x,
    size_t kernel_offset) {
    const ttnn::AllGatherDescriptorArtifacts kernels{
        .reader_kernel_index = kAllGatherKernels.reader_kernel_index + kernel_offset,
        .writer_kernel_index = kAllGatherKernels.writer_kernel_index + kernel_offset};
    ttnn::apply_all_gather_async_minimal_default_semaphore_args(program, kernels, ag.barrier_semaphore, ag.semaphore);
    const uint32_t input_Ht = ttnn::experimental::prim::all_gather_input_Ht(x);
    for (const size_t k : {kernels.reader_kernel_index, kernels.writer_kernel_index}) {
        tt::tt_metal::GetCommonRuntimeArgs(program, k)[ttnn::ccl::AllGatherCommonArgs::input_Ht] = input_Ht;
    }
}

std::tuple<ttnn::experimental::prim::AllGatherAsyncParams, ttnn::experimental::prim::AllGatherAsyncInputs>
all_gather_part_args(
    const Tensor& x,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel) {
    return ttnn::experimental::prim::all_gather_async_build_operation_args(
        x,
        /*persistent_output_buffer=*/std::nullopt,
        dim,
        multi_device_global_semaphore,
        num_links,
        x.memory_config(),
        topology,
        /*sub_device_id=*/std::nullopt,
        cluster_axis,
        /*use_optimal_ccl_for_llama=*/false,
        /*use_all_gather_async_llama_sharded=*/false,
        /*use_all_gather_async_via_broadcast=*/false,
        barrier_semaphore,
        chunks_per_sync,
        num_workers_per_link,
        num_buffers_per_channel,
        /*reverse_order=*/false,
        /*sub_core_grid=*/std::nullopt,
        /*optional_mesh_device=*/nullptr);
}

tt::tt_metal::WorkloadDescriptor MoeRoutingIndexAllGatherProgramFactory::create_workload_descriptor(
    const MoeRoutingIndexAllGatherParams& op,
    const MoeRoutingIndexAllGatherInputs& t,
    MoeRoutingIndexAllGatherResult& out,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor workload;
    const auto coords = tensor_coords.coords();
    workload.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        workload.programs.push_back({ttnn::MeshCoordinateRange(coord), build_program_descriptor(op, coord, t, out)});
    }
    return workload;
}

MoeRoutingIndexAllGatherMeshWorkloadFactory::cached_mesh_workload_t
MoeRoutingIndexAllGatherMeshWorkloadFactory::create_mesh_workload(
    const MoeRoutingIndexAllGatherParams& op,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const MoeRoutingIndexAllGatherInputs& t,
    MoeRoutingIndexAllGatherResult& out) {
    return descriptor_adapter_t::create_mesh_workload(op, tensor_coords, t, out);
}

void MoeRoutingIndexAllGatherMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const MoeRoutingIndexAllGatherParams& op,
    const MoeRoutingIndexAllGatherInputs& t,
    MoeRoutingIndexAllGatherResult& out) {
    descriptor_adapter_t::apply_descriptor(cached_workload, op, t, out);
    const auto grid = t.x.device()->compute_with_storage_grid_size();
    const CoreCoord index_grid(grid.x, grid.y - all_gather_rows(op.all_gather, t.x, out[4]));
    const auto words =
        routing_index_row_words(
            op.index, {.indices = t.indices, .global_expert_idx_table = t.global_expert_idx_table}, index_grid);
    const uint32_t rows_arg = routing_index_rows_arg(index_grid);
    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        apply_all_gather_part_runtime_args(program, op.all_gather, op.all_gather_inputs.input_tensor, kIndexKernels);
        for (size_t k = 0; k < kIndexKernels; ++k) {
            auto& args = tt::tt_metal::GetCommonRuntimeArgs(program, k);
            for (uint32_t w = 0; w < words.size(); ++w) {
                args[rows_arg + w] = words[w];
            }
        }
    }
}

void MoeRoutingIndexAllGatherDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    MoeRoutingIndexDeviceOperation::validate_on_program_cache_miss(
        op.index, {.indices = t.indices, .global_expert_idx_table = t.global_expert_idx_table});
    AllGatherAsyncDeviceOperation::validate_on_program_cache_miss(op.all_gather, op.all_gather_inputs);
    TT_FATAL(
        AllGatherAsyncDeviceOperation::select_program_factory(op.all_gather, op.all_gather_inputs).index() == 0,
        "moe_routing_index_all_gather runs the minimal default all-gather only");
    TT_FATAL(!t.x.memory_config().is_sharded(), "moe_routing_index_all_gather: x must be interleaved");
    TT_FATAL(!op.all_gather.sub_core_grid.has_value(), "moe_routing_index_all_gather takes no sub_core_grids");
}

void MoeRoutingIndexAllGatherDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& op, const tensor_args_t& t) {
    validate_on_program_cache_miss(op, t);
}

MoeRoutingIndexAllGatherDeviceOperation::spec_return_value_t
MoeRoutingIndexAllGatherDeviceOperation::compute_output_specs(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto [counts, offsets, x_row_index, combine_row_index] = MoeRoutingIndexDeviceOperation::compute_output_specs(
        op.index, {.indices = t.indices, .global_expert_idx_table = t.global_expert_idx_table});
    return {
        counts,
        offsets,
        x_row_index,
        combine_row_index,
        AllGatherAsyncDeviceOperation::compute_output_specs(op.all_gather, op.all_gather_inputs)};
}

MoeRoutingIndexAllGatherDeviceOperation::tensor_return_value_t
MoeRoutingIndexAllGatherDeviceOperation::create_output_tensors(
    const operation_attributes_t& op, const tensor_args_t& t) {
    auto [counts, offsets, x_row_index, combine_row_index] = MoeRoutingIndexDeviceOperation::create_output_tensors(
        op.index, {.indices = t.indices, .global_expert_idx_table = t.global_expert_idx_table});
    return {
        counts,
        offsets,
        x_row_index,
        combine_row_index,
        AllGatherAsyncDeviceOperation::create_output_tensors(op.all_gather, op.all_gather_inputs)};
}

std::vector<tt::tt_metal::TensorTopology> MoeRoutingIndexAllGatherDeviceOperation::compute_output_topologies(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto& index_topology = t.indices.tensor_topology();
    return {
        index_topology,
        index_topology,
        index_topology,
        index_topology,
        AllGatherAsyncDeviceOperation::compute_output_topologies(op.all_gather, op.all_gather_inputs).front()};
}

ttsl::hash::hash_t MoeRoutingIndexAllGatherDeviceOperation::compute_program_hash(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto& ag = op.all_gather;
    namespace common = ttnn::operations::common;
    // with row_capacity the rows are runtime words (override_runtime_arguments): the indices' and x's rows leave the
    // hash
    const bool row_free = op.index.row_capacity > 0;
    const auto rows_hash = [&](const Tensor& tensor) {
        return row_free ? common::hash_spec_without_rows(tensor)
                        : ttsl::hash::hash_objects_with_default_seed(tensor.tensor_spec());
    };
    return tt::tt_metal::operation::hash_operation<MoeRoutingIndexAllGatherDeviceOperation>(
        rows_hash(t.indices),
        t.global_expert_idx_table.tensor_spec(),
        rows_hash(t.x),
        op.index.num_experts,
        op.index.ring_size,
        op.index.experts_per_device,
        op.index.row_capacity,
        op.index.entries_capacity,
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

std::vector<ttnn::Tensor> moe_routing_index_all_gather(
    const ttnn::Tensor& indices,
    const ttnn::Tensor& global_expert_idx_table,
    uint32_t num_experts,
    uint32_t ring_size,
    uint32_t experts_per_device,
    const ttnn::Tensor& x,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel,
    uint32_t row_capacity,
    uint32_t entries_capacity) {
    namespace pc = ttnn::operations::experimental::moe_block::per_core_routed_expert;
    using Op = pc::MoeRoutingIndexAllGatherDeviceOperation;
    auto [ag, ag_inputs] = pc::all_gather_part_args(
        x,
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
            .index =
                {.num_experts = num_experts,
                 .ring_size = ring_size,
                 .experts_per_device = experts_per_device,
                 .row_capacity = row_capacity,
                 .entries_capacity = entries_capacity},
            .all_gather = std::move(ag),
            .all_gather_inputs = std::move(ag_inputs)},
        Op::tensor_args_t{.indices = indices, .global_expert_idx_table = global_expert_idx_table, .x = x});
}

}  // namespace ttnn::prim
