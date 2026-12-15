// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_experts_all_gather_device_operation.hpp"

#include <string>
#include <utility>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "moe_routing_index_all_gather_device_operation.hpp"
#include "per_core_routed_expert_ffn_device_operation.hpp"
#include "per_core_routed_expert_ffn_program_factory.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

namespace {

using ttnn::experimental::prim::AllGatherAsyncDeviceOperation;

constexpr const char* EXPERTS_AG_KERNELS =
    "ttnn/cpp/ttnn/operations/experimental/moe_block/per_core_routed_expert/device/kernels/";

PerCoreRoutedExpertFfnInputs experts_ag_inputs(const MoeExpertsAllGatherInputs& t, const Tensor& gathered) {
    PerCoreRoutedExpertFfnInputs e = t.experts;
    e.x_tail = gathered;
    return e;
}

tt::tt_metal::ProgramDescriptor experts_ag_program(
    const MoeExpertsAllGatherParams& op,
    const ttnn::MeshCoordinate& coord,
    const MoeExpertsAllGatherInputs& t,
    MoeExpertsAllGatherResult& out) {
    using tt::tt_metal::KernelDescriptor;
    auto ag = all_gather_part_descriptor(op.all_gather, coord, t.x_rest, out[1]);
    auto* device = t.x_rest.device();
    const auto full = device->compute_with_storage_grid_size();
    const CoreCoord grid(full.x, ag.free_rows);

    // the all-gather's workers: the phased copies of its reader and writer (no later phases), each adding 1 to the
    // gate semaphore of every expert core when done
    auto& reader = ag.desc.kernels[0];
    auto& writer = ag.desc.kernels[1];
    TT_FATAL(
        reader.kernel_source.ends_with("minimal_default_reader.cpp") &&
            writer.kernel_source.ends_with("minimal_default_writer.cpp"),
        "moe_experts_all_gather: the all-gather's reader / writer must be kernels 0 and 1");
    reader.kernel_source = std::string(EXPERTS_AG_KERNELS) + "moe_ag_phased_reader.cpp";
    writer.kernel_source = std::string(EXPERTS_AG_KERNELS) + "moe_ag_phased_writer.cpp";
    const auto worker_cores = tt::tt_metal::corerange_to_cores(reader.core_ranges, std::nullopt, true);
    const uint32_t signals = 2 * static_cast<uint32_t>(worker_cores.size());  // a reader and a writer each

    const ExpertTailGate gate{.grid = grid, .semaphore_id = 0, .count = signals, .batches = op.batches};
    auto experts_desc = PerCoreRoutedExpertFfnProgramFactory::create_descriptor(
        op.experts, experts_ag_inputs(t, out[1]), out[0], std::nullopt, std::nullopt, gate);
    auto desc = tt::tt_metal::merge_program_descriptors({ag.desc, experts_desc});

    const CoreRangeSet expert_cores(CoreRange(CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1)));
    const uint32_t gate_sem = ttnn::experimental::ccl::add_semaphore_descriptor(desc, expert_cores);
    for (auto& k : desc.kernels) {
        for (auto& [name, value] : k.named_compile_time_args) {
            if (name == "tail_gate_sem") {
                value = gate_sem;
            }
        }
    }
    KernelDescriptor::RTArgList done;
    done.push_back(0u);  // no later phases
    done.push_back(static_cast<uint32_t>(grid.x * grid.y));
    done.push_back(gate_sem);
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            const auto c = device->worker_core_from_logical_core(CoreCoord{x, y});
            done.push_back(static_cast<uint32_t>(c.x | (c.y << 16)));
        }
    }
    desc.kernels[0].emplace_common_runtime_args(done);
    desc.kernels[1].emplace_common_runtime_args(done);
    return desc;
}

}  // namespace

tt::tt_metal::WorkloadDescriptor MoeExpertsAllGatherProgramFactory::create_workload_descriptor(
    const MoeExpertsAllGatherParams& op,
    const MoeExpertsAllGatherInputs& t,
    MoeExpertsAllGatherResult& out,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor workload;
    const auto coords = tensor_coords.coords();
    workload.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        workload.programs.push_back({ttnn::MeshCoordinateRange(coord), experts_ag_program(op, coord, t, out)});
    }
    return workload;
}

MoeExpertsAllGatherMeshWorkloadFactory::cached_mesh_workload_t
MoeExpertsAllGatherMeshWorkloadFactory::create_mesh_workload(
    const MoeExpertsAllGatherParams& op,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const MoeExpertsAllGatherInputs& t,
    MoeExpertsAllGatherResult& out) {
    return descriptor_adapter_t::create_mesh_workload(op, tensor_coords, t, out);
}

void MoeExpertsAllGatherMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const MoeExpertsAllGatherParams& op,
    const MoeExpertsAllGatherInputs& t,
    MoeExpertsAllGatherResult& out) {
    descriptor_adapter_t::apply_descriptor(cached_workload, op, t, out);
    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        apply_all_gather_part_semaphores(program, op.all_gather);
    }
}

void MoeExpertsAllGatherDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    TT_FATAL(!t.experts.x_tail.has_value(), "moe_experts_all_gather: the gathered x_rest is the experts' x_tail");
    TT_FATAL(op.experts.x_indexed, "moe_experts_all_gather: needs x_row_index (units of one batch's rows)");
    TT_FATAL(op.batches >= 1, "moe_experts_all_gather: batches must be >= 1");
    PerCoreRoutedExpertFfnDeviceOperation::validate_on_program_cache_miss(op.experts, t.experts);
    AllGatherAsyncDeviceOperation::validate_on_program_cache_miss(op.all_gather, op.all_gather_inputs);
    TT_FATAL(
        AllGatherAsyncDeviceOperation::select_program_factory(op.all_gather, op.all_gather_inputs).index() == 0,
        "moe_experts_all_gather runs the minimal default all-gather only");
    TT_FATAL(
        op.all_gather.topology == ttnn::ccl::Topology::Ring && !op.all_gather.reverse_order &&
            !op.all_gather.sub_core_grid.has_value(),
        "moe_experts_all_gather: a plain ring all-gather (its phased reader / writer)");
    TT_FATAL(!t.x_rest.memory_config().is_sharded(), "moe_experts_all_gather: x_rest must be interleaved");
    TT_FATAL(
        t.x_rest.dtype() == t.experts.x.dtype() && t.x_rest.layout() == t.experts.x.layout() &&
            t.x_rest.logical_shape()[-1] == t.experts.x.logical_shape()[-1],
        "moe_experts_all_gather: x_rest must have x's dtype, layout and last dim");
}

void MoeExpertsAllGatherDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& op, const tensor_args_t& t) {
    validate_on_program_cache_miss(op, t);
}

MoeExpertsAllGatherDeviceOperation::spec_return_value_t MoeExpertsAllGatherDeviceOperation::compute_output_specs(
    const operation_attributes_t& op, const tensor_args_t& t) {
    return {
        t.experts.output.tensor_spec(),
        AllGatherAsyncDeviceOperation::compute_output_specs(op.all_gather, op.all_gather_inputs)};
}

MoeExpertsAllGatherDeviceOperation::tensor_return_value_t MoeExpertsAllGatherDeviceOperation::create_output_tensors(
    const operation_attributes_t& op, const tensor_args_t& t) {
    return {t.experts.output, AllGatherAsyncDeviceOperation::create_output_tensors(op.all_gather, op.all_gather_inputs)};
}

std::vector<tt::tt_metal::TensorTopology> MoeExpertsAllGatherDeviceOperation::compute_output_topologies(
    const operation_attributes_t& op, const tensor_args_t& t) {
    return {
        t.experts.output.tensor_topology(),
        AllGatherAsyncDeviceOperation::compute_output_topologies(op.all_gather, op.all_gather_inputs).front()};
}

ttsl::hash::hash_t MoeExpertsAllGatherDeviceOperation::compute_program_hash(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto& ag = op.all_gather;
    return tt::tt_metal::operation::hash_operation<MoeExpertsAllGatherDeviceOperation>(
        op.experts,
        op.batches,
        t.experts,
        t.x_rest,
        PerCoreRoutedExpertFfnProgramFactory::l1_free_bytes(t.experts),
        PerCoreRoutedExpertFfnProgramFactory::experimental_options(),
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

std::vector<ttnn::Tensor> moe_experts_all_gather(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate_proj,
    const ttnn::Tensor& up_proj,
    const ttnn::Tensor& down_proj,
    const ttnn::Tensor& counts,
    const ttnn::Tensor& global_expert_idx_table,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& output,
    const std::optional<ttnn::Tensor>& x_row_index,
    uint32_t max_rows_per_expert,
    ttnn::operations::experimental::moe_block::per_core_routed_expert::RoutedExpertActivation activation,
    tt::tt_metal::MathFidelity math_fidelity,
    uint32_t batches,
    const ttnn::Tensor& x_rest,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel) {
    namespace pc = ttnn::operations::experimental::moe_block::per_core_routed_expert;
    using Op = pc::MoeExpertsAllGatherDeviceOperation;
    auto [ag, ag_inputs] = pc::all_gather_part_args(
        x_rest,
        dim,
        cluster_axis,
        multi_device_global_semaphore,
        barrier_semaphore,
        num_links,
        topology,
        chunks_per_sync,
        num_workers_per_link,
        num_buffers_per_channel);
    const uint32_t hidden = down_proj.logical_shape()[-2];
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .experts =
                {.max_rows_per_expert = max_rows_per_expert,
                 .activation = activation,
                 .x_indexed = x_row_index.has_value(),
                 .math_fidelity = math_fidelity,
                 .hidden_offset = 0,
                 .hidden_size = hidden},
            .all_gather = std::move(ag),
            .all_gather_inputs = std::move(ag_inputs),
            .batches = batches},
        Op::tensor_args_t{
            .experts =
                {.x = x,
                 .gate_proj = gate_proj,
                 .up_proj = up_proj,
                 .down_proj = down_proj,
                 .counts = counts,
                 .global_expert_idx_table = global_expert_idx_table,
                 .expert_region_offsets = expert_region_offsets,
                 .output = output,
                 .x_row_index = x_row_index,
                 .x_tail = std::nullopt},
            .x_rest = x_rest});
}

}  // namespace ttnn::prim
