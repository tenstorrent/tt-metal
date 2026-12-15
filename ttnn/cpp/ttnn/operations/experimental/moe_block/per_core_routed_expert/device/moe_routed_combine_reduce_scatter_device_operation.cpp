// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_routed_combine_reduce_scatter_device_operation.hpp"

#include <cstdlib>
#include <optional>
#include <utility>

#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "per_core_routed_expert_ffn_device_operation.hpp"
#include "per_core_routed_expert_ffn_program_factory.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_common/reduce_scatter_program_utils.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/reduce_scatter_ring_program_factory.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

namespace {

// The reduce-scatter's descriptor comes first in the merge, so its reader and writer are kernels 0 and 1 (the
// cache-hit semaphore refresh relies on it).
constexpr ttnn::experimental::prim::ReduceScatterDescriptorArtifacts kReduceScatterKernels{
    .reader_kernel_index = 0, .writer_kernel_index = 1};
constexpr uint32_t RS_DIM = 2;

// Default (MOE_RS_STEP_ORDER unset or 1; read at program creation, part of the program hash): the combine writes its
// rows in the order the ring reduce-scatter reads them (per ring step, per batch) and signals each (step, batch)
// group, so the reduce-scatter starts on the first group instead of the first whole batch.
// MOE_RS_STEP_ORDER=0: per whole batch (the earlier order). MOE_RS_STEP_ORDER=2: diagnostic only (wrong output), the
// step order with no rows combined (the reduce-scatter's own time).
uint32_t step_order_mode() {
    const char* v = std::getenv("MOE_RS_STEP_ORDER");
    return v == nullptr ? 1 : v[0] == '0' ? 0 : v[0] == '2' ? 2 : 1;
}
bool step_order_enabled() { return step_order_mode() != 0; }

uint32_t combine_rows(const Tensor& combine_row_index) {
    return combine_row_index.logical_shape().volume() / combine_row_index.logical_shape()[-1];
}

// Worker + mux cores of the reduce-scatter (num_workers_per_link workers per direction, 2 directions per link).
uint32_t reduce_scatter_cores(uint32_t num_links, uint32_t workers) {
    return num_links * ttnn::experimental::ccl::reduce_scatter_core_count_per_link(workers, 2, workers > 1 ? 1 : 0);
}

// Rows of the compute grid the reduce-scatter's cores fill (row-major from the row offset).
uint32_t reduce_scatter_rows(const MoeRoutedCombineReduceScatterParams& op, const Tensor& t) {
    const auto grid = t.device()->compute_with_storage_grid_size();
    return tt::div_up(
        reduce_scatter_cores(op.reduce_scatter.num_links, *op.reduce_scatter.num_workers_per_link),
        static_cast<uint32_t>(grid.x));
}

tt::tt_metal::ProgramDescriptor build_program_descriptor(
    const MoeRoutedCombineReduceScatterParams& op,
    const ttnn::MeshCoordinate& coord,
    const MoeRoutedCombineReduceScatterInputs& t,
    MoeRoutedCombineReduceScatterResult& out) {
    const auto& rs = op.reduce_scatter;
    Tensor& combined = out[0];
    const auto grid = combined.device()->compute_with_storage_grid_size();
    const uint32_t rows = grid.y - reduce_scatter_rows(op, combined);

    const auto forward =
        ttnn::ccl::get_physical_neighbor_from_physical_coord(combined, coord, 1, rs.topology, rs.cluster_axis);
    const auto backward =
        ttnn::ccl::get_physical_neighbor_from_physical_coord(combined, coord, -1, rs.topology, rs.cluster_axis);
    const uint32_t ring_index = ttnn::ccl::get_linearized_index_from_physical_coord(combined, coord, rs.cluster_axis);

    tt::tt_metal::ProgramDescriptor rs_desc;
    std::optional<ttnn::experimental::ccl::ReduceScatterFusedOpSignaler> signaler =
        ttnn::experimental::ccl::ReduceScatterFusedOpSignaler();
    signaler->init_fused_op();
    // with the experts beside: the step order always; the first B - 1 heads whole when the experts signal per group
    const bool with_experts = op.experts.has_value();
    const bool step_order = with_experts || step_order_enabled();
    const uint32_t whole_batches = with_experts && op.expert_wait == 2 ? op.num_batches - 1 : 0;
    const uint32_t y0 = with_experts ? op.expert_rows : 0;
    signaler->step_signals = step_order;
    signaler->step_whole_batches = whole_batches;
    // The intermediate is input-shaped and tiled (as ttnn.reduce_scatter's), so the ring kernels take their tiled
    // staging path (no penult intermediate).
    const auto kernels = ttnn::experimental::prim::build_ring_reduce_scatter_minimal_async_program_descriptor(
        rs_desc,
        combined,
        out[1],
        /*penult_intermediate_tensor=*/std::nullopt,
        coord,
        forward,
        backward,
        out[2],
        RS_DIM,
        rs.num_links,
        rs.ring_size,
        ring_index,
        rs.topology,
        rs.semaphore,
        rs.barrier_semaphore,
        rs.using_persistent_buffers,
        rs.sub_device_id,
        signaler,
        rs.chunks_per_sync,
        rs.num_workers_per_link,
        rs.num_buffers_per_channel,
        CoreCoord(0, rows),
        rs.compute_kernel_config);
    TT_FATAL(
        kernels.reader_kernel_index == kReduceScatterKernels.reader_kernel_index &&
            kernels.writer_kernel_index == kReduceScatterKernels.writer_kernel_index,
        "moe_routed_combine_reduce_scatter: the reduce-scatter reader / writer must be kernels 0 and 1 (got {}, {})",
        kernels.reader_kernel_index,
        kernels.writer_kernel_index);

    const uint32_t expert_cores = static_cast<uint32_t>(grid.x) * y0;
    uint32_t expert_sem = 0;
    const auto combine_desc = routed_combine_descriptor(
        op.combine,
        t.combine_args(),
        combined,
        CoreCoord(grid.x, rows - y0),
        op.num_batches,
        CombineSignal{
            .cores = signaler->fused_op_receiver_cores_noc,
            .semaphore = signaler->fused_op_receiver_signal_semaphores.at(0),
            .step_order = step_order,
            .ring_size = rs.ring_size,
            .ring_index = ring_index,
            .skip_combine = step_order_mode() == 2,
            .whole_batches = whole_batches,
            .grid_y0 = y0,
            .expert_wait = with_experts ? op.expert_wait : 0u,
            .expert_target = op.expert_wait == 1 ? expert_cores : 0u},
        &expert_sem);
    if (!with_experts) {
        return tt::tt_metal::merge_program_descriptors({rs_desc, combine_desc});
    }
    Tensor y_out = t.expert_outputs.front();
    auto* device = combined.device();
    if (op.expert_wait == 2) {
        // the experts deal their units in the combine's group order (expert_dealer.hpp: heads 0 .. B - 2 whole, the
        // last head by ring step) and the dealer increments the combine cores' semaphore per finished group
        PerCoreRoutedExpertFfnGroupSignal group_signal{
            .grid = CoreCoord(grid.x, y0),
            .semaphore_id = expert_sem,
            .ring_index = ring_index,
            .ring_size = rs.ring_size,
            .batches = op.num_batches};
        for (uint32_t x = 0; x < grid.x; ++x) {
            for (uint32_t y = y0; y < rows; ++y) {
                group_signal.consumer_cores.push_back(CoreCoord(x, y));
            }
        }
        const auto expert_desc =
            PerCoreRoutedExpertFfnProgramFactory::create_descriptor(*op.experts, t.expert_args(), y_out, group_signal);
        return tt::tt_metal::merge_program_descriptors({rs_desc, combine_desc, expert_desc});
    }
    // the experts on rows [0, y0); every expert core signals the combine cores (expert_wait 1)
    ExpertConsumerSignal consumer{.grid = CoreCoord(grid.x, y0), .semaphore = expert_sem};
    for (uint32_t x = 0; x < grid.x; ++x) {
        for (uint32_t y = y0; y < rows; ++y) {
            const auto c = device->worker_core_from_logical_core(CoreCoord(x, y));
            consumer.cores.push_back(static_cast<uint32_t>(c.x | (c.y << 16)));
        }
    }
    const auto expert_desc =
        PerCoreRoutedExpertFfnProgramFactory::create_descriptor_beside(*op.experts, t.expert_args(), y_out, consumer);
    return tt::tt_metal::merge_program_descriptors({rs_desc, combine_desc, expert_desc});
}

}  // namespace

tt::tt_metal::WorkloadDescriptor MoeRoutedCombineReduceScatterProgramFactory::create_workload_descriptor(
    const MoeRoutedCombineReduceScatterParams& op,
    const MoeRoutedCombineReduceScatterInputs& t,
    MoeRoutedCombineReduceScatterResult& out,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor workload;
    const auto coords = tensor_coords.coords();
    workload.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        workload.programs.push_back({ttnn::MeshCoordinateRange(coord), build_program_descriptor(op, coord, t, out)});
    }
    return workload;
}

MoeRoutedCombineReduceScatterMeshWorkloadFactory::cached_mesh_workload_t
MoeRoutedCombineReduceScatterMeshWorkloadFactory::create_mesh_workload(
    const MoeRoutedCombineReduceScatterParams& op,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const MoeRoutedCombineReduceScatterInputs& t,
    MoeRoutedCombineReduceScatterResult& out) {
    return descriptor_adapter_t::create_mesh_workload(op, tensor_coords, t, out);
}

void MoeRoutedCombineReduceScatterMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const MoeRoutedCombineReduceScatterParams& op,
    const MoeRoutedCombineReduceScatterInputs& t,
    MoeRoutedCombineReduceScatterResult& out) {
    descriptor_adapter_t::apply_descriptor(cached_workload, op, t, out);
    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        ttnn::experimental::prim::apply_ring_reduce_scatter_semaphore_args(
            program, kReduceScatterKernels, op.reduce_scatter.barrier_semaphore, op.reduce_scatter.semaphore);
    }
}

void MoeRoutedCombineReduceScatterDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    MoeRoutedCombineDeviceOperation::validate_on_program_cache_miss(op.combine, t.combine_args());
    if (op.experts.has_value()) {
        TT_FATAL(
            t.x.has_value() && t.gate_proj.has_value() && t.up_proj.has_value() && t.down_proj.has_value() &&
                t.counts.has_value() && t.global_expert_idx_table.has_value() &&
                t.expert_region_offsets.has_value() && t.expert_outputs.size() == 1,
            "moe_routed_combine_reduce_scatter with experts: needs the expert inputs and one expert output");
        PerCoreRoutedExpertFfnDeviceOperation::validate_on_program_cache_miss(*op.experts, t.expert_args());
        TT_FATAL(op.expert_wait == 1 || op.expert_wait == 2, "expert_wait must be 1 or 2");
        const auto g = t.combine_row_index.device()->compute_with_storage_grid_size();
        TT_FATAL(
            op.expert_rows > 0 && op.expert_rows + reduce_scatter_rows(op, t.combine_row_index) < g.y,
            "moe_routed_combine_reduce_scatter: {} expert rows leave no grid row for the combine",
            op.expert_rows);
    }
    const auto& rs = op.reduce_scatter;
    const uint32_t rows = combine_rows(t.combine_row_index);
    const uint32_t ring = rs.ring_size;
    TT_FATAL(
        op.num_batches > 0 && rows % (op.num_batches * ring * tt::constants::TILE_HEIGHT) == 0,
        "moe_routed_combine_reduce_scatter: {} rows must split into {} batches of whole tiles per ring position ({})",
        rows,
        op.num_batches,
        ring);
    TT_FATAL(
        ring > 1 && ring % 2 == 0 && rs.topology == ttnn::ccl::Topology::Ring,
        "moe_routed_combine_reduce_scatter: needs an even Ring (ring size {})",
        ring);
    TT_FATAL(rs.num_workers_per_link.has_value(), "moe_routed_combine_reduce_scatter: needs num_workers_per_link");
    TT_FATAL(
        rs.barrier_semaphore.has_value() && rs.semaphore.size() >= 3,
        "moe_routed_combine_reduce_scatter: needs a barrier semaphore and 3 semaphores (got {})",
        rs.semaphore.size());
    const auto grid = t.combine_row_index.device()->compute_with_storage_grid_size();
    TT_FATAL(
        reduce_scatter_rows(op, t.combine_row_index) < grid.y,
        "moe_routed_combine_reduce_scatter: the reduce-scatter's {} cores leave no grid row for the combine",
        reduce_scatter_cores(rs.num_links, *rs.num_workers_per_link));
}

void MoeRoutedCombineReduceScatterDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& op, const tensor_args_t& t) {
    validate_on_program_cache_miss(op, t);
}

MoeRoutedCombineReduceScatterDeviceOperation::spec_return_value_t
MoeRoutedCombineReduceScatterDeviceOperation::compute_output_specs(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto flat = MoeRoutedCombineDeviceOperation::compute_output_specs(op.combine, t.combine_args());
    const uint32_t rows = flat.logical_shape()[0], d = flat.logical_shape()[1];
    const uint32_t per_batch = rows / op.num_batches;
    const auto spec = [&](uint32_t r) {
        return TensorSpec(ttnn::Shape({op.num_batches, 1, r, d}), flat.tensor_layout());
    };
    return {spec(per_batch), spec(per_batch), spec(per_batch / op.reduce_scatter.ring_size)};
}

MoeRoutedCombineReduceScatterDeviceOperation::tensor_return_value_t
MoeRoutedCombineReduceScatterDeviceOperation::create_output_tensors(
    const operation_attributes_t& op, const tensor_args_t& t) {
    tensor_return_value_t out;
    for (const auto& spec : compute_output_specs(op, t)) {
        out.push_back(create_device_tensor(spec, t.combine_row_index.device()));
    }
    return out;
}

std::vector<tt::tt_metal::TensorTopology> MoeRoutedCombineReduceScatterDeviceOperation::compute_output_topologies(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto& topology = t.combine_row_index.tensor_topology();
    auto scattered = ttnn::operations::ccl::common::over_storage_ring_order(
        ttnn::operations::ccl::common::reduce_scatter_output_topology(
            topology, op.reduce_scatter.cluster_axis, t.combine_row_index.device()->shape(), 4, RS_DIM),
        t.combine_row_index,
        op.reduce_scatter.cluster_axis);
    return {topology, topology, std::move(scattered).value_or(topology)};
}

ttsl::hash::hash_t MoeRoutedCombineReduceScatterDeviceOperation::compute_program_hash(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto& rs = op.reduce_scatter;
    return tt::tt_metal::operation::hash_operation<MoeRoutedCombineReduceScatterDeviceOperation>(
        op.combine,
        op.num_batches,
        rs.num_links,
        rs.ring_size,
        rs.topology,
        rs.cluster_axis,
        rs.barrier_semaphore.has_value(),
        rs.chunks_per_sync,
        rs.num_workers_per_link,
        rs.num_buffers_per_channel,
        step_order_mode(),
        op.experts,
        op.expert_rows,
        op.expert_wait,
        op.experts.has_value() ? PerCoreRoutedExpertFfnProgramFactory::l1_free_bytes(t.expert_args()) : 0u,
        t);
}

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn::prim {

ttnn::Tensor moe_routed_combine_reduce_scatter(
    const std::vector<ttnn::Tensor>& expert_outputs,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    tt::tt_metal::DataType output_dtype,
    uint32_t num_batches,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const GlobalSemaphore& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel,
    const std::optional<ttnn::operations::experimental::moe_block::per_core_routed_expert::ExpertsBeside>& experts,
    const std::optional<ttnn::Tensor>& combine_pairs) {
    namespace pc = ttnn::operations::experimental::moe_block::per_core_routed_expert;
    using Op = pc::MoeRoutedCombineReduceScatterDeviceOperation;
    auto* device = combine_row_index.device();
    const tt::tt_metal::MemoryConfig dram{
        tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM};
    const auto usable_topology = ::ttnn::ccl::get_usable_topology(combine_row_index, topology, cluster_axis);
    const uint32_t ring_size = ::ttnn::ccl::get_topological_dimension(combine_row_index, cluster_axis);
    const auto sub_device_id = device->get_sub_device_ids().at(0);
    Op::operation_attributes_t op{
        .combine =
            {.output_dtype = output_dtype,
             .output_memory_config = dram,
             .pipelined = pc::combine_pipelined_enabled(),
             .opts = pc::combine_options()},
        .reduce_scatter =
            ttnn::experimental::prim::ReduceScatterMinimalAsyncParams{
                /*dim=*/2,
                num_links,
                ring_size,
                dram,
                dram,
                usable_topology,
                multi_device_global_semaphore,
                barrier_semaphore,
                /*using_persistent_buffers=*/false,
                sub_device_id,
                cluster_axis,
                chunks_per_sync,
                num_workers_per_link,
                num_buffers_per_channel,
                ttnn::ccl::resolve_fp32_acc_compute_kernel_config(std::nullopt, output_dtype),
                device->shape(),
                device->get_view().get_fabric_node_ids()},
        .num_batches = num_batches};
    Op::tensor_args_t t{.expert_outputs = expert_outputs, .combine_row_index = combine_row_index, .weights = weights};
    t.combine_pairs = combine_pairs;
    if (experts.has_value()) {
        const auto& e = experts->inputs;
        op.experts = experts->params;
        op.expert_rows = experts->expert_rows;
        op.expert_wait = experts->expert_wait;
        t.expert_outputs = {e.output};
        t.x = e.x;
        t.gate_proj = e.gate_proj;
        t.up_proj = e.up_proj;
        t.down_proj = e.down_proj;
        t.counts = e.counts;
        t.global_expert_idx_table = e.global_expert_idx_table;
        t.expert_region_offsets = e.expert_region_offsets;
        t.x_row_index = e.x_row_index;
        t.x_tail = e.x_tail;
    }
    if (!op.reduce_scatter.num_workers_per_link.has_value()) {
        // ttnn.reduce_scatter's default for the combined tensor's size (the ring kernels need it fixed up front: it
        // sets how many grid rows they take from the combine)
        const auto spec = pc::MoeRoutedCombineDeviceOperation::compute_output_specs(op.combine, t.combine_args());
        op.reduce_scatter.num_workers_per_link = ttnn::experimental::ccl::reduce_scatter_default_workers(
            *device,
            sub_device_id,
            usable_topology,
            spec.compute_packed_buffer_size_bytes(),
            num_links,
            ring_size,
            /*num_directions_per_link=*/2,
            /*num_mux_cores_per_direction_per_link=*/1);
    }
    return ttnn::device_operation::launch<Op>(op, t)[2];
}

}  // namespace ttnn::prim
