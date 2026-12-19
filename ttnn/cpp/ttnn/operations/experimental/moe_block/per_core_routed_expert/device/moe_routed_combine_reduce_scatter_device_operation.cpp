// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_routed_combine_reduce_scatter_device_operation.hpp"

#include <cstdlib>
#include <optional>
#include <utility>

#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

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

uint32_t combine_rows(const Tensor& combine_row_index) {
    return combine_row_index.logical_shape().volume() / combine_row_index.logical_shape()[-1];
}

// The combine hands its rows to the reduce-scatter through an L1 staging buffer (ReduceScatterFusedOpSignaler::
// input_staging), not through the combined tensor in DRAM: STAGING_BUFFERS (ring step, batch) groups of two slices,
// then the readers' progress page.
constexpr uint32_t STAGING_BUFFERS = 2;
// MOE_RS_STAGING=0: the combined tensor through DRAM as before (A/B switch, in the program hash)
bool staging_enabled() {
    const char* v = std::getenv("MOE_RS_STAGING");
    return v == nullptr || v[0] != '0';
}
struct Staging {
    uint32_t group_pages;
    uint32_t progress_page;
};
Staging staging_layout(const MoeRoutedCombineReduceScatterParams& op, const MoeRoutedCombineReduceScatterInputs& t) {
    const uint32_t slice_rows = combine_rows(t.combine_row_index) / op.num_batches / op.reduce_scatter.ring_size;
    const uint32_t d = t.expert_output.logical_shape()[-1];
    const uint32_t group_pages = 2 * (slice_rows / tt::constants::TILE_HEIGHT) * (d / tt::constants::TILE_WIDTH);
    return {group_pages, STAGING_BUFFERS * group_pages};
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
    const Staging staging = staging_layout(op, t);

    tt::tt_metal::ProgramDescriptor rs_desc;
    std::optional<ttnn::experimental::ccl::ReduceScatterFusedOpSignaler> signaler =
        ttnn::experimental::ccl::ReduceScatterFusedOpSignaler();
    signaler->init_fused_op();
    // The combine writes its rows in the order the ring reduce-scatter reads them (per ring step, per batch) and
    // signals each (step, batch) group, so the reduce-scatter starts on the first group instead of a whole batch.
    signaler->step_signals = true;
    const bool staged = staging_enabled();
    if (staged) {
        signaler->input_staging = out[3];
        signaler->staging_buffers = STAGING_BUFFERS;
        signaler->staging_group_pages = staging.group_pages;
        signaler->staging_progress_page = staging.progress_page;
    }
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

    const auto combine_desc = routed_combine_descriptor(
        op.combine,
        t,
        combined,
        CoreCoord(grid.x, rows),
        op.num_batches,
        CombineSignal{
            .cores = signaler->fused_op_receiver_cores_noc,
            .semaphore = signaler->fused_op_receiver_signal_semaphores.at(0),
            .ring_size = rs.ring_size,
            .ring_index = ring_index,
            .staging = staged ? std::optional<Tensor>(out[3]) : std::nullopt,
            .staging_buffers = STAGING_BUFFERS,
            .staging_group_pages = staging.group_pages,
            .staging_progress_page = staging.progress_page,
            // the ring readers: workers per direction, both directions, every link
            .num_readers = 2 * rs.num_links * *rs.num_workers_per_link});
    return tt::tt_metal::merge_program_descriptors({rs_desc, combine_desc});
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
    MoeRoutedCombineDeviceOperation::validate_on_program_cache_miss(op.combine, t);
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
    const auto flat = MoeRoutedCombineDeviceOperation::compute_output_specs(op.combine, t);
    const uint32_t rows = flat.logical_shape()[0], d = flat.logical_shape()[1];
    const uint32_t per_batch = rows / op.num_batches;
    const auto spec = [&](uint32_t r) {
        return tt::tt_metal::TensorSpec(ttnn::Shape({op.num_batches, 1, r, d}), flat.tensor_layout());
    };
    // the staging buffer: tile pages, L1 interleaved
    const uint32_t staging_pages = staging_layout(op, t).progress_page + 1;
    const tt::tt_metal::TensorSpec staging(
        ttnn::Shape({1, 1, staging_pages * tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH}),
        tt::tt_metal::TensorLayout(
            flat.data_type(),
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::L1}));
    return {spec(per_batch), spec(per_batch), spec(per_batch / op.reduce_scatter.ring_size), staging};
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
    return {topology, topology, std::move(scattered).value_or(topology), topology};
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
        rs.num_workers_per_link,
        staging_enabled(),
        t);
}

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn::prim {

ttnn::Tensor moe_routed_combine_reduce_scatter(
    const ttnn::Tensor& expert_output,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    tt::tt_metal::DataType output_dtype,
    uint32_t num_batches,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const GlobalSemaphore& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology) {
    namespace pc = ttnn::operations::experimental::moe_block::per_core_routed_expert;
    using Op = pc::MoeRoutedCombineReduceScatterDeviceOperation;
    auto* device = combine_row_index.device();
    const tt::tt_metal::MemoryConfig dram{
        tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM};
    const auto usable_topology = ::ttnn::ccl::get_usable_topology(combine_row_index, topology, cluster_axis);
    const uint32_t ring_size = ::ttnn::ccl::get_topological_dimension(combine_row_index, cluster_axis);
    const auto sub_device_id = device->get_sub_device_ids().at(0);
    const pc::MoeRoutedCombineDeviceOperation::operation_attributes_t combine{.output_dtype = output_dtype};
    Op::tensor_args_t t{.expert_output = expert_output, .combine_row_index = combine_row_index, .weights = weights};
    // ttnn.reduce_scatter's default workers for the combined tensor's size (the ring kernels need it fixed up front: it
    // sets how many grid rows they take from the combine)
    const uint32_t workers = ttnn::experimental::ccl::reduce_scatter_default_workers(
        *device,
        sub_device_id,
        usable_topology,
        pc::MoeRoutedCombineDeviceOperation::compute_output_specs(combine, t).compute_packed_buffer_size_bytes(),
        num_links,
        ring_size,
        /*num_directions_per_link=*/2,
        /*num_mux_cores_per_direction_per_link=*/1);
    Op::operation_attributes_t op{
        .combine = combine,
        .reduce_scatter = ttnn::experimental::prim::ReduceScatterMinimalAsyncParams{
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
            /*chunks_per_sync=*/std::nullopt,
            workers,
            /*num_buffers_per_channel=*/std::nullopt,
            ttnn::ccl::resolve_fp32_acc_compute_kernel_config(std::nullopt, output_dtype),
            device->shape(),
            device->get_view().get_fabric_node_ids()},
        .num_batches = num_batches};
    return ttnn::device_operation::launch<Op>(op, t)[2];
}

}  // namespace ttnn::prim
