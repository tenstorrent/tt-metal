// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include <string>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/math.hpp>

#include "ttnn/operations/experimental/ccl/deepseek_moe_reduce_scatter/device/deepseek_moe_reduce_scatter_device_operation_types.hpp"
#include "ttnn/operations/experimental/ccl/deepseek_moe_reduce_scatter/device/deepseek_moe_reduce_scatter_program_factory.hpp"

#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/math.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace {
// The experimental ccl library may be a unity build, so this file's helpers live in a per-source namespace.
namespace CMAKE_UNIQUE_NAMESPACE {

// One input slice and one intermediate slice per ring position; the count the op is written for.
constexpr uint32_t kRingSize = ttnn::experimental::prim::kNumIntermediateSlices;
constexpr uint32_t kNumDirectionsPerLink = 2;
constexpr uint32_t kTileGranularity = 2;
// Writer direction 0 sends to the backward neighbour, direction 1 to the forward one.
constexpr uint32_t kBackward = 0;
constexpr uint32_t kForward = 1;
// MeshWorkloadArtifacts::global_semaphores layout.
constexpr size_t kOpSemaphoreIdx = 0;
constexpr size_t kPreOpBarrierSemaphoreIdx = 1;
constexpr size_t kNumSemaphores = 2;

const KernelSpecName READER{"reader"};
const KernelSpecName WRITERS[kNumDirectionsPerLink] = {KernelSpecName{"writer_bwd"}, KernelSpecName{"writer_fwd"}};
const KernelSpecName REDUCE{"reduce"};
const DFBSpecName COMPUTE_DFB{"compute"};
const TensorParamName OUTPUT{"output"};
const GlobalSemaphoreParamName OP_SEMAPHORE{"op_semaphore"};
const GlobalSemaphoreParamName PRE_OP_BARRIER{"pre_op_barrier_semaphore"};
const tt::tt_metal::experimental::FabricConnectionsSpecName ROUTES[kNumDirectionsPerLink] = {
    tt::tt_metal::experimental::FabricConnectionsSpecName{"route_bwd"},
    tt::tt_metal::experimental::FabricConnectionsSpecName{"route_fwd"}};

std::string input_name(uint32_t slice) { return "input_" + std::to_string(slice); }
std::string intermediate_name(uint32_t slice) { return "intermediate_" + std::to_string(slice); }

// The fabric target of the route to `peer`, resolved as legacy append_routing_plane_connection_manager_rt_args did:
// on a 2D fabric the peer itself, on a 1D fabric the forwarding direction towards it.
tt::tt_metal::experimental::FabricTargets fabric_target(
    const ttnn::MeshDevice& mesh_device, tt::tt_fabric::FabricNodeId self, tt::tt_fabric::FabricNodeId peer) {
    if (tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(mesh_device))) {
        return tt::tt_metal::experimental::Fabric2DTargets{peer};
    }
    const auto direction = tt::tt_fabric::pipeline_get_forwarding_direction(mesh_device, self, peer);
    TT_FATAL(direction.has_value(), "Could not find any forwarding direction from {} to {}", self, peer);
    return tt::tt_metal::experimental::Fabric1DTargets{*direction};
}

CoreCoord choose_additional_core(
    ttnn::MeshDevice* mesh_device, const std::vector<CoreCoord>& cores_already_selected, uint32_t clamped_num_links) {
    /*
     * - optimal core to use as the additional core (when necessary), so that each used link has both a forward and
     * backward worker
     * - respective core is only optimal when the optimal shard grid is used for the input tensors
     */
    constexpr std::array optimal_supplemental_core_per_link = {
        CoreCoord(2, 5),
        CoreCoord(3, 5),
        CoreCoord(6, 5),
        CoreCoord(0, 5),
    };

    // try optimal core first
    CoreCoord optimal_supplemental_core = optimal_supplemental_core_per_link.at(clamped_num_links - 1);
    if (std::find(cores_already_selected.begin(), cores_already_selected.end(), optimal_supplemental_core) ==
        cores_already_selected.end()) {
        return optimal_supplemental_core;
    }

    // try to find any other available core
    auto available_cores = mesh_device->worker_cores(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, mesh_device->get_sub_device_ids().at(0));
    for (const auto& cr : available_cores.ranges()) {
        auto start = cr.start_coord;
        auto end = cr.end_coord;
        for (size_t y = start.y; y <= end.y; y++) {
            for (size_t x = start.x; x <= end.x; x++) {
                CoreCoord core = CoreCoord(x, y);
                if (std::find(cores_already_selected.begin(), cores_already_selected.end(), core) ==
                    cores_already_selected.end()) {
                    return core;
                }
            }
        }
    }

    TT_FATAL(false, "deepseek_moe_reduce_scatter requires an even number of worker cores");
}

std::tuple<uint32_t, CoreRangeSet, std::vector<CoreCoord>> get_cores(
    ttnn::MeshDevice* mesh_device,
    const NdShardSpec& input_nd_shard_spec,
    uint32_t num_shards,
    uint32_t num_directions_per_link) {
    uint32_t clamped_num_links = tt::div_up(num_shards, num_directions_per_link);

    std::vector<CoreCoord> worker_cores = corerange_to_cores(
        input_nd_shard_spec.grid, num_shards, input_nd_shard_spec.orientation == ShardOrientation::ROW_MAJOR);
    TT_FATAL(
        worker_cores.size() == num_shards,
        "deepseek_moe_reduce_scatter requires each shard to be located on a different core");

    // always need a forward and backward core for each link being used (for in op synchronization), even if the forward
    // worker isn't being used for data transfer due to an odd number of shards
    if (num_shards % 2 != 0) {
        worker_cores.emplace_back(choose_additional_core(mesh_device, worker_cores, clamped_num_links));
    }

    std::vector<CoreRange> worker_core_ranges;
    worker_core_ranges.reserve(worker_cores.size());
    for (const CoreCoord& worker_core : worker_cores) {
        worker_core_ranges.emplace_back(worker_core);
    }
    CoreRangeSet worker_core_range_set = CoreRangeSet(worker_core_ranges);

    return {clamped_num_links, worker_core_range_set, worker_cores};
}

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_spec_at(
    const std::vector<ttnn::Tensor>& input_tensors,
    const std::vector<ttnn::Tensor>& intermediate_slice_tensors,
    const ttnn::Tensor& output_tensor,
    const ttnn::MeshCoordinate& sender_coord,
    const std::optional<ttnn::MeshCoordinate>& forward_coord,
    const std::optional<ttnn::MeshCoordinate>& backward_coord,
    uint32_t ring_index,
    const GlobalSemaphore& op_semaphore,
    const GlobalSemaphore& pre_op_barrier_semaphore,
    uint32_t num_links) {
    auto* mesh_device = input_tensors.at(0).device();
    TT_FATAL(input_tensors.at(0).is_allocated(), "deepseek_moe_reduce_scatter input tensor must have a buffer");

    const uint32_t num_tile_elements = tt::constants::TILE_HEIGHT * tt::constants::TILE_WIDTH;

    const NdShardSpec& input_nd_shard_spec = input_tensors.at(0).nd_shard_spec().value();
    const uint32_t num_pages_per_shard = input_nd_shard_spec.shard_shape.volume() / num_tile_elements;
    const uint32_t num_shards = input_tensors.at(0).physical_volume() / (num_tile_elements * num_pages_per_shard);
    const uint32_t num_pages_per_slice = static_cast<uint32_t>(input_tensors.at(0).mesh_buffer().num_pages());
    const uint32_t page_size = static_cast<uint32_t>(input_tensors.at(0).mesh_buffer().page_size());

    const auto [clamped_num_links, worker_core_range_set, worker_cores] =
        get_cores(mesh_device, input_nd_shard_spec, num_shards, kNumDirectionsPerLink);
    TT_FATAL(clamped_num_links <= num_links, "{} links available, but {} requested", num_links, clamped_num_links);

    // NOTE: writer kernel hardcoded to always use scatter_write with 2 tiles
    const uint32_t compute_input_dfb_num_entries = num_pages_per_shard;    // entire shard
    const uint32_t compute_output_dfb_num_entries = 2 * kTileGranularity;  // double buffer

    tt::DataFormat data_format = datatype_to_dataformat_converter(input_tensors.at(0).dtype());

    TT_FATAL(input_tensors.size() == kRingSize, "deepseek_moe_reduce_scatter expects {} input slices", kRingSize);
    TT_FATAL(
        intermediate_slice_tensors.size() == kRingSize,
        "deepseek_moe_reduce_scatter expects {} intermediate slices",
        kRingSize);
    TT_FATAL(output_tensor.is_allocated(), "deepseek_moe_reduce_scatter output tensor must have a buffer");

    ProgramSpec spec{.name = "deepseek_moe_reduce_scatter"};
    ProgramRunArgs run_args;

    // Input and intermediate slices are borrowed DFBs: the reader pushes them, the reduction consumes them. The first
    // slice of a direction is never reduced; its writer sends it straight from the input tensor's local shard.
    std::vector<KernelSpec::DFBBinding> reader_dfbs;
    std::vector<KernelSpec::DFBBinding> reduce_dfbs;
    for (uint32_t slice = 0; slice < kRingSize; ++slice) {
        TT_FATAL(
            intermediate_slice_tensors.at(slice).is_allocated(),
            "deepseek_moe_reduce_scatter intermediate slice {} must have a buffer",
            slice);
        const std::string in_dfb = "in_s" + std::to_string(slice);
        const std::string int_dfb = "int_s" + std::to_string(slice);
        for (const auto& [dfb_name, tensor_name, tensor] :
             {std::tuple{in_dfb, input_name(slice), &input_tensors.at(slice)},
              std::tuple{int_dfb, intermediate_name(slice), &intermediate_slice_tensors.at(slice)}}) {
            spec.tensor_parameters.push_back(
                TensorParameter{.unique_id = TensorParamName{tensor_name}, .spec = tensor->tensor_spec()});
            run_args.tensor_args.emplace(TensorParamName{tensor_name}, tensor->mesh_tensor());
            spec.dataflow_buffers.push_back(DataflowBufferSpec{
                .unique_id = DFBSpecName{dfb_name},
                .entry_size = page_size,
                .num_entries = compute_input_dfb_num_entries,
                .data_format_metadata = data_format,
                .borrowed_from = TensorParamName{tensor_name},
            });
            reader_dfbs.push_back(ProducerOf(DFBSpecName{dfb_name}, dfb_name));
            reduce_dfbs.push_back(ConsumerOf(DFBSpecName{dfb_name}, dfb_name));
        }
    }
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()});
    run_args.tensor_args.emplace(OUTPUT, output_tensor.mesh_tensor());
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = COMPUTE_DFB,
        .entry_size = page_size,
        .num_entries = compute_output_dfb_num_entries,
        .data_format_metadata = data_format,
    });
    reduce_dfbs.push_back(ProducerOf(COMPUTE_DFB, "compute"));
    spec.global_semaphore_parameters = {
        GlobalSemaphoreParameter{.unique_id = OP_SEMAPHORE},
        GlobalSemaphoreParameter{.unique_id = PRE_OP_BARRIER},
    };
    run_args.global_semaphore_args.emplace(OP_SEMAPHORE, std::cref(op_semaphore));
    run_args.global_semaphore_args.emplace(PRE_OP_BARRIER, std::cref(pre_op_barrier_semaphore));

    const std::string kernel_dir =
        "ttnn/cpp/ttnn/operations/experimental/ccl/deepseek_moe_reduce_scatter/device/kernels/";
    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = kernel_dir + "deepseek_moe_reduce_scatter_reader.cpp",
        .dfb_bindings = std::move(reader_dfbs),
        .global_semaphore_bindings = {GlobalSemaphoreBinding{
            .global_semaphore_parameter_name = OP_SEMAPHORE, .accessor_name = "op_semaphore"}},
        .compile_time_args =
            {{"my_chip_id", ring_index}, {"ring_size", kRingSize}, {"tile_granularity", kTileGranularity}},
        .runtime_arg_schema = {.runtime_arg_names = {"direction", "start_tiles_read", "start_tiles_to_read"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });
    spec.kernels.push_back(KernelSpec{
        .unique_id = REDUCE,
        .source = kernel_dir + "deepseek_moe_reduce_scatter_reduction.cpp",
        .dfb_bindings = std::move(reduce_dfbs),
        .compile_time_args =
            {{"my_chip_id", ring_index}, {"ring_size", kRingSize}, {"tile_granularity", kTileGranularity}},
        .runtime_arg_schema = {.runtime_arg_names = {"start_tiles_read", "start_tiles_to_read", "direction"}},
        .hw_config = ComputeHardwareConfig{},
    });

    // One writer per direction: each opens one connection, to its own neighbour, and sends its first slice from the
    // input tensor that starts its walk round the ring.
    const auto sender_fabric_node_id = mesh_device->get_fabric_node_id(sender_coord);
    const ttnn::MeshCoordinate neighbour_coords[kNumDirectionsPerLink] = {
        backward_coord.value(), forward_coord.value()};
    const uint32_t first_slices[kNumDirectionsPerLink] = {
        (ring_index + 1) % kRingSize, (ring_index + kRingSize - 1) % kRingSize};
    std::vector<KernelSpec::TensorBinding> writer_tensors;
    writer_tensors.reserve(kRingSize + 2);
    for (uint32_t slice = 0; slice < kRingSize; ++slice) {
        writer_tensors.push_back(TensorBinding{
            .tensor_parameter_name = TensorParamName{intermediate_name(slice)},
            .accessor_name = intermediate_name(slice)});
    }
    writer_tensors.push_back(TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"});
    Table<NodeCoord, uint32_t> writer_links[kNumDirectionsPerLink];
    CoreRangeSet writer_cores[kNumDirectionsPerLink];
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs reduce_run_args{.kernel = REDUCE};
    KernelRunArgs writer_run_args[kNumDirectionsPerLink] = {
        KernelRunArgs{.kernel = WRITERS[kBackward]}, KernelRunArgs{.kernel = WRITERS[kForward]}};

    for (uint32_t link = 0; link < clamped_num_links; link++) {
        for (uint32_t direction = 0; direction < kNumDirectionsPerLink; direction++) {
            uint32_t worker_id = (link * kNumDirectionsPerLink) + direction;
            uint32_t opposite_direction_worker_id =
                (link * kNumDirectionsPerLink) + ((direction + 1) % kNumDirectionsPerLink);

            CoreCoord core = worker_cores[worker_id];
            CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);

            CoreCoord opposite_direction_core = worker_cores[opposite_direction_worker_id];
            CoreCoord opposition_direction_virtual_core =
                mesh_device->worker_core_from_logical_core(opposite_direction_core);

            /*
             * NOTE
             * - need to create kernels even if worker not processing tiles, required for pre and post op barrier/sync
             * - min so that we don't try to process non-existent tiles on that dummy worker
             */
            uint32_t start_tiles_read = num_pages_per_shard * worker_id;
            uint32_t start_tiles_to_read = num_pages_per_shard * (worker_id + 1);
            start_tiles_to_read = std::min(start_tiles_to_read, num_pages_per_slice);

            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"direction", direction},
                 {"start_tiles_read", start_tiles_read},
                 {"start_tiles_to_read", start_tiles_to_read}});
            AddRuntimeArgsForNode(
                writer_run_args[direction].runtime_arg_values,
                core,
                {{"op_semaphore_noc0_x", static_cast<uint32_t>(virtual_core.x)},
                 {"op_semaphore_noc0_y", static_cast<uint32_t>(virtual_core.y)},
                 {"pre_op_barrier_semaphore_noc0_x", static_cast<uint32_t>(opposition_direction_virtual_core.x)},
                 {"pre_op_barrier_semaphore_noc0_y", static_cast<uint32_t>(opposition_direction_virtual_core.y)},
                 {"start_tiles_read", start_tiles_read},
                 {"start_tiles_to_read", start_tiles_to_read}});
            AddRuntimeArgsForNode(
                reduce_run_args.runtime_arg_values,
                core,
                {{"start_tiles_read", start_tiles_read},
                 {"start_tiles_to_read", start_tiles_to_read},
                 {"direction", direction}});
            writer_links[direction].emplace(core, link);
            writer_cores[direction] = writer_cores[direction].merge(CoreRangeSet(CoreRange(core)));
        }
    }

    for (uint32_t direction = 0; direction < kNumDirectionsPerLink; direction++) {
        const uint32_t first_slice = first_slices[direction];
        std::vector<KernelSpec::TensorBinding> tensor_bindings = writer_tensors;
        tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = TensorParamName{input_name(first_slice)}, .accessor_name = "first_slice"});
        KernelSpec writer{
            .unique_id = WRITERS[direction],
            .source = kernel_dir + "deepseek_moe_reduce_scatter_writer.cpp",
            .dfb_bindings = {ConsumerOf(COMPUTE_DFB, "compute")},
            .tensor_bindings = std::move(tensor_bindings),
            .global_semaphore_bindings =
                {GlobalSemaphoreBinding{
                     .global_semaphore_parameter_name = OP_SEMAPHORE, .accessor_name = "op_semaphore"},
                 GlobalSemaphoreBinding{
                     .global_semaphore_parameter_name = PRE_OP_BARRIER, .accessor_name = "pre_op_barrier_semaphore"}},
            .compile_time_args =
                {{"my_chip_id", ring_index},
                 {"ring_size", kRingSize},
                 {"page_size", page_size},
                 {"tile_granularity", kTileGranularity},
                 {"direction", direction}},
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {"op_semaphore_noc0_x",
                      "op_semaphore_noc0_y",
                      "pre_op_barrier_semaphore_noc0_x",
                      "pre_op_barrier_semaphore_noc0_y",
                      "start_tiles_read",
                      "start_tiles_to_read"}},
            .hw_config = ttnn::create_writer_datamovement_config(),
        };
        writer.advanced_options.fabric_connection_bindings.push_back(
            tt::tt_metal::experimental::FabricConnectionBinding{
                .fabric_connections_spec_name = ROUTES[direction], .accessor_name = "route"});
        spec.kernels.push_back(std::move(writer));
        spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
            .unique_id = ROUTES[direction],
            .targets = fabric_target(
                *mesh_device, sender_fabric_node_id, mesh_device->get_fabric_node_id(neighbour_coords[direction])),
            .links = std::move(writer_links[direction]),
        });
        spec.work_units.push_back(WorkUnitSpec{
            .name = WRITERS[direction].get(),
            .kernels = {READER, REDUCE, WRITERS[direction]},
            .target_nodes = writer_cores[direction],
        });
    }

    run_args.kernel_run_args = {
        std::move(reader_run_args),
        std::move(reduce_run_args),
        std::move(writer_run_args[kBackward]),
        std::move(writer_run_args[kForward])};

    return {
        .range = ttnn::MeshCoordinateRange(sender_coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

namespace ttnn::experimental::prim {

ttnn::device_operation::MeshWorkloadArtifacts
DeepseekMoEReduceScatterMeshWorkloadFactory::create_mesh_workload_artifacts(
    const DeepseekMoEReduceScatterParams& operation_attributes,
    const DeepseekMoEReduceScatterInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;

    auto* mesh_device = tensor_args.input_tensors.at(0).device();
    auto sd_id = mesh_device->get_sub_device_ids().at(0);
    auto available_cores = mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sd_id);

    // The program cache keeps these allocated for the cached workload. Fill the vector before taking references:
    // growing it moves its elements.
    auto& sems = artifacts.global_semaphores;
    sems.reserve(kNumSemaphores);
    // 1 semaphore used for within op synchronizations
    sems.push_back(ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0));
    // 1 semaphore used for pre op synchronization to ensure intermediate/output tensors are allocated
    sems.push_back(ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0));

    ttsl::SmallVector<tt::tt_metal::SubDeviceId> sub_device_ids = {sd_id};
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, sub_device_ids);

    TT_FATAL(
        tensor_return_value.size() == kRingSize + 1,
        "deepseek_moe_reduce_scatter returns 8 intermediates and 1 output");
    const std::vector<ttnn::Tensor> intermediate_slice_tensors(
        tensor_return_value.begin(), tensor_return_value.end() - 1);
    const ttnn::Tensor& output_tensor = tensor_return_value.back();

    for (const auto& coord : tensor_coords.coords()) {
        const std::optional<ttnn::MeshCoordinate> forward_coordinate =
            ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
                tensor_args.input_tensors.at(0),
                coord,
                1,
                tt::tt_fabric::Topology::Ring,
                operation_attributes.cluster_axis);
        const std::optional<ttnn::MeshCoordinate> backward_coordinate =
            ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
                tensor_args.input_tensors.at(0),
                coord,
                -1,
                tt::tt_fabric::Topology::Ring,
                operation_attributes.cluster_axis);
        TT_FATAL(
            forward_coordinate.has_value() && backward_coordinate.has_value(),
            "deepseek_moe_reduce_scatter: missing ring neighbor for device {} on cluster axis {}",
            coord,
            operation_attributes.cluster_axis);

        uint32_t device_index = ttnn::ccl::get_linearized_index_from_physical_coord(
            tensor_args.input_tensors.at(0), coord, operation_attributes.cluster_axis);
        // The writer switch only sets NoC addresses for slices 0..7. A chip id outside that range wraps
        // once and then indexes a case that does not exist, leaving the scatter addresses uninitialized.
        TT_FATAL(
            device_index < kRingSize,
            "deepseek_moe_reduce_scatter: device index {} is outside the writer slice switch (0..{})",
            device_index,
            kRingSize - 1);
        log_debug(tt::LogOp, "Device index for {} is {}", coord, device_index);

        artifacts.programs.push_back(build_program_spec_at(
            tensor_args.input_tensors,
            intermediate_slice_tensors,
            output_tensor,
            coord,
            forward_coordinate,
            backward_coordinate,
            device_index,
            sems[kOpSemaphoreIdx],
            sems[kPreOpBarrierSemaphoreIdx],
            operation_attributes.num_links));
    }

    return artifacts;
}

tt::tt_metal::ProgramRunArgs DeepseekMoEReduceScatterMeshWorkloadFactory::override_runtime_arguments(
    const DeepseekMoEReduceScatterParams& /*operation_attributes*/,
    const DeepseekMoEReduceScatterInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRange& /*range*/) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    TT_FATAL(
        tensor_args.input_tensors.size() == kRingSize,
        "deepseek_moe_reduce_scatter expects {} input slices",
        kRingSize);
    TT_FATAL(
        tensor_return_value.size() == kRingSize + 1,
        "deepseek_moe_reduce_scatter returns 8 intermediates and 1 output");
    // Tensor args also move the borrowed input and intermediate DFBs.
    tt::tt_metal::ProgramRunArgs run_args;
    for (uint32_t slice = 0; slice < kRingSize; ++slice) {
        run_args.tensor_args.emplace(
            TensorParamName{input_name(slice)}, tensor_args.input_tensors.at(slice).mesh_tensor());
        run_args.tensor_args.emplace(
            TensorParamName{intermediate_name(slice)}, tensor_return_value.at(slice).mesh_tensor());
    }
    run_args.tensor_args.emplace(OUTPUT, tensor_return_value.back().mesh_tensor());
    return run_args;
}

}  // namespace ttnn::experimental::prim
