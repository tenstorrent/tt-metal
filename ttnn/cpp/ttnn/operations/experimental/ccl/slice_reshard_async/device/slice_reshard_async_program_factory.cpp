// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/ccl/slice_reshard_async/device/slice_reshard_async_program_factory.hpp"

#include <cstdint>
#include <optional>
#include <algorithm>
#include <set>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

namespace {
// ccl/ is a unity build, so this file's helpers live in a per-source namespace.
namespace CMAKE_UNIQUE_NAMESPACE {

constexpr uint32_t kNumDirections = 2;
constexpr const char* INPUT = "input";
constexpr const char* OUTPUT = "output";
constexpr const char* FINAL_SEM = "final";
constexpr const char* BARRIER_SEM = "barrier";

// The fabric target toward `peer`. Same resolution as legacy append_fabric_connection_rt_args: on a 2D fabric the
// peer itself; on a 1D fabric the first direction, in the order N, S, E, W, Z, in which it is a neighbour.
tt::tt_metal::experimental::FabricTargets fabric_target(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_fabric::FabricNodeId self,
    tt::tt_fabric::FabricNodeId peer) {
    using tt::tt_fabric::RoutingDirection;
    if (tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(mesh_device))) {
        return tt::tt_metal::experimental::Fabric2DTargets{peer};
    }
    for (const auto direction :
         {RoutingDirection::N, RoutingDirection::S, RoutingDirection::E, RoutingDirection::W, RoutingDirection::Z}) {
        const auto neighbours = tt::tt_fabric::pipeline_get_chip_neighbors(mesh_device, self, direction);
        const auto it = neighbours.find(*peer.mesh_id);
        if (it != neighbours.end() && std::ranges::find(it->second, peer.chip_id) != it->second.end()) {
            return tt::tt_metal::experimental::Fabric1DTargets{direction};
        }
    }
    TT_THROW("slice_reshard_async: no fabric direction from {} to {}", self, peer);
}

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_at(
    const SliceReshardAsyncParams& args,
    const ttnn::MeshCoordinate& mesh_coord,
    const Tensor& input_tensor,
    const Tensor& output_tensor) {
    using namespace tt::tt_metal;
    const DFBSpecName OUT{"out"};
    const TensorParamName INPUT_TENSOR{INPUT};
    const TensorParamName OUTPUT_TENSOR{OUTPUT};
    const GlobalSemaphoreParamName FINAL{FINAL_SEM};
    const GlobalSemaphoreParamName BARRIER{BARRIER_SEM};

    auto* mesh_device = input_tensor.device();
    const auto& mesh_view = mesh_device->get_view();
    // User specified the cluster-axis. Derive the ring based on the current coordinate
    // and the cluster-axis.
    const auto fabric_node_ids = (args.cluster_axis == 0) ? mesh_view.get_fabric_node_ids_on_column(mesh_coord[1])
                                                          : mesh_view.get_fabric_node_ids_on_row(mesh_coord[0]);
    const uint32_t ring_size = fabric_node_ids.size();
    const uint32_t ring_index = mesh_coord[args.cluster_axis];

    std::optional<tt::tt_fabric::FabricNodeId> forward_fabric_node_id = std::nullopt;
    std::optional<tt::tt_fabric::FabricNodeId> backward_fabric_node_id = std::nullopt;
    if (ring_index != 0) {
        backward_fabric_node_id = fabric_node_ids.at(ring_index - 1);
    }
    if (ring_index != ring_size - 1) {
        forward_fabric_node_id = fabric_node_ids.at(ring_index + 1);
    }

    // Tensor Info
    const auto& input_tensor_shape = input_tensor.padded_shape();
    const auto& output_tensor_shape = output_tensor.padded_shape();
    TT_FATAL(input_tensor.is_allocated(), "slice_reshard_async: input tensor buffer is null");
    TT_FATAL(output_tensor.is_allocated(), "slice_reshard_async: output tensor buffer is null");
    const auto& input_mesh_tensor = input_tensor.mesh_tensor();
    const auto& output_mesh_tensor = output_tensor.mesh_tensor();

    // Get OP Config, topology config
    const uint32_t page_size = static_cast<uint32_t>(input_mesh_tensor.mesh_buffer().page_size());
    uint32_t num_sticks_per_outer_dim = input_tensor_shape[1] * input_tensor_shape[2];
    uint32_t input_outer_dim_size = input_tensor_shape[0];
    uint32_t output_outer_dim_size = output_tensor_shape[0];
    bool is_first_device = !backward_fabric_node_id.has_value();
    bool is_last_device = !forward_fabric_node_id.has_value();
    // output coords for this device, in the input space
    uint32_t global_output_outer_dim_start = args.output_dim_offset + (output_outer_dim_size * ring_index);
    uint32_t global_output_outer_dim_end = args.output_dim_offset + (output_outer_dim_size * (ring_index + 1)) - 1;
    // input coords for this device, in the input space
    uint32_t global_input_outer_dim_start = input_outer_dim_size * ring_index;
    uint32_t global_input_outer_dim_end = (input_outer_dim_size * (ring_index + 1)) - 1;

    int32_t backward_device_end = (int32_t)global_input_outer_dim_start - 1;
    uint32_t outer_dims_from_backward = std::max(backward_device_end - (int32_t)global_output_outer_dim_start + 1, 0);
    int32_t forward_device_start = global_input_outer_dim_end + 1;
    uint32_t outer_dims_from_forward = std::max((int32_t)global_output_outer_dim_end - forward_device_start + 1, 0);
    uint32_t outer_dims_to_keep_start =
        std::max((int32_t)global_output_outer_dim_start - (int32_t)global_input_outer_dim_start, 0);
    uint32_t outer_dims_to_keep_end = std::min(
        outer_dims_to_keep_start - outer_dims_from_backward + output_outer_dim_size - 1, input_outer_dim_size - 1);
    int32_t backward_device_output_end =
        std::max((int32_t)global_output_outer_dim_start - 1, (int32_t)args.output_dim_offset - 1);
    uint32_t outer_dims_to_backward =
        is_first_device ? 0 : std::max(backward_device_output_end - (int32_t)global_input_outer_dim_start + 1, 0);
    int32_t forward_device_output_start =
        std::min(global_output_outer_dim_end + 1, output_outer_dim_size * ring_size - 1);
    uint32_t outer_dims_to_forward =
        is_last_device ? 0 : std::max((int32_t)global_input_outer_dim_end - forward_device_output_start + 1, 0);

    // Get worker cores
    CoreCoord core_grid(args.num_links * kNumDirections, 1);
    auto
        [num_cores,
         worker_core_ranges,
         core_group_1,
         core_group_2,
         num_sticks_per_core_group_1,
         num_sticks_per_core_group_2] = tt::tt_metal::split_work_to_cores(core_grid, num_sticks_per_outer_dim * 2);

    // Reader -> writer DFB, triple buffered
    uint32_t num_sticks_to_write_per_packet = 1;
    uint32_t dfb_num_entries = 3 * num_sticks_to_write_per_packet;  // triple buffering
    tt::DataFormat df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());

    // One reader and one writer kernel per direction, on cores {link * 2 + direction, 0}. Direction 1 sends forward,
    // direction 0 backward; is_first_chip/is_last_chip are as seen along the direction of travel.
    ProgramSpec spec{.name = "slice_reshard_async"};
    ProgramRunArgs run_args;
    const auto src_fabric_node_id = mesh_device->get_fabric_node_id(mesh_coord);
    for (uint32_t direction = 0; direction < kNumDirections; direction++) {
        const KernelSpecName READER{direction ? "reader_fwd" : "reader_bwd"};
        const KernelSpecName WRITER{direction ? "writer_fwd" : "writer_bwd"};
        const auto& peer = direction ? forward_fabric_node_id : backward_fabric_node_id;
        const uint32_t is_first_chip = direction ? is_first_device : is_last_device;
        const uint32_t is_last_chip = direction ? is_last_device : is_first_device;
        const uint32_t outer_dims_to_send = direction ? outer_dims_to_forward : outer_dims_to_backward;

        spec.kernels.push_back(KernelSpec{
            .unique_id = READER,
            .source = "ttnn/cpp/ttnn/operations/experimental/ccl/slice_reshard_async/device/kernels/"
                      "minimal_default_reader.cpp",
            .dfb_bindings = {DFBBinding{
                .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
            .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT_TENSOR, .accessor_name = "input"}},
            .global_semaphore_bindings = {GlobalSemaphoreBinding{
                .global_semaphore_parameter_name = FINAL, .accessor_name = "out_ready_sem"}},
            .compile_time_args =
                {
                    {"is_first_chip", is_first_chip},
                    {"is_last_chip", is_last_chip},
                    {"direction", direction},
                    {"stick_size", page_size},
                },
            .runtime_arg_schema =
                {.runtime_arg_names = {"stick_start_id", "num_sticks_to_read"},
                 .common_runtime_arg_names =
                     {"input_outer_dim_size",
                      "outer_dims_to_forward",
                      "outer_dims_from_forward",
                      "outer_dims_to_keep_start",
                      "outer_dims_to_keep_end",
                      "num_sticks_per_outer_dim"}},
            .hw_config = ttnn::create_reader_datamovement_config(),
        });
        KernelSpec writer{
            .unique_id = WRITER,
            .source =
                "ttnn/cpp/ttnn/operations/experimental/ccl/slice_reshard_async/device/kernels/"
                "minimal_default_writer.cpp",
            .dfb_bindings = {DFBBinding{
                .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER}},
            .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT_TENSOR, .accessor_name = "output"}},
            .global_semaphore_bindings =
                {
                    GlobalSemaphoreBinding{.global_semaphore_parameter_name = FINAL, .accessor_name = "out_ready_sem"},
                    GlobalSemaphoreBinding{.global_semaphore_parameter_name = BARRIER, .accessor_name = "barrier_sem"},
                },
            .compile_time_args =
                {
                    {"is_first_chip", is_first_chip},
                    {"is_last_chip", is_last_chip},
                    {"direction", direction},
                    {"stick_size", page_size},
                },
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {"stick_start_id",
                      "num_sticks_to_read",
                      "out_ready_sem_noc0_x",
                      "out_ready_sem_noc0_y",
                      "barrier_sem_noc0_x",
                      "barrier_sem_noc0_y"},
                 .common_runtime_arg_names =
                     {"output_outer_dim_size",
                      "outer_dims_to_forward",
                      "outer_dims_to_keep_start",
                      "outer_dims_to_keep_end",
                      "outer_dims_to_receive",
                      "outer_dims_from_forward",
                      "num_sticks_per_outer_dim",
                      "use_barrier_sem"}},
            .hw_config = ttnn::create_writer_datamovement_config(),
        };

        KernelRunArgs reader_run_args{.kernel = READER};
        reader_run_args.common_runtime_arg_values = {
            {"input_outer_dim_size", input_outer_dim_size},
            {"outer_dims_to_forward", outer_dims_to_send},
            {"outer_dims_from_forward", outer_dims_from_forward},
            {"outer_dims_to_keep_start", outer_dims_to_keep_start},
            {"outer_dims_to_keep_end", outer_dims_to_keep_end},
            {"num_sticks_per_outer_dim", num_sticks_per_outer_dim},
        };
        KernelRunArgs writer_run_args{.kernel = WRITER};
        writer_run_args.common_runtime_arg_values = {
            {"output_outer_dim_size", output_outer_dim_size},
            {"outer_dims_to_forward", outer_dims_to_send},
            {"outer_dims_to_keep_start", outer_dims_to_keep_start},
            {"outer_dims_to_keep_end", outer_dims_to_keep_end},
            {"outer_dims_to_receive", direction ? outer_dims_from_backward : outer_dims_from_forward},
            {"outer_dims_from_forward", outer_dims_from_forward},
            {"num_sticks_per_outer_dim", num_sticks_per_outer_dim},
            {"use_barrier_sem", 1u},
        };

        std::set<CoreRange> direction_cores;
        Table<NodeCoord, uint32_t> fabric_links;
        uint32_t stick_start_id = 0;
        for (uint32_t link = 0; link < args.num_links; link++) {
            CoreCoord core = {(link * kNumDirections) + direction, 0};
            CoreCoord opposite_core = {(link * kNumDirections) + (1 - direction), 0};
            CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);
            CoreCoord virtual_opposite_core = mesh_device->worker_core_from_logical_core(opposite_core);
            // Both cores of a link take the same sticks; the link's share is that of its direction-1 core.
            const CoreCoord link_last_core = {(link * kNumDirections) + 1, 0};
            const uint32_t num_sticks_to_read =
                core_group_1.contains(link_last_core) ? num_sticks_per_core_group_1 : num_sticks_per_core_group_2;
            const uint32_t core_sticks_to_read =
                core_group_1.contains(core) ? num_sticks_per_core_group_1 : num_sticks_per_core_group_2;

            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"stick_start_id", stick_start_id}, {"num_sticks_to_read", core_sticks_to_read}});
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {
                    {"stick_start_id", stick_start_id},
                    {"num_sticks_to_read", core_sticks_to_read},
                    {"out_ready_sem_noc0_x", virtual_core.x},
                    {"out_ready_sem_noc0_y", virtual_core.y},
                    {"barrier_sem_noc0_x", virtual_opposite_core.x},
                    {"barrier_sem_noc0_y", virtual_opposite_core.y},
                });
            direction_cores.insert(CoreRange(core));
            fabric_links.emplace(core, link);
            stick_start_id += num_sticks_to_read;
        }

        if (peer.has_value()) {
            const tt::tt_metal::experimental::FabricConnectionsSpecName routes{direction ? "fwd_routes" : "bwd_routes"};
            spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
                .unique_id = routes,
                .targets = fabric_target(*mesh_device, src_fabric_node_id, *peer),
                .links = std::move(fabric_links),
            });
            writer.advanced_options.fabric_connection_bindings.push_back(
                tt::tt_metal::experimental::FabricConnectionBinding{
                    .fabric_connections_spec_name = routes, .accessor_name = direction ? "fwd" : "bwd"});
        }
        spec.kernels.push_back(std::move(writer));
        spec.work_units.push_back(WorkUnitSpec{
            .name = direction ? "fwd" : "bwd",
            .kernels = {READER, WRITER},
            .target_nodes = CoreRangeSet(direction_cores)});
        run_args.kernel_run_args.push_back(std::move(reader_run_args));
        run_args.kernel_run_args.push_back(std::move(writer_run_args));
    }

    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT, .entry_size = page_size, .num_entries = dfb_num_entries, .data_format_metadata = df});
    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT_TENSOR, .spec = input_mesh_tensor.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT_TENSOR, .spec = output_mesh_tensor.tensor_spec()},
    };
    spec.global_semaphore_parameters = {
        GlobalSemaphoreParameter{.unique_id = FINAL}, GlobalSemaphoreParameter{.unique_id = BARRIER}};

    run_args.tensor_args.emplace(INPUT_TENSOR, input_mesh_tensor);
    run_args.tensor_args.emplace(OUTPUT_TENSOR, output_mesh_tensor);
    run_args.global_semaphore_args.emplace(FINAL, std::cref(args.final_semaphore));
    run_args.global_semaphore_args.emplace(BARRIER, std::cref(args.barrier_semaphore));

    return {
        .range = ttnn::MeshCoordinateRange(mesh_coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts SliceReshardAsyncProgramFactory::create_mesh_workload_artifacts(
    const SliceReshardAsyncParams& args,
    const Tensor& tensor_args,
    Tensor& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    const auto coords = tensor_coords.coords();
    artifacts.programs.reserve(coords.size());
    // Ring index and forward/backward neighbors depend on the coordinate, so each coord gets its own program.
    for (const auto& coord : coords) {
        artifacts.programs.push_back(
            CMAKE_UNIQUE_NAMESPACE::build_program_at(args, coord, tensor_args, tensor_return_value));
    }
    return artifacts;
}

tt::tt_metal::ProgramRunArgs SliceReshardAsyncProgramFactory::override_runtime_arguments(
    const SliceReshardAsyncParams& args,
    const Tensor& tensor_args,
    Tensor& tensor_return_value,
    const ttnn::MeshCoordinateRange& /*range*/) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    tt::tt_metal::ProgramRunArgs run_args;
    run_args.tensor_args.emplace(tt::tt_metal::TensorParamName{INPUT}, tensor_args.mesh_tensor());
    run_args.tensor_args.emplace(tt::tt_metal::TensorParamName{OUTPUT}, tensor_return_value.mesh_tensor());
    run_args.global_semaphore_args.emplace(
        tt::tt_metal::GlobalSemaphoreParamName{FINAL_SEM}, std::cref(args.final_semaphore));
    run_args.global_semaphore_args.emplace(
        tt::tt_metal::GlobalSemaphoreParamName{BARRIER_SEM}, std::cref(args.barrier_semaphore));
    return run_args;
}

}  // namespace ttnn::experimental::prim
