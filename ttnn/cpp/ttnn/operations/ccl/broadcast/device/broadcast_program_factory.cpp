// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/ccl/broadcast/device/broadcast_program_factory.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/ccl_command_stream_builders.hpp"
#include "ttnn/operations/ccl/common/host/command_backend_runtime_args_overrider.hpp"
#include "ttnn/operations/ccl/common/types/ccl_types_args_emitters.hpp"
#include "ttnn/operations/ccl/common/uops/command_lowering.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/global_semaphore.hpp"

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <algorithm>
#include <numeric>

namespace ttnn::prim {

namespace {
// ccl/ is a unity build, and ccl/all_broadcast binds the same kernels under the same names, so this file's
// helpers and spec names live in a per-source namespace.
namespace CMAKE_UNIQUE_NAMESPACE {

using tt::tt_metal::AddRuntimeArgsForNode;
using tt::tt_metal::DataflowBufferSpec;
using tt::tt_metal::DFBBinding;
using tt::tt_metal::DFBEndpointType;
using tt::tt_metal::DFBSpecName;
using tt::tt_metal::GlobalSemaphoreBinding;
using tt::tt_metal::GlobalSemaphoreParameter;
using tt::tt_metal::GlobalSemaphoreParamName;
using tt::tt_metal::KernelRunArgs;
using tt::tt_metal::KernelSpec;
using tt::tt_metal::KernelSpecName;
using tt::tt_metal::NodeCoord;
using tt::tt_metal::ProgramRunArgs;
using tt::tt_metal::ProgramSpec;
using tt::tt_metal::Table;
using tt::tt_metal::TensorBinding;
using tt::tt_metal::TensorParameter;
using tt::tt_metal::TensorParamName;
using tt::tt_metal::WorkUnitSpec;
using tt::tt_metal::experimental::FabricConnectionBinding;
using tt::tt_metal::experimental::FabricConnectionsSpec;
using tt::tt_metal::experimental::FabricConnectionsSpecName;

const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const DFBSpecName IN0{"in0"};
const TensorParamName SRC{"src"};
const TensorParamName DST{"dst"};
const GlobalSemaphoreParamName OUT_READY{"out_ready"};
const GlobalSemaphoreParamName BARRIER{"barrier"};
const FabricConnectionsSpecName ROUTES{"routes"};

// The fabric targets of the routes to `peers`, in order. Same resolution as legacy
// append_fabric_connection_rt_args (tt_metal/fabric/fabric.cpp): on a 2D fabric a target is the peer itself; on a
// 1D fabric it is the first direction, in the order N, S, E, W, Z, in which the peer is an immediate neighbour.
tt::tt_metal::experimental::FabricTargets fabric_targets(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_fabric::FabricNodeId self,
    const std::vector<tt::tt_fabric::FabricNodeId>& peers) {
    using tt::tt_fabric::RoutingDirection;
    if (tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(mesh_device))) {
        return tt::tt_metal::experimental::Fabric2DTargets(peers);
    }
    tt::tt_metal::experimental::Fabric1DTargets directions;
    directions.reserve(peers.size());
    for (const auto& peer : peers) {
        std::optional<RoutingDirection> found;
        for (const auto direction :
             {RoutingDirection::N,
              RoutingDirection::S,
              RoutingDirection::E,
              RoutingDirection::W,
              RoutingDirection::Z}) {
            const auto neighbours = tt::tt_fabric::pipeline_get_chip_neighbors(mesh_device, self, direction);
            const auto it = neighbours.find(*peer.mesh_id);
            if (it != neighbours.end() && std::ranges::find(it->second, peer.chip_id) != it->second.end()) {
                found = direction;
                break;
            }
        }
        if (!found.has_value()) {
            TT_THROW("Could not find any forwarding direction from {} to {}", self, peer);
        }
        directions.push_back(*found);
    }
    return directions;
}

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_broadcast_program_at(
    const BroadcastParams& operation_attributes,
    const ttnn::MeshCoordinate& coord,
    const BroadcastInputs& tensor_args,
    Tensor& tensor_return_value,
    const tt::tt_metal::GlobalSemaphore& semaphore,
    const tt::tt_metal::GlobalSemaphore& barrier_semaphore) {
    const auto& input_tensor = tensor_args.input_tensor;
    TT_FATAL(input_tensor.is_allocated(), "broadcast requires an allocated input buffer");
    TT_FATAL(tensor_return_value.is_allocated(), "broadcast requires an allocated output buffer");
    const auto& input_mesh_tensor = input_tensor.mesh_tensor();
    const auto& output_mesh_tensor = tensor_return_value.mesh_tensor();

    auto* mesh_device = input_tensor.device();

    uint32_t ring_size = operation_attributes.ring_size;
    uint32_t ring_index =
        ::ttnn::ccl::get_linearized_index_from_physical_coord(input_tensor, coord, operation_attributes.cluster_axis);

    [[maybe_unused]] bool is_first_chip = ring_index == 0;
    [[maybe_unused]] bool is_last_chip = ring_index == ring_size - 1;
    log_trace(
        tt::LogOp, "DEBUG: device coord: {}, is_first_chip: {}, is_last_chip: {}", coord, is_first_chip, is_last_chip);

    std::optional<MeshCoordinate> forward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, coord, 1, operation_attributes.topology, operation_attributes.cluster_axis);
    std::optional<MeshCoordinate> backward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, coord, -1, operation_attributes.topology, operation_attributes.cluster_axis);
    TT_FATAL(forward_coord.has_value() || backward_coord.has_value(), "DEBUG: forward_coord or backward_coord is null");

    bool tilized = input_tensor.layout() == ttnn::TILE_LAYOUT;

    uint32_t num_width_shards = 1;
    if (!tilized && (input_tensor.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED ||
                     input_tensor.memory_config().memory_layout() == TensorMemoryLayout::BLOCK_SHARDED)) {
        num_width_shards = input_tensor.padded_shape()[-1] / input_tensor.memory_config().shard_spec()->shape[1];
    }

    // Get OP Config, topology config
    auto [num_targets_forward, num_targets_backward] = ::ttnn::ccl::get_forward_backward_line_mcast_distance(
        ring_size, ring_index, operation_attributes.topology, true);

    // Get worker cores, assuming 1 worker per link
    uint32_t num_workers_per_link = 1;
    const auto [sender_worker_core_range, sender_worker_cores] = ::ttnn::ccl::choose_worker_cores(
        operation_attributes.num_links,
        num_workers_per_link,
        mesh_device,
        operation_attributes.sub_device_id,
        CoreCoord(0, 0),
        std::nullopt);

    // Info for RM tensors
    uint32_t page_size = input_tensor.mesh_buffer().aligned_page_size();

    uint32_t num_rows = std::accumulate(
        input_tensor.logical_shape().cbegin(),
        input_tensor.logical_shape().cend() - 1,
        1u,
        std::multiplies<uint32_t>());

    // L1 Scratch DFB Creation
    DataType dtype = input_tensor.dtype();
    // Cap payloads at the fabric max payload, not the channel buffer size: the channel buffer also holds
    // the packet header, so a row-major chunk sized to the full buffer overflows the router slot.
    const uint32_t fabric_max_packet_size_bytes = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes();
    const uint32_t MAX_PACKET_SIZE_BYTES =
        dtype == DataType::BFLOAT16 ? std::bit_floor(fabric_max_packet_size_bytes) : fabric_max_packet_size_bytes;
    const size_t packet_size_bytes = tilized ? fabric_max_packet_size_bytes : MAX_PACKET_SIZE_BYTES;
    size_t max_packet_size = packet_size_bytes;
    uint32_t l1_scratch_dfb_page_size_bytes = input_tensor.mesh_buffer().aligned_page_size();
    uint32_t num_pages_per_packet = packet_size_bytes / l1_scratch_dfb_page_size_bytes;
    uint32_t dfb_num_pages = 3 * num_pages_per_packet;  // triple buffering
    tt::DataFormat df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    uint32_t dfb_entry_size = l1_scratch_dfb_page_size_bytes;
    uint32_t dfb_num_entries = dfb_num_pages;

    uint32_t buffer_page_size = page_size;
    uint32_t num_packets_per_page =
        static_cast<uint32_t>(std::ceil(static_cast<double>(buffer_page_size) / max_packet_size));
    if (!tilized) {
        if (num_width_shards > 1) {
            buffer_page_size = input_tensor.memory_config().shard_spec()->shape[1] * input_tensor.element_size();
        }

        uint32_t num_rows_per_packet = (max_packet_size / buffer_page_size >= 2) ? 2 : 1;
        dfb_entry_size = buffer_page_size;
        dfb_num_entries = 3 * num_rows_per_packet;
    }

    // Tensor Info
    const auto input_tensor_num_pages = input_tensor.mesh_buffer().num_pages();
    bool is_sender = coord == operation_attributes.sender_coord;

    // KERNEL CREATION
    // Reader
    KernelSpec::CompileTimeArgs reader_compile_args = {
        {"packet_size_in_pages", num_pages_per_packet},
        {"tensor0_page_size", input_tensor.mesh_buffer().aligned_page_size()},
        {"is_sender", static_cast<uint32_t>(is_sender)},
    };

    if (!tilized) {
        reader_compile_args = {
            {"page_size", buffer_page_size},
            {"num_rows_per_packet", static_cast<uint32_t>((max_packet_size / buffer_page_size >= 2) ? 2 : 1)},
            {"num_packets_per_page", num_packets_per_page},
            {"max_packet_size", static_cast<uint32_t>(max_packet_size)},
            {"is_sender", static_cast<uint32_t>(is_sender)},
        };
    }

    // Writer kernel
    KernelSpec::CompileTimeArgs writer_compile_args = {
        {"packet_size_in_pages", num_pages_per_packet},
        {"tensor0_page_size", input_tensor.mesh_buffer().aligned_page_size()},
        {"num_targets_forward_direction", num_targets_forward},
        {"num_targets_backward_direction", num_targets_backward},
        {"is_sender", static_cast<uint32_t>(is_sender)},
    };

    if (!tilized) {
        writer_compile_args = {
            {"page_size", buffer_page_size},
            {"max_packet_size", static_cast<uint32_t>(max_packet_size)},
            {"num_rows_per_packet", static_cast<uint32_t>((max_packet_size / buffer_page_size >= 2) ? 2 : 1)},
            {"num_packets_per_row", num_packets_per_page},
            {"num_targets_forward_direction", num_targets_forward},
            {"num_targets_backward_direction", num_targets_backward},
            {"is_sender", static_cast<uint32_t>(is_sender)},
        };
    }
    std::vector<uint32_t> mcast_forward_args(2, 0);
    std::vector<uint32_t> mcast_backward_args(2, 0);
    if (forward_coord.has_value()) {
        mcast_forward_args[0] = 1;
        mcast_forward_args[1] = num_targets_forward;
    }
    if (backward_coord.has_value()) {
        mcast_backward_args[0] = 1;
        mcast_backward_args[1] = num_targets_backward;
    }
    writer_compile_args.emplace("start_distance_in_hops_forward", mcast_forward_args[0]);
    writer_compile_args.emplace("range_hops_forward", mcast_forward_args[1]);
    writer_compile_args.emplace("start_distance_in_hops_backward", mcast_backward_args[0]);
    writer_compile_args.emplace("range_hops_backward", mcast_backward_args[1]);

    // The tile and row-major kernels name their page-range runtime args after the pages they walk.
    const char* page_id_start_name = tilized ? "tile_id_start" : "row_id_start";
    const char* page_id_end_name = tilized ? "tile_id_end" : "row_id_end";

    // The kernels address interleaved and sharded tensors through TensorAccessor.
    KernelSpec reader_kernel{
        .unique_id = READER,
        .source = tilized ? "ttnn/cpp/ttnn/operations/ccl/broadcast/device/kernels/broadcast_tile_reader.cpp"
                          : "ttnn/cpp/ttnn/operations/ccl/broadcast/device/kernels/broadcast_rm_reader.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = IN0,
                    .accessor_name = "in0",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = SRC,
                    .accessor_name = "src",
                },
            },
        .compile_time_args = std::move(reader_compile_args),
        .runtime_arg_schema = {.runtime_arg_names = {page_id_start_name, page_id_end_name}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    // Writer
    KernelSpec writer_kernel{
        .unique_id = WRITER,
        .source = tilized ? "ttnn/cpp/ttnn/operations/ccl/broadcast/device/kernels/broadcast_tile_writer.cpp"
                          : "ttnn/cpp/ttnn/operations/ccl/broadcast/device/kernels/broadcast_rm_writer.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = IN0,
                    .accessor_name = "in0",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = DST,
                    .accessor_name = "dst",
                },
            },
        .global_semaphore_bindings =
            {
                GlobalSemaphoreBinding{
                    .global_semaphore_parameter_name = OUT_READY,
                    .accessor_name = "out_ready",
                },
                GlobalSemaphoreBinding{
                    .global_semaphore_parameter_name = BARRIER,
                    .accessor_name = "barrier",
                },
            },
        .compile_time_args = std::move(writer_compile_args),
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {
                        page_id_start_name,
                        page_id_end_name,
                        "wait_output_semaphore",
                        "reset_global_semaphore",
                        "out_ready_sem_noc0_x",
                        "out_ready_sem_noc0_y",
                        "out_ready_sem_wait_value",
                        "barrier_sem_noc0_x",
                        "barrier_sem_noc0_y",
                        "num_connections",
                    },
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    writer_kernel.advanced_options.fabric_connection_bindings.push_back(FabricConnectionBinding{
        .fabric_connections_spec_name = ROUTES,
        .accessor_name = "routes",
    });

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    // The writer opens a connection to each neighbour that exists, forward then backward.
    const auto sender_fabric_node_id = mesh_device->get_fabric_node_id(coord);
    std::vector<tt::tt_fabric::FabricNodeId> dst_nodes;
    if (forward_coord.has_value()) {
        const auto forward_coord_fabric_node_id = mesh_device->get_fabric_node_id(forward_coord.value());
        dst_nodes.push_back(forward_coord_fabric_node_id);
    }
    if (backward_coord.has_value()) {
        const auto backward_coord_fabric_node_id = mesh_device->get_fabric_node_id(backward_coord.value());
        dst_nodes.push_back(backward_coord_fabric_node_id);
    }
    Table<NodeCoord, uint32_t> fabric_links;

    // Kernel Runtime Args
    CoreCoord drain_sync_core;  // the first worker of each chip is the drain sync core, which contains the output ready
                                // semaphore
    CoreCoord barrier_core;
    for (uint32_t link = 0; link < operation_attributes.num_links; link++) {
        CoreCoord core = sender_worker_cores[link];
        if (link == 0) {
            // drain sync core is the first worker core
            drain_sync_core = mesh_device->worker_core_from_logical_core(core);
        }

        barrier_core = mesh_device->worker_core_from_logical_core(core);

        // Set reader runtime args
        uint32_t base_pages_per_worker = input_tensor_num_pages / operation_attributes.num_links;
        if (!tilized) {
            base_pages_per_worker = num_rows / operation_attributes.num_links;
        }
        uint32_t remainder = input_tensor_num_pages % operation_attributes.num_links;
        uint32_t input_tile_id_start = (link * base_pages_per_worker) + std::min(link, remainder);
        uint32_t input_tile_id_end = ((link + 1) * base_pages_per_worker) + std::min(link + 1, remainder);
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {
                {page_id_start_name, input_tile_id_start * num_width_shards},
                {page_id_end_name, input_tile_id_end * num_width_shards},
            });

        // Set writer runtime args
        bool wait_output_semaphore = (link == 0) && !is_sender;
        bool reset_global_semaphore = (link == 0) && !is_sender;
        uint32_t out_ready_sem_wait_value = 1 * operation_attributes.num_links;
        uint32_t output_tile_id_start = input_tile_id_start;
        uint32_t output_tile_id_end = input_tile_id_end;
        auto num_connections = (int)forward_coord.has_value() + (int)backward_coord.has_value();
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {
                {page_id_start_name, output_tile_id_start * num_width_shards},
                {page_id_end_name, output_tile_id_end * num_width_shards},
                {"wait_output_semaphore", static_cast<uint32_t>(wait_output_semaphore)},
                {"reset_global_semaphore", static_cast<uint32_t>(reset_global_semaphore)},
                {"out_ready_sem_noc0_x", static_cast<uint32_t>(drain_sync_core.x)},
                {"out_ready_sem_noc0_y", static_cast<uint32_t>(drain_sync_core.y)},
                {"out_ready_sem_wait_value", out_ready_sem_wait_value},
                {"barrier_sem_noc0_x", static_cast<uint32_t>(barrier_core.x)},
                {"barrier_sem_noc0_y", static_cast<uint32_t>(barrier_core.y)},
                {"num_connections", static_cast<uint32_t>(num_connections)},
            });

        fabric_links.emplace(core, link);
    }

    ProgramSpec spec{
        .name = "broadcast",
        .kernels = {std::move(reader_kernel), std::move(writer_kernel)},
        .dataflow_buffers =
            {
                DataflowBufferSpec{
                    .unique_id = IN0,
                    .entry_size = dfb_entry_size,
                    .num_entries = dfb_num_entries,
                    .data_format_metadata = df,
                },
            },
        .tensor_parameters =
            {
                TensorParameter{.unique_id = SRC, .spec = input_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = DST, .spec = output_mesh_tensor.tensor_spec()},
            },
        .global_semaphore_parameters =
            {
                GlobalSemaphoreParameter{.unique_id = OUT_READY},
                GlobalSemaphoreParameter{.unique_id = BARRIER},
            },
        .work_units =
            {
                WorkUnitSpec{
                    .name = "broadcast",
                    .kernels = {READER, WRITER},
                    .target_nodes = sender_worker_core_range,
                },
            },
    };
    spec.advanced_options.fabric_connections.push_back(FabricConnectionsSpec{
        .unique_id = ROUTES,
        .targets = fabric_targets(*mesh_device, sender_fabric_node_id, dst_nodes),
        .links = std::move(fabric_links),
    });

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args.emplace(SRC, input_mesh_tensor);
    run_args.tensor_args.emplace(DST, output_mesh_tensor);
    run_args.global_semaphore_args.emplace(OUT_READY, std::cref(semaphore));
    run_args.global_semaphore_args.emplace(BARRIER, std::cref(barrier_semaphore));

    return {
        .range = ttnn::MeshCoordinateRange(coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts BroadcastProgramFactory::create_mesh_workload_artifacts(
    const BroadcastParams& operation_attributes,
    const BroadcastInputs& tensor_args,
    Tensor& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;

    auto* mesh_device = tensor_args.input_tensor.device();
    auto subdevice_id = operation_attributes.sub_device_id.value_or(mesh_device->get_sub_device_ids().at(0));
    const auto available_cores = mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, subdevice_id);
    ttsl::SmallVector<tt::tt_metal::SubDeviceId> subdevices = {subdevice_id};

    // The program cache keeps these allocated for the cached workload. Fill the vector before taking references:
    // growing it moves its elements.
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0));
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0));
    const auto& init_barrier_semaphore = artifacts.global_semaphores[0];
    const auto& final_barrier_semaphore = artifacts.global_semaphores[1];
    log_debug(tt::LogOp, "Semaphores allocated and waiting for all devices to be ready");
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, subdevices);
    log_debug(tt::LogOp, "All devices are ready, starting program execution");

    artifacts.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        artifacts.programs.push_back(CMAKE_UNIQUE_NAMESPACE::build_broadcast_program_at(
            operation_attributes,
            coord,
            tensor_args,
            tensor_return_value,
            final_barrier_semaphore,
            init_barrier_semaphore));
    }

    return artifacts;
}

}  // namespace ttnn::prim
