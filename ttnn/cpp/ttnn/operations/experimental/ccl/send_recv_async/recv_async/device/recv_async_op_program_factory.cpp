// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "recv_async_op_program_factory.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/experimental/metal2_host_api/mesh_socket_parameter.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <internal/mesh_device.hpp>
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/ccl/send_recv_async/send_recv_utils.hpp"

namespace ttnn::experimental::prim {

namespace {

namespace CMAKE_UNIQUE_NAMESPACE {

using tt::tt_metal::TensorParamName;
using tt::tt_metal::distributed::MeshSocket;
using tt::tt_metal::distributed::SocketConnection;
using tt::tt_metal::experimental::MeshSocketParamName;

const TensorParamName OUTPUT{"output"};
const MeshSocketParamName SOCKET{"socket"};

// The run args that change between two calls with the same program hash.
tt::tt_metal::ProgramRunArgs rebind_run_args(const MeshSocket& mesh_socket, const Tensor& output_tensor) {
    tt::tt_metal::ProgramRunArgs run_args;
    run_args.tensor_args.emplace(OUTPUT, output_tensor.mesh_tensor());
    run_args.advanced_options.mesh_socket_args.emplace(SOCKET, std::cref(mesh_socket));
    return run_args;
}

// `connections` are the socket connections whose receiver core is on the device at `coord`, in socket order.
ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_at(
    const MeshSocket& mesh_socket,
    const Tensor& output_tensor,
    const ttnn::MeshCoordinate& coord,
    const std::vector<SocketConnection>& connections) {
    using tt::tt_metal::AddRuntimeArgsForNode;
    using tt::tt_metal::CoreRange;
    using tt::tt_metal::CoreRangeSet;
    using tt::tt_metal::DataflowBufferSpec;
    using tt::tt_metal::DFBBinding;
    using tt::tt_metal::DFBEndpointType;
    using tt::tt_metal::DFBSpecName;
    using tt::tt_metal::KernelRunArgs;
    using tt::tt_metal::KernelSpec;
    using tt::tt_metal::KernelSpecName;
    using tt::tt_metal::NodeCoord;
    using tt::tt_metal::Table;
    using tt::tt_metal::TensorBinding;
    using tt::tt_metal::TensorParameter;
    using tt::tt_metal::WorkUnitSpec;
    using tt::tt_metal::distributed::SocketEndpoint;
    using tt::tt_metal::experimental::FabricConnectionsSpecName;

    const KernelSpecName WRITER{"writer"};
    const DFBSpecName SCRATCH{"scratch"};

    auto* mesh_device = output_tensor.device();
    auto* target_device = tt::tt_metal::internal::get_device(*mesh_device, coord);
    const auto& socket_mem_config = mesh_socket.get_config().socket_mem_config;
    const auto& output_mesh_buffer = output_tensor.mesh_buffer();

    const auto receiver_fabric_node_id = mesh_device->get_fabric_node_id(coord);
    const auto sender_fabric_node_id = [&](const SocketConnection& connection) {
        return mesh_socket.get_fabric_node_id(SocketEndpoint::SENDER, connection.sender_core.device_coord);
    };

    const uint32_t num_cores = connections.size();
    const uint32_t num_available_links =
        tt::tt_fabric::get_forwarding_link_indices(
            *mesh_device, receiver_fabric_node_id, sender_fabric_node_id(connections.front()))
            .size();
    TT_FATAL(
        num_cores <= num_available_links,
        "Cannot create {} receiver-sender pairs with only {} available fabric links between devices. "
        "Reduce the number of cores per device.",
        num_cores,
        num_available_links);

    // TODO #24995: These parameters should be derived from the expected tensor/socket configuration
    const uint32_t max_alignment = std::max<uint32_t>(
        target_device->allocator()->get_alignment(socket_mem_config.socket_storage_type),
        output_mesh_buffer.alignment());
    const uint32_t output_page_size = output_mesh_buffer.aligned_page_size();
    const uint32_t socket_aligned_page_size = tt::align(output_page_size, max_alignment);
    const uint32_t total_num_pages = output_mesh_buffer.num_pages();

    const uint32_t pages_per_core = total_num_pages / num_cores;
    const uint32_t remainder_pages = total_num_pages % num_cores;

    const uint32_t fabric_max_payload_size = tt::round_down(
        std::min(
            tt::tt_fabric::get_tt_fabric_max_payload_size_bytes(), static_cast<size_t>(socket_mem_config.fifo_size)),
        max_alignment);
    // A socket block is a whole number of small pages, or one large page.
    const uint32_t num_pages_per_packet = fabric_max_payload_size / socket_aligned_page_size;
    const uint32_t num_pages_per_block = std::max(num_pages_per_packet, 1u);
    const uint32_t socket_block_size = num_pages_per_block * socket_aligned_page_size;

    const bool socket_storage_in_dram = socket_mem_config.socket_storage_type == tt::tt_metal::BufferType::DRAM;

    tt::tt_metal::ProgramSpec spec{
        .name = "recv_async",
        .tensor_parameters = {TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()}},
    };
    spec.advanced_options.mesh_socket_parameters.push_back({.unique_id = SOCKET});
    auto run_args = rebind_run_args(mesh_socket, output_tensor);

    // The kernel that owns the socket. With an L1 FIFO, it writes the output straight from the FIFO. With a DRAM FIFO,
    // it reads the FIFO into the scratch DFB, and a second kernel writes the output.
    KernelSpec socket_kernel;
    if (!socket_storage_in_dram) {
        socket_kernel = KernelSpec{
            .source =
                "ttnn/cpp/ttnn/operations/experimental/ccl/send_recv_async/recv_async/device/kernels/"
                "receiver_inplace_writer.cpp",
            .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
            .compile_time_args =
                {{"output_page_size", output_page_size},
                 {"socket_block_size", socket_block_size},
                 {"socket_page_size", socket_aligned_page_size},
                 {"num_pages_per_packet", num_pages_per_packet}},
            .runtime_arg_schema =
                {.runtime_arg_names = {"num_pages", "page_start_offset", "num_whole_packets", "num_pages_remainder"}},
            .hw_config = ttnn::create_writer_datamovement_config(),
        };
    } else {
        socket_kernel = KernelSpec{
            .source =
                "ttnn/cpp/ttnn/operations/experimental/ccl/send_recv_async/recv_async/device/kernels/"
                "receiver_reader.cpp",
            .dfb_bindings = {DFBBinding{
                .dfb_spec_name = SCRATCH, .accessor_name = "scratch", .endpoint_type = DFBEndpointType::PRODUCER}},
            .compile_time_args =
                {{"socket_block_size", socket_block_size},
                 {"socket_page_size", socket_aligned_page_size},
                 {"num_pages_per_block", num_pages_per_block}},
            .runtime_arg_schema = {.runtime_arg_names = {"bank_id", "num_blocks", "block_remainder_pages"}},
            .hw_config = ttnn::create_reader_datamovement_config(),
        };
        spec.kernels.push_back(KernelSpec{
            .unique_id = WRITER,
            .source = "ttnn/cpp/ttnn/operations/experimental/ccl/send_recv_async/recv_async/device/kernels/"
                      "receiver_writer.cpp",
            .dfb_bindings = {DFBBinding{
                .dfb_spec_name = SCRATCH, .accessor_name = "scratch", .endpoint_type = DFBEndpointType::CONSUMER}},
            .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
            .compile_time_args = {{"output_page_size", output_page_size}},
            .runtime_arg_schema = {.runtime_arg_names = {"page_start_offset", "num_pages"}},
            .hw_config = ttnn::create_writer_datamovement_config(),
        });
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = SCRATCH,
            .entry_size = socket_aligned_page_size,
            .num_entries = 2 * num_pages_per_block,
            .data_format_metadata = tt::tt_metal::datatype_to_dataformat_converter(output_tensor.dtype()),
        });
    }

    // A fabric connection binding has one target for all the nodes of its kernel, so the cores that receive from one
    // device share a socket kernel: socket kernel i receives from sender_nodes[i].
    std::vector<tt::tt_fabric::FabricNodeId> sender_nodes;
    std::vector<KernelRunArgs> socket_kernel_run_args;
    std::vector<Table<NodeCoord, uint32_t>> socket_kernel_links;

    KernelRunArgs writer_run_args{.kernel = WRITER};
    uint32_t page_start_offset = 0;
    for (uint32_t core_idx = 0; core_idx < num_cores; ++core_idx) {
        const auto& connection = connections[core_idx];
        const auto& receiver_core = connection.receiver_core.core_coord;
        const uint32_t pages_for_this_core = pages_per_core + (core_idx < remainder_pages ? 1 : 0);

        const auto sender_node = sender_fabric_node_id(connection);
        const auto link_indices =
            tt::tt_fabric::get_forwarding_link_indices(*mesh_device, receiver_fabric_node_id, sender_node);
        TT_FATAL(!link_indices.empty(), "No fabric links from {} to {}", receiver_fabric_node_id, sender_node);

        const size_t sender_idx = std::ranges::find(sender_nodes, sender_node) - sender_nodes.begin();
        if (sender_idx == sender_nodes.size()) {
            sender_nodes.push_back(sender_node);
            socket_kernel_run_args.push_back({.kernel = KernelSpecName{fmt::format("socket_{}", sender_idx)}});
            socket_kernel_links.emplace_back();
        }
        socket_kernel_links[sender_idx].emplace(receiver_core, link_indices[core_idx % link_indices.size()]);

        if (!socket_storage_in_dram) {
            uint32_t num_whole_packets = 0, num_pages_remainder = 0;
            if (num_pages_per_packet > 0) {
                num_whole_packets = pages_for_this_core / num_pages_per_packet;
                num_pages_remainder = pages_for_this_core % num_pages_per_packet;
            }
            AddRuntimeArgsForNode(
                socket_kernel_run_args[sender_idx].runtime_arg_values,
                receiver_core,
                {{"num_pages", pages_for_this_core},
                 {"page_start_offset", page_start_offset},
                 {"num_whole_packets", num_whole_packets},
                 {"num_pages_remainder", num_pages_remainder}});
        } else {
            // TODO #24995: This should be derived from the expected tensor/socket configuration
            // Assign DRAM banks in round-robin for each receiver core
            const uint32_t bank_id =
                core_idx % target_device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
            AddRuntimeArgsForNode(
                socket_kernel_run_args[sender_idx].runtime_arg_values,
                receiver_core,
                {{"bank_id", bank_id},
                 {"num_blocks", pages_for_this_core / num_pages_per_block},
                 {"block_remainder_pages", pages_for_this_core % num_pages_per_block}});
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                receiver_core,
                {{"page_start_offset", page_start_offset}, {"num_pages", pages_for_this_core}});
        }

        page_start_offset += pages_for_this_core;
    }

    if (socket_storage_in_dram) {
        run_args.kernel_run_args.push_back(std::move(writer_run_args));
    }

    for (size_t i = 0; i < sender_nodes.size(); ++i) {
        const auto& kernel_name = socket_kernel_run_args[i].kernel;
        const FabricConnectionsSpecName route{fmt::format("to_sender_{}", i)};
        std::vector<CoreRange> receiver_cores;
        for (const auto& [core, _] : socket_kernel_links[i]) {
            receiver_cores.emplace_back(core);
        }

        KernelSpec& kernel = spec.kernels.emplace_back(socket_kernel);
        kernel.unique_id = kernel_name;
        kernel.advanced_options.mesh_socket_bindings.push_back(
            {.mesh_socket_parameter_name = SOCKET, .accessor_name = "from_sender"});
        kernel.advanced_options.fabric_connection_bindings.push_back(
            {.fabric_connections_spec_name = route, .accessor_name = "to_sender"});

        WorkUnitSpec work_unit{
            .name = fmt::format("receiver_{}", i),
            .kernels = {kernel_name},
            .target_nodes = CoreRangeSet(receiver_cores),
        };
        if (socket_storage_in_dram) {
            work_unit.kernels.push_back(WRITER);
        }
        spec.work_units.push_back(std::move(work_unit));
        spec.advanced_options.fabric_connections.push_back({
            .unique_id = route,
            .targets = ttnn::operations::ccl::common::get_fabric_targets(
                *mesh_device, receiver_fabric_node_id, {sender_nodes[i]}),
            .links = std::move(socket_kernel_links[i]),
        });
        run_args.kernel_run_args.push_back(std::move(socket_kernel_run_args[i]));
    }

    return {
        .range = ttnn::MeshCoordinateRange(coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts RecvAsyncProgramFactory::create_mesh_workload_artifacts(
    const RecvAsyncParams& operation_attributes,
    const Tensor& tensor_args,
    std::vector<Tensor>& /*tensor_return_value*/,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    const auto& mesh_socket = operation_attributes.mesh_socket;
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    for (const auto& coord : tensor_coords.coords()) {
        const auto connections = ttnn::send_recv_utils::get_connections_at(mesh_socket, coord);
        if (!connections.empty()) {
            artifacts.programs.push_back(
                CMAKE_UNIQUE_NAMESPACE::build_program_at(mesh_socket, tensor_args, coord, connections));
        }
    }
    return artifacts;
}

tt::tt_metal::ProgramRunArgs RecvAsyncProgramFactory::override_runtime_arguments(
    const RecvAsyncParams& operation_attributes,
    const Tensor& tensor_args,
    std::vector<Tensor>& /*tensor_return_value*/,
    const ttnn::MeshCoordinateRange& /*range*/) {
    return CMAKE_UNIQUE_NAMESPACE::rebind_run_args(operation_attributes.mesh_socket, tensor_args);
}

}  // namespace ttnn::experimental::prim
