// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "recv_direct_async_op_program_factory.hpp"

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
    using tt::tt_metal::CoreRange;
    using tt::tt_metal::CoreRangeSet;
    using tt::tt_metal::KernelSpec;
    using tt::tt_metal::KernelSpecName;
    using tt::tt_metal::NodeCoord;
    using tt::tt_metal::Table;
    using tt::tt_metal::TensorBinding;
    using tt::tt_metal::TensorParameter;
    using tt::tt_metal::WorkUnitSpec;
    using tt::tt_metal::distributed::SocketEndpoint;
    using tt::tt_metal::experimental::FabricConnectionsSpecName;

    auto* mesh_device = output_tensor.device();
    auto* target_device = tt::tt_metal::internal::get_device(*mesh_device, coord);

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

    const uint32_t max_alignment = std::max<uint32_t>(
        target_device->allocator()->get_alignment(mesh_socket.get_config().socket_mem_config.socket_storage_type),
        output_tensor.mesh_buffer().alignment());

    const KernelSpec handshake{
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/send_recv_async/recv_direct_async/device/kernels/"
            "receiver_direct.cpp",
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args = {{"handshake_page_size", ttnn::send_recv_utils::handshake_page_size(max_alignment)}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    tt::tt_metal::ProgramSpec spec{
        .name = "recv_direct_async",
        .tensor_parameters = {TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()}},
    };
    spec.advanced_options.mesh_socket_parameters.push_back({.unique_id = SOCKET});

    // A fabric connection binding has one target for all the nodes of its kernel, so the cores that receive from one
    // device share a kernel: handshake kernel i answers sender_nodes[i].
    std::vector<tt::tt_fabric::FabricNodeId> sender_nodes;
    std::vector<Table<NodeCoord, uint32_t>> handshake_links;

    for (uint32_t core_idx = 0; core_idx < num_cores; ++core_idx) {
        const auto& connection = connections[core_idx];
        const auto sender_node = sender_fabric_node_id(connection);
        const auto link_indices =
            tt::tt_fabric::get_forwarding_link_indices(*mesh_device, receiver_fabric_node_id, sender_node);
        TT_FATAL(!link_indices.empty(), "No fabric links from {} to {}", receiver_fabric_node_id, sender_node);

        const size_t sender_idx = std::ranges::find(sender_nodes, sender_node) - sender_nodes.begin();
        if (sender_idx == sender_nodes.size()) {
            sender_nodes.push_back(sender_node);
            handshake_links.emplace_back();
        }
        handshake_links[sender_idx].emplace(
            connection.receiver_core.core_coord, link_indices[core_idx % link_indices.size()]);
    }

    for (size_t i = 0; i < sender_nodes.size(); ++i) {
        const KernelSpecName kernel_name{fmt::format("handshake_{}", i)};
        const FabricConnectionsSpecName route{fmt::format("to_sender_{}", i)};
        std::vector<CoreRange> receiver_cores;
        for (const auto& [core, _] : handshake_links[i]) {
            receiver_cores.emplace_back(core);
        }

        KernelSpec& kernel = spec.kernels.emplace_back(handshake);
        kernel.unique_id = kernel_name;
        kernel.advanced_options.mesh_socket_bindings.push_back(
            {.mesh_socket_parameter_name = SOCKET, .accessor_name = "from_sender"});
        kernel.advanced_options.fabric_connection_bindings.push_back(
            {.fabric_connections_spec_name = route, .accessor_name = "to_sender"});
        spec.work_units.push_back(WorkUnitSpec{
            .name = fmt::format("receiver_{}", i),
            .kernels = {kernel_name},
            .target_nodes = CoreRangeSet(receiver_cores),
        });
        spec.advanced_options.fabric_connections.push_back({
            .unique_id = route,
            .targets = ttnn::operations::ccl::common::get_fabric_targets(
                *mesh_device, receiver_fabric_node_id, {sender_nodes[i]}),
            .links = std::move(handshake_links[i]),
        });
    }

    return {
        .range = ttnn::MeshCoordinateRange(coord),
        .spec = std::move(spec),
        .run_params = rebind_run_args(mesh_socket, output_tensor),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts RecvDirectAsyncProgramFactory::create_mesh_workload_artifacts(
    const RecvDirectAsyncParams& operation_attributes,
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

tt::tt_metal::ProgramRunArgs RecvDirectAsyncProgramFactory::override_runtime_arguments(
    const RecvDirectAsyncParams& operation_attributes,
    const Tensor& tensor_args,
    std::vector<Tensor>& /*tensor_return_value*/,
    const ttnn::MeshCoordinateRange& /*range*/) {
    return CMAKE_UNIQUE_NAMESPACE::rebind_run_args(operation_attributes.mesh_socket, tensor_args);
}

}  // namespace ttnn::experimental::prim
