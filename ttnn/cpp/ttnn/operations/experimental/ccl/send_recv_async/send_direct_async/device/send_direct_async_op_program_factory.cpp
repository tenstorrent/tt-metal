// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "send_direct_async_op_program_factory.hpp"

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

const TensorParamName INPUT{"input"};
const MeshSocketParamName SOCKET{"socket"};

// The run args that change between two calls with the same program hash.
tt::tt_metal::ProgramRunArgs rebind_run_args(const MeshSocket& mesh_socket, const Tensor& input_tensor) {
    tt::tt_metal::ProgramRunArgs run_args;
    run_args.tensor_args.emplace(INPUT, input_tensor.mesh_tensor());
    run_args.advanced_options.mesh_socket_args.emplace(SOCKET, std::cref(mesh_socket));
    return run_args;
}

// `connections` are the socket connections whose sender core is on the device at `coord`, in socket order.
ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_at(
    const MeshSocket& mesh_socket,
    const Tensor& input_tensor,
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
    using tt::tt_metal::ScratchpadBinding;
    using tt::tt_metal::ScratchpadSpec;
    using tt::tt_metal::ScratchpadSpecName;
    using tt::tt_metal::Table;
    using tt::tt_metal::TensorBinding;
    using tt::tt_metal::TensorParameter;
    using tt::tt_metal::WorkUnitSpec;
    using tt::tt_metal::distributed::SocketEndpoint;
    using tt::tt_metal::experimental::FabricConnectionsSpecName;

    const KernelSpecName READER{"reader"};
    const DFBSpecName DATA{"data"};
    const ScratchpadSpecName HANDSHAKE{"handshake"};

    auto* mesh_device = input_tensor.device();
    auto* target_device = tt::tt_metal::internal::get_device(*mesh_device, coord);
    const auto& socket_mem_config = mesh_socket.get_config().socket_mem_config;
    const auto& input_mesh_buffer = input_tensor.mesh_buffer();

    const auto sender_fabric_node_id = mesh_device->get_fabric_node_id(coord);
    const auto receiver_fabric_node_id = [&](const SocketConnection& connection) {
        return mesh_socket.get_fabric_node_id(SocketEndpoint::RECEIVER, connection.receiver_core.device_coord);
    };

    const uint32_t num_cores = connections.size();
    const uint32_t num_available_links =
        tt::tt_fabric::get_forwarding_link_indices(
            *mesh_device, receiver_fabric_node_id(connections.front()), sender_fabric_node_id)
            .size();
    TT_FATAL(
        num_cores <= num_available_links,
        "Cannot create {} receiver-sender pairs with only {} available fabric links between devices. "
        "Reduce the number of cores per device.",
        num_cores,
        num_available_links);

    const uint32_t max_alignment = std::max<uint32_t>(
        target_device->allocator()->get_alignment(socket_mem_config.socket_storage_type),
        input_mesh_buffer.alignment());
    const uint32_t input_page_size = input_mesh_buffer.aligned_page_size();
    const uint32_t socket_aligned_page_size = tt::align(input_page_size, max_alignment);
    const uint32_t total_num_pages = input_mesh_buffer.num_pages();

    const uint32_t pages_per_core = total_num_pages / num_cores;
    const uint32_t remainder_pages = total_num_pages % num_cores;

    const uint32_t fabric_max_payload_size =
        tt::round_down(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes(), max_alignment);
    const uint32_t num_pages_per_packet = fabric_max_payload_size / socket_aligned_page_size;

    // Small pages (num_pages_per_packet > 0): pack multiple whole pages into one fabric packet.
    // Large pages (num_pages_per_packet == 0): split a single page across multiple fabric packets.
    uint32_t num_whole_packets_per_page = 0, partial_packet_size = 0;
    if (num_pages_per_packet == 0) {
        num_whole_packets_per_page = input_page_size / fabric_max_payload_size;
        partial_packet_size = input_page_size % fabric_max_payload_size;
    }

    // Bank-contiguous packing: in an interleaved tensor, pages whose indices differ by num_banks sit
    // in the same bank at consecutive slots, so they are contiguous in memory and can be gathered by
    // one read and forwarded in one fabric packet. With one page per packet nothing is gathered; the
    // gain is one read barrier per num_banks pages instead of one per page. Restricted to DRAM so the
    // super-block entry stays small (~12 banks); L1-interleaved has one bank per core and would need an
    // impractical entry.
    const auto* input_buffer = input_tensor.buffer();
    const uint32_t num_banks = input_buffer->allocator()->get_num_banks(input_buffer->buffer_type());
    const bool enable_bank_packing =
        input_tensor.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED &&
        input_buffer->buffer_type() == tt::tt_metal::BufferType::DRAM && num_pages_per_packet > 0 && num_banks > 1;

    // With bank packing, a data entry holds one super-block: num_banks regions of num_pages_per_packet pages, at
    // input_page_size stride and contiguous within a bank.
    const uint32_t data_entry_size =
        enable_bank_packing ? num_banks * num_pages_per_packet * input_page_size : fabric_max_payload_size;

    const uint32_t handshake_page_size = ttnn::send_recv_utils::handshake_page_size(max_alignment);

    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/send_recv_async/send_direct_async/device/kernels/"
            "sender_direct_reader.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = DATA, .accessor_name = "data", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args =
            {{"input_page_size", input_page_size},
             {"socket_page_size", socket_aligned_page_size},
             {"num_pages_per_packet", num_pages_per_packet},
             {"num_whole_packets_per_page", num_whole_packets_per_page},
             {"partial_packet_size", partial_packet_size},
             {"whole_packet_size", fabric_max_payload_size},
             {"num_banks", num_banks},
             {"enable_bank_packing", static_cast<uint32_t>(enable_bank_packing)}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"num_pages", "page_start_offset", "num_whole_packets", "num_pages_remainder"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    // The writer binds the input tensor for its layout only: the receiver's output tensor has the same one.
    const KernelSpec writer{
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/send_recv_async/send_direct_async/device/kernels/"
            "sender_direct_writer.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = DATA, .accessor_name = "data", .endpoint_type = DFBEndpointType::CONSUMER}},
        .scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = HANDSHAKE, .accessor_name = "handshake"}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args =
            {{"handshake_page_size", handshake_page_size},
             {"output_page_size", input_page_size},
             {"socket_page_size", socket_aligned_page_size},
             {"num_pages_per_packet", num_pages_per_packet},
             {"num_whole_packets_per_page", num_whole_packets_per_page},
             {"partial_packet_size", partial_packet_size},
             {"whole_packet_size", fabric_max_payload_size},
             {"num_banks", num_banks},
             {"enable_bank_packing", static_cast<uint32_t>(enable_bank_packing)}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"num_pages", "page_start_offset", "num_whole_packets", "num_pages_remainder"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    tt::tt_metal::ProgramSpec spec{
        .name = "send_direct_async",
        .kernels = {std::move(reader)},
        .dataflow_buffers = {DataflowBufferSpec{
            .unique_id = DATA,
            .entry_size = data_entry_size,
            .num_entries = 2,
            .data_format_metadata = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype()),
        }},
        // Page 0 is where the receiver writes its output address back, page 1 stages the page that advertises page 0.
        .scratchpads = {ScratchpadSpec{.unique_id = HANDSHAKE, .size_per_node = 2 * handshake_page_size}},
        .tensor_parameters = {TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()}},
    };
    spec.advanced_options.mesh_socket_parameters.push_back({.unique_id = SOCKET});
    auto run_args = rebind_run_args(mesh_socket, input_tensor);

    // A fabric connection binding has one target for all the nodes of its kernel, so the cores that send to one device
    // share a writer: writer i sends to receiver_nodes[i].
    std::vector<tt::tt_fabric::FabricNodeId> receiver_nodes;
    std::vector<KernelRunArgs> writer_run_args;
    std::vector<Table<NodeCoord, uint32_t>> writer_links;

    KernelRunArgs reader_run_args{.kernel = READER};
    uint32_t page_start_offset = 0;
    for (uint32_t core_idx = 0; core_idx < num_cores; ++core_idx) {
        const auto& connection = connections[core_idx];
        const auto& sender_core = connection.sender_core.core_coord;
        const uint32_t pages_for_this_core = pages_per_core + (core_idx < remainder_pages ? 1 : 0);

        uint32_t num_whole_packets = 0, num_pages_remainder = 0;
        if (num_pages_per_packet > 0) {
            num_whole_packets = pages_for_this_core / num_pages_per_packet;
            num_pages_remainder = pages_for_this_core % num_pages_per_packet;
        }

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            sender_core,
            {{"num_pages", pages_for_this_core},
             {"page_start_offset", page_start_offset},
             {"num_whole_packets", num_whole_packets},
             {"num_pages_remainder", num_pages_remainder}});

        const auto receiver_node = receiver_fabric_node_id(connection);
        const auto link_indices =
            tt::tt_fabric::get_forwarding_link_indices(*mesh_device, sender_fabric_node_id, receiver_node);
        TT_FATAL(!link_indices.empty(), "No fabric links from {} to {}", sender_fabric_node_id, receiver_node);

        const size_t writer_idx = std::ranges::find(receiver_nodes, receiver_node) - receiver_nodes.begin();
        if (writer_idx == receiver_nodes.size()) {
            receiver_nodes.push_back(receiver_node);
            writer_run_args.push_back({.kernel = KernelSpecName{fmt::format("writer_{}", writer_idx)}});
            writer_links.emplace_back();
        }
        writer_links[writer_idx].emplace(sender_core, link_indices[core_idx % link_indices.size()]);
        AddRuntimeArgsForNode(
            writer_run_args[writer_idx].runtime_arg_values,
            sender_core,
            {{"num_pages", pages_for_this_core},
             {"page_start_offset", page_start_offset},
             {"num_whole_packets", num_whole_packets},
             {"num_pages_remainder", num_pages_remainder}});

        page_start_offset += pages_for_this_core;
    }

    run_args.kernel_run_args.push_back(std::move(reader_run_args));

    for (size_t i = 0; i < receiver_nodes.size(); ++i) {
        const auto& writer_name = writer_run_args[i].kernel;
        const FabricConnectionsSpecName route{fmt::format("to_receiver_{}", i)};
        std::vector<CoreRange> writer_cores;
        for (const auto& [core, _] : writer_links[i]) {
            writer_cores.emplace_back(core);
        }

        KernelSpec& receiver_writer = spec.kernels.emplace_back(writer);
        receiver_writer.unique_id = writer_name;
        receiver_writer.advanced_options.mesh_socket_bindings.push_back(
            {.mesh_socket_parameter_name = SOCKET, .accessor_name = "to_receiver"});
        receiver_writer.advanced_options.fabric_connection_bindings.push_back(
            {.fabric_connections_spec_name = route, .accessor_name = "to_receiver"});
        spec.work_units.push_back(WorkUnitSpec{
            .name = fmt::format("sender_{}", i),
            .kernels = {READER, writer_name},
            .target_nodes = CoreRangeSet(writer_cores),
        });
        spec.advanced_options.fabric_connections.push_back({
            .unique_id = route,
            .targets = ttnn::operations::ccl::common::get_fabric_targets(
                *mesh_device, sender_fabric_node_id, {receiver_nodes[i]}),
            .links = std::move(writer_links[i]),
        });
        run_args.kernel_run_args.push_back(std::move(writer_run_args[i]));
    }

    return {
        .range = ttnn::MeshCoordinateRange(coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts SendDirectAsyncProgramFactory::create_mesh_workload_artifacts(
    const SendDirectAsyncParams& operation_attributes,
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

tt::tt_metal::ProgramRunArgs SendDirectAsyncProgramFactory::override_runtime_arguments(
    const SendDirectAsyncParams& operation_attributes,
    const Tensor& tensor_args,
    std::vector<Tensor>& /*tensor_return_value*/,
    const ttnn::MeshCoordinateRange& /*range*/) {
    return CMAKE_UNIQUE_NAMESPACE::rebind_run_args(operation_attributes.mesh_socket, tensor_args);
}

}  // namespace ttnn::experimental::prim
