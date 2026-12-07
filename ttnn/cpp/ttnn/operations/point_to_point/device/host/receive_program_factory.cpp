// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include "point_to_point_device_op.hpp"

namespace ttnn::operations::point_to_point {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

const tt::tt_metal::KernelSpecName RECEIVE_READER{"receive_reader"};
const tt::tt_metal::KernelSpecName RECEIVE_WRITER{"receive_writer"};

const tt::tt_metal::DFBSpecName RECEIVE_PACKET_HEADER{"receive_packet_header"};
const tt::tt_metal::DFBSpecName RECEIVE_PACKET{"receive_packet"};
const tt::tt_metal::DFBSpecName RECEIVE_PAGES{"receive_pages"};

const tt::tt_metal::TensorParamName RECEIVE_INTERMEDIATE{"intermediate"};
const tt::tt_metal::TensorParamName RECEIVE_OUTPUT{"output"};

const tt::tt_metal::GlobalSemaphoreParamName RECEIVE_HANDSHAKE{"handshake"};

// Same resolution as legacy append_fabric_connection_rt_args (tt_metal/fabric/fabric.cpp): on a 1D fabric, the first
// direction, in the order N, S, E, W, Z, in which the peer is an immediate neighbour.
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
    TT_THROW("Could not find any forwarding direction from {} to {}", self, peer);
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::ProgramArtifacts receive_program_factory(
    const PointToPointOp::operation_attributes_t& operation_attributes,
    PointToPointOp::tensor_return_value_t& output_tensors,
    const tt::tt_metal::GlobalSemaphore& semaphore) {
    using namespace tt::tt_metal;
    using namespace CMAKE_UNIQUE_NAMESPACE;

    auto* mesh_device = dynamic_cast<MeshDevice*>(output_tensors.at(0).device());

    const auto& send_coord = operation_attributes.send_coord;
    const auto& receive_coord = operation_attributes.receive_coord;
    const auto& intermediate_tensor = output_tensors.at(0);
    const auto& output_tensor = output_tensors.at(1);
    const MeshTensor& intermediate_mesh_tensor = intermediate_tensor.mesh_tensor();
    const MeshTensor& output_mesh_tensor = output_tensor.mesh_tensor();

    // basic accounting
    const uint32_t output_num_pages = data_movement::get_num_pages(output_tensor);
    const uint32_t output_page_size_bytes = output_tensor.tensor_spec().compute_page_size_bytes();
    const uint32_t l1_alignment =
        tt::tt_metal::experimental::get_device_properties(*mesh_device).node_local_mem_alignment();

    // figure out packets
    const auto [packet_size_bytes, num_pages_per_packet, num_page_segments, total_packets] =
        detail::compute_aligned_packet_dims(
            output_tensor.dtype(), output_page_size_bytes, output_num_pages, l1_alignment);
    // distribute work
    const CoreCoord use_cores = {1, 1};

    const auto
        [num_cores, all_cores, core_group_1, core_group_2, num_packets_per_core_group_1, num_packets_per_core_group_2] =
            tt::tt_metal::split_work_to_cores(use_cores, total_packets);

    // program!
    ProgramSpec spec{.name = "point_to_point_receive"};
    ProgramRunArgs run_args;

    tt::DataFormat output_dataformat = tt::tt_metal::datatype_to_dataformat_converter(output_tensor.dtype());

    // DFB for packet headers
    constexpr auto buffering_factor = 2;  // this is in other fabric kernels
    constexpr auto num_packet_headers_storable = 2;
    const auto packet_header_size_bytes = tt::tt_fabric::get_tt_fabric_packet_header_size_bytes();
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = RECEIVE_PACKET_HEADER,
        .entry_size = static_cast<uint32_t>(packet_header_size_bytes),
        .num_entries = num_packet_headers_storable * buffering_factor,
        .data_format_metadata = tt::DataFormat::RawUInt32,
    });

    // Scratch DFB for loading up pages that are collected into packets
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = RECEIVE_PACKET,
        .entry_size = packet_size_bytes,
        .num_entries = 1,
        .data_format_metadata = output_dataformat,
    });

    // DFB for sender reader->writer kernels
    // DRAM transfers need the L1 side aligned like the DRAM side, so a DFB slot is padded to the larger alignment.
    const uint32_t dram_alignment = tt::tt_metal::experimental::get_device_properties(*mesh_device).dram_alignment();
    const uint32_t dfb_slot_alignment = std::max(l1_alignment, dram_alignment);
    const uint32_t dfb_page_size_bytes = tt::round_up(output_page_size_bytes, dfb_slot_alignment);
    const uint32_t dfb_num_pages = 3 * num_pages_per_packet;
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = RECEIVE_PAGES,
        .entry_size = dfb_page_size_bytes,
        .num_entries = dfb_num_pages,
        .data_format_metadata = output_dataformat,
    });

    spec.tensor_parameters.push_back(TensorParameter{
        .unique_id = RECEIVE_INTERMEDIATE,
        .spec = intermediate_mesh_tensor.tensor_spec(),
    });
    spec.tensor_parameters.push_back(TensorParameter{
        .unique_id = RECEIVE_OUTPUT,
        .spec = output_mesh_tensor.tensor_spec(),
    });
    run_args.tensor_args.emplace(RECEIVE_INTERMEDIATE, intermediate_mesh_tensor);
    run_args.tensor_args.emplace(RECEIVE_OUTPUT, output_mesh_tensor);

    // The GlobalSemaphore the sender raises once the whole payload is in the intermediate buffer.
    spec.global_semaphore_parameters.push_back(GlobalSemaphoreParameter{.unique_id = RECEIVE_HANDSHAKE});
    run_args.global_semaphore_args.emplace(RECEIVE_HANDSHAKE, std::cref(semaphore));

    const auto& topology = operation_attributes.topology;
    const auto this_fabric_id = mesh_device->get_fabric_node_id(receive_coord);
    const auto [num_hops, sender_is_forward, next_fabric_id] =
        detail::fabric_1d_routing(mesh_device, receive_coord, send_coord, topology);

    KernelSpec reader{
        .unique_id = RECEIVE_READER,
        .source = "ttnn/cpp/ttnn/operations/point_to_point/device/kernels/dataflow/reader_receive_metal2.cpp",
        .dfb_bindings =
            {
                // The packet header and packet scratch buffers are touched only by this kernel, which both fills
                // and reads them: one kernel bound as both endpoints.
                DFBBinding{
                    .dfb_spec_name = RECEIVE_PACKET_HEADER,
                    .accessor_name = "packet_header",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = RECEIVE_PACKET_HEADER,
                    .accessor_name = "packet_header",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = RECEIVE_PACKET,
                    .accessor_name = "packet",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = RECEIVE_PACKET,
                    .accessor_name = "packet",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = RECEIVE_PAGES,
                    .accessor_name = "receiver",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = RECEIVE_INTERMEDIATE,
                    .accessor_name = "intermediate",
                },
            },
        .global_semaphore_bindings =
            {
                GlobalSemaphoreBinding{
                    .global_semaphore_parameter_name = RECEIVE_HANDSHAKE,
                    .accessor_name = "sender_semaphore",
                },
            },
        .compile_time_args = {{"alignment", l1_alignment}},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"page_idx_start",
                  "page_idx_end",
                  "max_pages_per_packet",
                  "packet_size_bytes",
                  "page_size_bytes",
                  "page_segments",
                  "sender_num_hops",
                  "sender_is_forward"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    // And the writer
    KernelSpec writer{
        .unique_id = RECEIVE_WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/point_to_point/device/kernels/dataflow/"
            "writer_unary_interleaved_start_id_gen_metal2.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = RECEIVE_PAGES,
                    .accessor_name = "out",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = RECEIVE_OUTPUT,
                    .accessor_name = "dst",
                },
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    constexpr auto link_idx = 0;  // for single link implementation

    // The reader opens one fabric connection, toward the sender: forward or backward.
    Table<NodeCoord, uint32_t> fabric_links;

    KernelRunArgs reader_run_args{.kernel = RECEIVE_READER};
    KernelRunArgs writer_run_args{.kernel = RECEIVE_WRITER};

    uint32_t page_idx_start = 0, page_idx_end = 0;
    for (auto c : corerange_to_cores(all_cores, std::nullopt)) {
        uint32_t increment = 0;
        if (core_group_1.contains(c)) {
            increment = num_packets_per_core_group_1 * num_pages_per_packet;
        } else if (core_group_2.contains(c)) {
            increment = num_packets_per_core_group_2 * num_pages_per_packet;
        } else {
            continue;
        }
        increment = std::min(increment, output_num_pages - page_idx_start);
        page_idx_end += increment;

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            c,
            {
                {"page_idx_start", page_idx_start},
                {"page_idx_end", page_idx_end},
                {"max_pages_per_packet", num_pages_per_packet},
                {"packet_size_bytes", packet_size_bytes},
                {"page_size_bytes", output_page_size_bytes},
                {"page_segments", num_page_segments},
                {"sender_num_hops", num_hops},
                {"sender_is_forward", sender_is_forward},
            });

        fabric_links.emplace(c, link_idx);

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            c,
            {
                {"num_tiles", increment},
                {"start_id", page_idx_start},
            });

        page_idx_start += increment;
    }

    const char* fabric_side = sender_is_forward ? "forward" : "backward";
    spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
        .unique_id = tt::tt_metal::experimental::FabricConnectionsSpecName{fabric_side},
        .targets = fabric_target(*mesh_device, this_fabric_id, next_fabric_id),
        .links = std::move(fabric_links),
    });
    reader.advanced_options.fabric_connection_bindings.push_back(tt::tt_metal::experimental::FabricConnectionBinding{
        .fabric_connections_spec_name = tt::tt_metal::experimental::FabricConnectionsSpecName{fabric_side},
        .accessor_name = fabric_side,
    });

    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(writer));
    spec.work_units.push_back(WorkUnitSpec{
        .name = "receive",
        .kernels = {RECEIVE_READER, RECEIVE_WRITER},
        .target_nodes = all_cores,
    });

    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}
}  // namespace ttnn::operations::point_to_point
