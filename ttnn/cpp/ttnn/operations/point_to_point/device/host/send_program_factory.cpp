// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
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

const tt::tt_metal::KernelSpecName SEND_READER{"send_reader"};
const tt::tt_metal::KernelSpecName SEND_WRITER{"send_writer"};

const tt::tt_metal::DFBSpecName SEND_PAGES{"send_pages"};
const tt::tt_metal::DFBSpecName SEND_PACKET_HEADER{"send_packet_header"};
const tt::tt_metal::DFBSpecName SEND_PACKET{"send_packet"};

const tt::tt_metal::TensorParamName SEND_INPUT{"input"};
const tt::tt_metal::TensorParamName SEND_INTERMEDIATE{"intermediate"};

const tt::tt_metal::GlobalSemaphoreParamName SEND_HANDSHAKE{"handshake"};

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

ttnn::device_operation::ProgramArtifacts send_program_factory(
    const PointToPointOp::tensor_args_t& tensor_args,
    const PointToPointOp::operation_attributes_t& operation_attributes,
    const MeshCoordinate& send_coord,
    const MeshCoordinate& receive_coord,
    PointToPointOp::tensor_return_value_t& output_tensors,
    const tt::tt_metal::GlobalSemaphore& semaphore) {
    using namespace tt::tt_metal;
    using namespace CMAKE_UNIQUE_NAMESPACE;

    auto* mesh_device = dynamic_cast<MeshDevice*>(tensor_args.input_tensor.device());
    const auto& topology = operation_attributes.topology;
    const auto& input_tensor = tensor_args.input_tensor;
    const MeshTensor& input_mesh_tensor = input_tensor.mesh_tensor();
    const MeshTensor& intermediate_mesh_tensor = output_tensors.at(0).mesh_tensor();

    // basic accounting
    const uint32_t input_num_pages = data_movement::get_num_pages(input_tensor);
    const uint32_t input_page_size_bytes = input_tensor.tensor_spec().compute_page_size_bytes();
    const uint32_t l1_alignment =
        tt::tt_metal::experimental::get_device_properties(*mesh_device).node_local_mem_alignment();

    // figure out packets
    const auto [packet_size_bytes, num_pages_per_packet, num_page_segments, total_packets] =
        detail::compute_aligned_packet_dims(input_tensor.dtype(), input_page_size_bytes, input_num_pages, l1_alignment);

    // eventually add more cores for multi-link
    const CoreCoord use_cores = {1, 1};
    const auto
        [num_cores, all_cores, core_group_1, core_group_2, num_packets_per_core_group_1, num_packets_per_core_group_2] =
            tt::tt_metal::split_work_to_cores(use_cores, total_packets);

    // program!
    ProgramSpec spec{.name = "point_to_point_send"};
    ProgramRunArgs run_args;

    // DFB for sender reader->writer kernels
    constexpr auto dfb_num_pages = 2;
    // DRAM transfers need the L1 side aligned like the DRAM side, so a DFB slot is padded to the larger alignment.
    const uint32_t dram_alignment = tt::tt_metal::experimental::get_device_properties(*mesh_device).dram_alignment();
    const uint32_t dfb_slot_alignment = std::max(l1_alignment, dram_alignment);
    const uint32_t aligned_input_page_size_bytes = tt::round_up(input_page_size_bytes, dfb_slot_alignment);
    tt::DataFormat input_dataformat = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SEND_PAGES,
        .entry_size = aligned_input_page_size_bytes,
        .num_entries = dfb_num_pages,
        .data_format_metadata = input_dataformat,
    });

    // allocate space for packet headers for payload semaphore
    constexpr auto buffering_factor = 2;  // this is in other fabric kernels
    constexpr auto num_packet_headers_storable = 2;
    const auto packet_header_size_bytes = tt::tt_fabric::get_tt_fabric_packet_header_size_bytes();
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SEND_PACKET_HEADER,
        .entry_size = static_cast<uint32_t>(packet_header_size_bytes),
        .num_entries = num_packet_headers_storable * buffering_factor,
        .data_format_metadata = tt::DataFormat::RawUInt32,
    });

    // Scratch DFB for coalescing pages into packets
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SEND_PACKET,
        .entry_size = packet_size_bytes,
        .num_entries = 1,
        .data_format_metadata = input_dataformat,
    });

    spec.tensor_parameters.push_back(TensorParameter{
        .unique_id = SEND_INPUT,
        .spec = input_mesh_tensor.tensor_spec(),
    });
    spec.tensor_parameters.push_back(TensorParameter{
        .unique_id = SEND_INTERMEDIATE,
        .spec = intermediate_mesh_tensor.tensor_spec(),
    });
    run_args.tensor_args.emplace(SEND_INPUT, input_mesh_tensor);
    run_args.tensor_args.emplace(SEND_INTERMEDIATE, intermediate_mesh_tensor);

    // The GlobalSemaphore the receiver raises when it is ready for the payload.
    spec.global_semaphore_parameters.push_back(GlobalSemaphoreParameter{.unique_id = SEND_HANDSHAKE});
    run_args.global_semaphore_args.emplace(SEND_HANDSHAKE, std::cref(semaphore));

    // basic reader kernel set up
    KernelSpec reader{
        .unique_id = SEND_READER,
        .source =
            "ttnn/cpp/ttnn/operations/point_to_point/device/kernels/dataflow/"
            "reader_unary_interleaved_start_id_gen_metal2.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = SEND_PAGES,
                    .accessor_name = "in0",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = SEND_INPUT,
                    .accessor_name = "src",
                },
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles", "start_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    const auto this_fabric_id = mesh_device->get_fabric_node_id(send_coord);

    const auto [num_hops, dst_is_forward, next_fabric_id] =
        detail::fabric_1d_routing(mesh_device, send_coord, receive_coord, topology);

    KernelSpec writer{
        .unique_id = SEND_WRITER,
        .source = "ttnn/cpp/ttnn/operations/point_to_point/device/kernels/dataflow/writer_send_metal2.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = SEND_PAGES,
                    .accessor_name = "sender",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                // The packet header and packet scratch buffers are touched only by this kernel, which both fills
                // and reads them: one kernel bound as both endpoints.
                DFBBinding{
                    .dfb_spec_name = SEND_PACKET_HEADER,
                    .accessor_name = "packet_header",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = SEND_PACKET_HEADER,
                    .accessor_name = "packet_header",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = SEND_PACKET,
                    .accessor_name = "packet",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = SEND_PACKET,
                    .accessor_name = "packet",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = SEND_INTERMEDIATE,
                    .accessor_name = "intermediate",
                },
            },
        .global_semaphore_bindings =
            {
                GlobalSemaphoreBinding{
                    .global_semaphore_parameter_name = SEND_HANDSHAKE,
                    .accessor_name = "receive_semaphore",
                },
            },
        .compile_time_args = {{"alignment", l1_alignment}},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"page_idx_start",
                  "page_idx_end",
                  "dst_num_hops",
                  "page_size_bytes",
                  "payload_size_bytes",
                  "max_pages_per_packet",
                  "page_segments",
                  "dst_is_forward"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    constexpr auto link_idx = 0;  // for single link implementation

    // The writer opens one fabric connection, toward the receiver: forward or backward.
    Table<NodeCoord, uint32_t> fabric_links;

    KernelRunArgs reader_run_args{.kernel = SEND_READER};
    KernelRunArgs writer_run_args{.kernel = SEND_WRITER};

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
        increment = std::min(increment, input_num_pages - page_idx_start);
        page_idx_end += increment;

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            c,
            {
                {"num_tiles", increment},
                {"start_id", page_idx_start},
            });

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            c,
            {
                {"page_idx_start", page_idx_start},
                {"page_idx_end", page_idx_end},
                {"dst_num_hops", num_hops},
                {"page_size_bytes", input_page_size_bytes},
                {"payload_size_bytes", packet_size_bytes},
                {"max_pages_per_packet", num_pages_per_packet},
                {"page_segments", num_page_segments},
                {"dst_is_forward", dst_is_forward},
            });

        fabric_links.emplace(c, link_idx);

        page_idx_start += increment;
    }

    const char* fabric_side = dst_is_forward ? "forward" : "backward";
    spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
        .unique_id = tt::tt_metal::experimental::FabricConnectionsSpecName{fabric_side},
        .targets = fabric_target(*mesh_device, this_fabric_id, next_fabric_id),
        .links = std::move(fabric_links),
    });
    writer.advanced_options.fabric_connection_bindings.push_back(tt::tt_metal::experimental::FabricConnectionBinding{
        .fabric_connections_spec_name = tt::tt_metal::experimental::FabricConnectionsSpecName{fabric_side},
        .accessor_name = fabric_side,
    });

    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(writer));
    spec.work_units.push_back(WorkUnitSpec{
        .name = "send",
        .kernels = {SEND_READER, SEND_WRITER},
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
