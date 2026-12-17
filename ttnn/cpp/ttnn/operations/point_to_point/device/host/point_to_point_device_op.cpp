// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
#include <tt_stl/assert.hpp>
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include "ttnn/global_semaphore.hpp"

#include "point_to_point_device_op.hpp"

using namespace tt::tt_metal;
namespace ttnn::operations::point_to_point {

namespace detail {

bool output_aliases_input(const Tensor& input_tensor, const std::optional<ttnn::Tensor>& optional_output_tensor) {
    return optional_output_tensor.has_value() && input_tensor.storage_type() == StorageType::DEVICE &&
           optional_output_tensor->storage_type() == StorageType::DEVICE &&
           optional_output_tensor->buffer() == input_tensor.buffer();
}

void validate_intermediate_no_aliasing(
    const Tensor& input_tensor,
    const std::optional<ttnn::Tensor>& optional_output_tensor,
    const std::optional<ttnn::Tensor>& optional_intermediate_tensor) {
    if (!optional_intermediate_tensor.has_value()) {
        return;
    }
    const auto& intermediate_tensor = optional_intermediate_tensor.value();
    if (intermediate_tensor.storage_type() == StorageType::DEVICE &&
        input_tensor.storage_type() == StorageType::DEVICE) {
        TT_FATAL(
            intermediate_tensor.buffer() != input_tensor.buffer(),
            "Intermediate tensor must not alias input tensor buffer");
    }
    if (optional_output_tensor.has_value() && intermediate_tensor.storage_type() == StorageType::DEVICE &&
        optional_output_tensor->storage_type() == StorageType::DEVICE) {
        TT_FATAL(
            intermediate_tensor.buffer() != optional_output_tensor->buffer(),
            "Intermediate tensor must not alias output tensor buffer");
    }
}

AlignedPacketDims compute_aligned_packet_dims(
    const DataType& dtype, const uint32_t page_size_bytes, const uint32_t num_pages, const uint32_t alignment) {
    // Cap at the payload size; the header is sent separately.
    const uint32_t fabric_max_packet_size_bytes = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes();

    const uint32_t max_packet_size_bytes =
        dtype == DataType::BFLOAT16 ? std::bit_floor(fabric_max_packet_size_bytes) : fabric_max_packet_size_bytes;

    const uint32_t aligned_page_size_bytes = tt::round_up(page_size_bytes, alignment);

    uint32_t num_page_segments, max_num_pages_per_packet, packet_size_bytes, total_packets;
    if (aligned_page_size_bytes <= max_packet_size_bytes) {
        num_page_segments = 1;
        max_num_pages_per_packet = std::min(max_packet_size_bytes / aligned_page_size_bytes, num_pages);
        packet_size_bytes = aligned_page_size_bytes * max_num_pages_per_packet;
        total_packets = tt::div_up(num_pages, max_num_pages_per_packet);
    } else {
        max_num_pages_per_packet = 1;
        num_page_segments = tt::div_up(aligned_page_size_bytes, max_packet_size_bytes);
        packet_size_bytes = max_packet_size_bytes;
        total_packets = num_page_segments * num_pages;
    }

    return {packet_size_bytes, max_num_pages_per_packet, num_page_segments, total_packets};
}

auto fabric_1d_routing_vector(const MeshCoordinate& sender_coord, const MeshCoordinate& receiver_coord) {
    // transmit along row
    if (sender_coord[0] == receiver_coord[0]) {
        constexpr auto dim = 1;
        const int hops = receiver_coord[dim] - sender_coord[dim];
        bool is_fwd = (hops > 0);

        return std::make_tuple(std::abs(hops), is_fwd, dim);
    }
    // transmit along col
    if (sender_coord[1] == receiver_coord[1]) {
        constexpr auto dim = 0;
        const int hops = receiver_coord[dim] - sender_coord[dim];
        bool is_fwd = (hops > 0);

        return std::make_tuple(std::abs(hops), is_fwd, dim);
    }
    TT_THROW("Routing coordinates {} and {} invalid for 1D fabric", sender_coord, receiver_coord);
    return std::make_tuple(0, false, 0);
}

Fabric1DRoute fabric_1d_routing(
    const MeshDevice* mesh_device,
    const MeshCoordinate& sender_coord,
    const MeshCoordinate& receiver_coord,
    const ::ttnn::ccl::Topology topology) {
    const auto& mesh_shape = mesh_device->get_view().shape();

    // sign indicates direction, however fabrics' forward/backward concept is reversed
    const auto [line_hops, line_is_forward, dim] = fabric_1d_routing_vector(sender_coord, receiver_coord);

    TT_FATAL(line_hops != 0, "Should not be send/receiving to the same device");

    auto get_neighbor_id = [&sender_coord, &mesh_device, &mesh_shape, dim](
                               bool is_forward, MeshCoordinate::BoundaryMode boundary_mode) {
        const auto neighbor_coord = sender_coord.get_neighbor(mesh_shape, (is_forward ? 1 : -1), dim, boundary_mode);

        TT_FATAL(neighbor_coord.has_value(), "Can't find neighbor for {}", sender_coord);
        return mesh_device->get_fabric_node_id(*neighbor_coord);
    };

    if (topology == ::ttnn::ccl::Topology::Ring) {
        int ring_hops = line_hops + ((line_hops < 0 ? -1 : 1) * mesh_shape[dim]);

        if (std::abs(ring_hops) < std::abs(line_hops)) {
            bool ring_is_forward = (ring_hops > 0);

            const auto next_fabric_id = get_neighbor_id(ring_is_forward, MeshCoordinate::BoundaryMode::WRAP);
            return {std::abs(ring_hops), !ring_is_forward, next_fabric_id};
        }
    }
    const auto next_fabric_id = get_neighbor_id(line_is_forward, MeshCoordinate::BoundaryMode::NONE);
    return {line_hops, !line_is_forward, next_fabric_id};
}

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
}  // namespace detail

void PointToPointOp::validate(const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    TT_FATAL(!input_tensor.is_sharded(), "Point to point does not yet support sharded configs");

    auto* mesh_device = input_tensor.device();

    // Same-device (send_coord == receive_coord) is allowed: it degenerates to a local
    // on-device copy of the shard into the output tensor — no fabric hop — handled by
    // the same-device branch in SendReceive::create_workload_descriptor.

    TT_FATAL(
        mesh_device->get_view().contains(operation_attributes.send_coord),
        "Mesh device must contain sender coordinate device");
    TT_FATAL(
        mesh_device->get_view().contains(operation_attributes.receive_coord),
        "Mesh device must contain receiver coordinate device");

    const auto& optional_output_tensor = tensor_args.optional_output_tensor;
    if (optional_output_tensor.has_value()) {
        const auto output_spec = compute_output_specs(operation_attributes, tensor_args).at(1);
        const auto& output_tensor = optional_output_tensor.value();

        TT_FATAL(output_tensor.layout() == input_tensor.layout(), "Output tensor must have same layout as input");

        TT_FATAL(
            output_spec == output_tensor.tensor_spec(),
            "Optional sparse output token tensor spec {} does not match computed output spec {}",
            output_tensor.tensor_spec(),
            output_spec);

        TT_FATAL(
            output_tensor.device() == mesh_device,
            "Output tensor must be allocated on same mesh device as input tensor");
    }

    const auto& optional_intermediate_tensor = tensor_args.optional_intermediate_tensor;
    if (optional_intermediate_tensor.has_value() &&
        operation_attributes.send_coord != operation_attributes.receive_coord) {
        const auto intermediate_spec = compute_output_specs(operation_attributes, tensor_args).at(0);
        TT_FATAL(
            optional_intermediate_tensor->tensor_spec() == intermediate_spec,
            "Intermediate tensor spec {} does not match computed intermediate spec {}",
            optional_intermediate_tensor->tensor_spec(),
            intermediate_spec);
    }

    detail::validate_intermediate_no_aliasing(input_tensor, optional_output_tensor, optional_intermediate_tensor);

    const uint32_t l1_alignment =
        tt::tt_metal::experimental::get_device_properties(*mesh_device).node_local_mem_alignment();
    const uint32_t input_page_size_bytes = input_tensor.tensor_spec().compute_page_size_bytes();

    TT_FATAL(
        input_page_size_bytes % l1_alignment == 0 || input_page_size_bytes == l1_alignment,
        "Tensor page size must be 16 byte aligned");
};

PointToPointOp::spec_return_value_t PointToPointOp::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    // !Maybe todo. Support output with different config/layout than input

    const auto& input_tensor = tensor_args.input_tensor;

    const auto final_output_spec = input_tensor.tensor_spec();

    // Same-device transfer is a local copy with no fabric packetization, so the
    // intermediate tensor is unused. Return a minimal 1-tile placeholder for it (rather
    // than a full input-sized, mesh-wide allocation) and skip compute_aligned_packet_dims —
    // its fabric query (get_tt_fabric_max_payload_size_bytes) requires an initialized
    // fabric context, which a purely local transfer must not depend on.
    if (operation_attributes.send_coord == operation_attributes.receive_coord) {
        const tt::tt_metal::TensorSpec placeholder_intermediate_spec(Shape{1, 1}, final_output_spec.tensor_layout());
        return {placeholder_intermediate_spec, final_output_spec};
    }

    const uint32_t input_num_pages = data_movement::get_num_pages(tensor_args.input_tensor);

    const auto [packet_size_bytes, num_pages_per_packet, num_page_segments, total_packets] =
        detail::compute_aligned_packet_dims(
            input_tensor.dtype(),
            final_output_spec.compute_page_size_bytes(),
            input_num_pages,
            tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).node_local_mem_alignment());

    // The intermediate holds raw packet bytes: one ROW_MAJOR page per packet, whatever the input layout or dtype
    // (including block-float formats, which have no per-element size).
    const Shape intermediate_shape{total_packets, packet_size_bytes};

    const tt::tt_metal::TensorSpec intermediate_spec(
        intermediate_shape,
        tt::tt_metal::TensorLayout(
            DataType::UINT8, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), final_output_spec.memory_config()));

    return {intermediate_spec, final_output_spec};
}

PointToPointOp::tensor_return_value_t PointToPointOp::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto output_specs = compute_output_specs(operation_attributes, tensor_args);

    auto* mesh_device = tensor_args.input_tensor.device();

    const auto intermediate_output_tensor =
        tensor_args.optional_intermediate_tensor.value_or(create_device_tensor(output_specs.at(0), mesh_device));

    const auto final_output_tensor =
        tensor_args.optional_output_tensor.value_or(create_device_tensor(output_specs.at(1), mesh_device));

    return {intermediate_output_tensor, final_output_tensor};
}

ttnn::device_operation::MeshWorkloadArtifacts PointToPointOp::SendReceive::create_mesh_workload_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    // Same-device transfer (send_coord == receive_coord) is a purely local on-device
    // copy: no fabric hop, so no cross-device GlobalSemaphore and no mesh-wide
    // Synchronize are needed. Emit a single copy program on that coordinate and return,
    // leaving the cross-device path below untouched.
    if (operation_attributes.send_coord == operation_attributes.receive_coord) {
        const MeshCoordinate& coord = operation_attributes.send_coord;
        const auto& coords = tensor_coords.coords();
        TT_FATAL(
            std::find(coords.begin(), coords.end(), coord) != coords.end(),
            "Tensor not present on coordinate: {}",
            coord);

        ttnn::device_operation::MeshWorkloadArtifacts artifacts;
        auto local_copy = local_copy_program_factory(tensor_args, tensor_return_value);
        artifacts.programs.push_back({
            .range = tt::tt_metal::distributed::MeshCoordinateRange(coord),
            .spec = std::move(local_copy.spec),
            .run_params = std::move(local_copy.run_params),
        });
        return artifacts;
    }

    auto* mesh_device = tensor_args.input_tensor.device();

    // Allocate the shared GlobalSemaphore used by both endpoint programs and
    // run the cross-device Synchronize barrier ONCE per workload (cache miss).
    // The semaphore's device-side allocation must outlive every program that
    // references its absolute address — park it in MeshWorkloadArtifacts::global_semaphores
    // so the framework keeps it alive for the cached workload's lifetime.
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    auto sd_id = mesh_device->get_sub_device_ids().at(0);
    auto available_cores = mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sd_id);
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0));
    log_debug(tt::LogOp, "Semaphores allocated and waiting for all devices to be ready in p2p op");
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, {});
    log_debug(tt::LogOp, "Synchronize devices in p2p op done");
    // global_semaphores is complete: growing it would move its elements, so take the reference only now.
    const tt::tt_metal::GlobalSemaphore& semaphore = artifacts.global_semaphores.back();

    const auto& send_coord = operation_attributes.send_coord;
    const auto& receive_coord = operation_attributes.receive_coord;

    const auto& coords = tensor_coords.coords();
    for (const auto& c : {send_coord, receive_coord}) {
        auto it = std::find(coords.begin(), coords.end(), c);
        TT_FATAL(it != coords.end(), "Tensor not present on coordinate: {}", c);
    }

    // Only the sender and receiver coords participate.  The original
    // create_mesh_workload likewise added programs only for these two coords;
    // we keep that behaviour by emitting per-coord PerCoordProgram entries.
    auto send = send_program_factory(
        tensor_args, operation_attributes, send_coord, receive_coord, tensor_return_value, semaphore);
    artifacts.programs.push_back({
        .range = tt::tt_metal::distributed::MeshCoordinateRange(send_coord),
        .spec = std::move(send.spec),
        .run_params = std::move(send.run_params),
    });

    auto receive = receive_program_factory(operation_attributes, tensor_return_value, semaphore);
    artifacts.programs.push_back({
        .range = tt::tt_metal::distributed::MeshCoordinateRange(receive_coord),
        .spec = std::move(receive.spec),
        .run_params = std::move(receive.run_params),
    });

    return artifacts;
}

}  // namespace ttnn::operations::point_to_point

namespace ttnn::prim {
ttnn::operations::point_to_point::PointToPointOp::tensor_return_value_t point_to_point(
    const Tensor& input_tensor,
    const ::ttnn::ccl::Topology& topology,
    const MeshCoordinate& receiver_coord,
    const MeshCoordinate& sender_coord,
    const std::optional<ttnn::Tensor>& optional_output_tensor,
    const std::optional<ttnn::Tensor>& optional_intermediate_tensor) {
    using OperationType = ttnn::operations::point_to_point::PointToPointOp;
    namespace detail = ttnn::operations::point_to_point::detail;
    detail::validate_intermediate_no_aliasing(input_tensor, optional_output_tensor, optional_intermediate_tensor);
    const bool is_in_place = detail::output_aliases_input(input_tensor, optional_output_tensor);
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            receiver_coord, sender_coord, topology, input_tensor.tensor_spec(), is_in_place},
        OperationType::tensor_args_t{input_tensor, optional_output_tensor, optional_intermediate_tensor});
}
}  // namespace ttnn::prim
