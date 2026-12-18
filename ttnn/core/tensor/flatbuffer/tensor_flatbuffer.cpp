// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tensor/flatbuffer/tensor_flatbuffer.hpp"
#include "tensor/flatbuffer/tensor_spec_flatbuffer.hpp"

#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <tt-metalium/memory/buffer/distributed_host_buffer.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <flatbuffers/flatbuffers.h>

#include "ttnn/tensor/types.hpp"
#include "ttnn/tensor/tensor_spec.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/distributed/tensor_topology.hpp"
#include "ttnn/tensor/storage.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/tensor/topology_check.hpp"
#include "ttnn/config.hpp"

#include "mesh_shape_generated.h"
#include <tt-metalium/serialized_descriptors/mesh_coordinate_generated.h>
#include "tensor_generated.h"

#include <vector>
#include <cstdint>
#include <optional>
#include <unordered_map>

namespace ttnn {
namespace {

flatbuffers::Offset<tt::tt_metal::distributed::flatbuffer::MeshCoordinate> to_flatbuffer(
    const tt::tt_metal::distributed::MeshCoordinate& coord, flatbuffers::FlatBufferBuilder& builder) {
    auto values_vector = builder.CreateVector(std::vector<uint32_t>(coord.coords().begin(), coord.coords().end()));
    return tt::tt_metal::distributed::flatbuffer::CreateMeshCoordinate(builder, values_vector);
}

tt::tt_metal::distributed::MeshCoordinate from_flatbuffer(
    const tt::tt_metal::distributed::flatbuffer::MeshCoordinate* coord) {
    return tt::tt_metal::distributed::MeshCoordinate(
        std::vector<uint32_t>(coord->values()->begin(), coord->values()->end()));
}

flatbuffers::Offset<flatbuffer::MeshShape> to_flatbuffer(
    const tt::tt_metal::distributed::MeshShape& shape, flatbuffers::FlatBufferBuilder& builder) {
    auto dimensions_vector = builder.CreateVector(std::vector<uint32_t>(shape.cbegin(), shape.cend()));
    return flatbuffer::CreateMeshShape(builder, dimensions_vector);
}

tt::tt_metal::distributed::MeshShape from_flatbuffer(const flatbuffer::MeshShape* shape) {
    return tt::tt_metal::distributed::MeshShape(
        std::vector<uint32_t>(shape->dimensions()->begin(), shape->dimensions()->end()));
}

}  // namespace

tt::tt_metal::HostBuffer create_host_buffer_from_bytes(
    uint64_t size_bytes,
    const tt::tt_metal::TensorSpec& spec,
    ttsl::Span<std::byte> data,
    const tt::tt_metal::MemoryPin& memory_pin) {
    switch (spec.data_type()) {
        case tt::tt_metal::DataType::UINT32:
        case tt::tt_metal::DataType::BFLOAT8_B:
        case tt::tt_metal::DataType::BFLOAT4_B:
        case tt::tt_metal::DataType::MXFP8_E4M3:
        case tt::tt_metal::DataType::MXFP8_E5M2:
        case tt::tt_metal::DataType::MXFP6_E2M3:
        case tt::tt_metal::DataType::MXFP6_E3M2:
        case tt::tt_metal::DataType::MXFP4:
        case tt::tt_metal::DataType::MXINT8:
        case tt::tt_metal::DataType::MXINT4:
        case tt::tt_metal::DataType::MXINT2: {
            ttsl::Span<uint32_t> typed_span(reinterpret_cast<uint32_t*>(data.data()), size_bytes / sizeof(uint32_t));
            return tt::tt_metal::HostBuffer(typed_span, memory_pin);
        }
        case tt::tt_metal::DataType::INT32: {
            ttsl::Span<int32_t> typed_span(reinterpret_cast<int32_t*>(data.data()), size_bytes / sizeof(int32_t));
            return tt::tt_metal::HostBuffer(typed_span, memory_pin);
        }
        case tt::tt_metal::DataType::INT8: {
            ttsl::Span<int8_t> typed_span(reinterpret_cast<int8_t*>(data.data()), size_bytes / sizeof(int8_t));
            return tt::tt_metal::HostBuffer(typed_span, memory_pin);
        }
        case tt::tt_metal::DataType::FP8_E4M3:
            TT_THROW("Flatbuffer load for DataType::FP8_E4M3 is not supported during tensor deserialization.");
        case tt::tt_metal::DataType::UINT8: {
            ttsl::Span<uint8_t> typed_span(reinterpret_cast<uint8_t*>(data.data()), size_bytes / sizeof(uint8_t));
            return tt::tt_metal::HostBuffer(typed_span, memory_pin);
        }
        case tt::tt_metal::DataType::UINT16: {
            ttsl::Span<uint16_t> typed_span(reinterpret_cast<uint16_t*>(data.data()), size_bytes / sizeof(uint16_t));
            return tt::tt_metal::HostBuffer(typed_span, memory_pin);
        }
        case tt::tt_metal::DataType::FLOAT32: {
            ttsl::Span<float> typed_span(reinterpret_cast<float*>(data.data()), size_bytes / sizeof(float));
            return tt::tt_metal::HostBuffer(typed_span, memory_pin);
        }
        case tt::tt_metal::DataType::BFLOAT16: {
            ttsl::Span<bfloat16> typed_span(reinterpret_cast<bfloat16*>(data.data()), size_bytes / sizeof(bfloat16));
            return tt::tt_metal::HostBuffer(typed_span, memory_pin);
        }
        case tt::tt_metal::DataType::INVALID: TT_THROW("Unsupported DataType");
    }
    TT_THROW("Unreachable");
}

namespace {

flatbuffers::Offset<ttnn::flatbuffer::TensorTopology> to_flatbuffer(
    const tt::tt_metal::TensorTopology& topology, flatbuffers::FlatBufferBuilder& builder) {
    auto dist_shape_offset = to_flatbuffer(topology.distribution_shape(), builder);

    std::vector<flatbuffers::Offset<ttnn::flatbuffer::MeshMapperPlacement>> placement_offsets;
    placement_offsets.reserve(topology.placements().size());
    for (const auto& placement_variant : topology.placements()) {
        ttnn::flatbuffer::MeshMapperPlacementType type = ttnn::flatbuffer::MeshMapperPlacementType::Replicate;
        int32_t tensor_dim = -1;

        if (std::holds_alternative<tt::tt_metal::distributed::MeshMapperConfig::Replicate>(placement_variant)) {
            type = ttnn::flatbuffer::MeshMapperPlacementType::Replicate;
        } else {
            const auto& shard = std::get<tt::tt_metal::distributed::MeshMapperConfig::Shard>(placement_variant);
            type = ttnn::flatbuffer::MeshMapperPlacementType::Shard;
            tensor_dim = shard.dim;
        }

        placement_offsets.push_back(ttnn::flatbuffer::CreateMeshMapperPlacement(builder, type, tensor_dim));
    }
    auto placements_vec = builder.CreateVector(placement_offsets);

    std::vector<flatbuffers::Offset<tt::tt_metal::distributed::flatbuffer::MeshCoordinate>> coord_offsets;
    coord_offsets.reserve(topology.mesh_coords().size());
    for (const auto& coord : topology.mesh_coords()) {
        coord_offsets.push_back(to_flatbuffer(coord, builder));
    }
    auto mesh_coords_vec = builder.CreateVector(coord_offsets);

    return ttnn::flatbuffer::CreateTensorTopology(builder, dist_shape_offset, placements_vec, mesh_coords_vec);
}

tt::tt_metal::TensorTopology from_flatbuffer(const ttnn::flatbuffer::TensorTopology* fb_topology) {
    TT_FATAL(fb_topology != nullptr, "tt::tt_metal::TensorTopology flatbuffer pointer must not be null");

    const auto* fb_dist_shape = fb_topology->distribution_shape();
    TT_FATAL(fb_dist_shape != nullptr, "distribution_shape is required in tt::tt_metal::TensorTopology");
    auto dist_shape = from_flatbuffer(fb_dist_shape);

    ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement> placements;
    if (const auto* fb_placements = fb_topology->placements()) {
        placements.reserve(fb_placements->size());
        for (const auto* p : *fb_placements) {
            TT_FATAL(p != nullptr, "MeshMapperPlacement element must not be null");
            if (p->type() == ttnn::flatbuffer::MeshMapperPlacementType::Replicate) {
                placements.emplace_back(tt::tt_metal::distributed::MeshMapperConfig::Replicate{});
            } else if (p->type() == ttnn::flatbuffer::MeshMapperPlacementType::Shard) {
                placements.emplace_back(tt::tt_metal::distributed::MeshMapperConfig::Shard{.dim = p->tensor_dim()});
            } else {
                TT_THROW("Unknown MeshMapperPlacementType");
            }
        }
    }

    std::vector<tt::tt_metal::distributed::MeshCoordinate> mesh_coords;
    if (const auto* fb_coords = fb_topology->mesh_coords()) {
        mesh_coords.reserve(fb_coords->size());
        for (const auto* c : *fb_coords) {
            TT_FATAL(c != nullptr, "MeshCoordinate element must not be null");
            mesh_coords.push_back(from_flatbuffer(c));
        }
    }

    return tt::tt_metal::TensorTopology(dist_shape, placements, mesh_coords);
}

}  // namespace

flatbuffers::Offset<ttnn::flatbuffer::Tensor> to_flatbuffer(
    const Tensor& tensor,
    flatbuffers::FlatBufferBuilder& builder,
    std::vector<SerializedTensorBuffer>& buffers,
    bool verify_shards) {
    TT_FATAL(buffers.empty(), "Buffers vector must be empty");
    TT_FATAL(!is_device_tensor(tensor), "Device tensors are not supported in flatbuffer serialization");

    auto tensor_spec_offset = ttnn::to_flatbuffer(tensor.tensor_spec(), builder);

    const auto& host_storage = tensor.host_storage();
    const auto& distributed_buffer = host_storage.buffer();
    const auto& topology = tensor.tensor_topology();

    // The topology is a label, and the file trusts it: shards it calls replicas of each other are written once and
    // every record in the group points at that one copy. The label is checked against the shards first, so a wrong
    // Replicate cannot drop a shard silently (see verify_shards_match_topology), unless the caller has checked it.
    if (verify_shards) {
        verify_shards_match_topology(tensor, ttnn::CONFIG.get<"verify_replicated_shards_on_dump">());
    }

    // Replica groups (replica_group_key): coordinates that differ only along Replicate dimensions share one group.
    // Each group remembers the index into `buffers` of the copy written for it.
    const auto& mesh_shape = topology.distribution_shape();
    std::vector<std::optional<size_t>> group_buffer_index(num_replica_groups(topology));

    std::vector<flatbuffers::Offset<ttnn::flatbuffer::TensorShard>> shards_vector;
    shards_vector.reserve(mesh_shape.mesh_size());
    // Two shards backed by the same HostBuffer object hold the same bytes by construction (the fully replicated
    // mapper path aliases one buffer), so they share one copy without a compare, whatever the label says. The
    // lookup is by address and a hit counts only when the length matches too: a borrowed-span HostBuffer can view
    // any prefix of an allocation, so two views can start at the same address and differ in length.
    std::unordered_map<const std::byte*, size_t> buffer_to_index;

    const auto& topology_mesh_coords = topology.mesh_coords();

    // Iterate over distribution coordinates and map to physical coordinates via the topology.
    uint64_t next_buffer_offset = 0;
    size_t dist_idx = 0;
    for (const auto& dist_coord : tt::tt_metal::distributed::MeshCoordinateRange(mesh_shape)) {
        const auto& coord = topology_mesh_coords[dist_idx++];

        const auto buffer = distributed_buffer.get_shard(coord);
        if (!buffer.has_value()) {
            continue;  // remote to this host (multi-host LOCAL dumps); the check above rejected the local case
        }

        const auto* buffer_address = buffer->view_bytes().data();
        const std::size_t buffer_size = buffer->view_bytes().size();

        const size_t key = replica_group_key(topology, dist_coord);

        // Same address and same length: the same bytes, so the same copy. Otherwise the group's copy stands for this
        // shard, or this shard starts its group. An address is recorded only for the buffer written from it, so a
        // shard folded into its group's copy never lends that copy to another group that aliases its buffer.
        std::optional<size_t> buffer_index;
        if (auto it = buffer_to_index.find(buffer_address);
            it != buffer_to_index.end() && buffers[it->second].buffer.view_bytes().size() == buffer_size) {
            buffer_index = it->second;
        }
        if (auto& group = group_buffer_index[key]; group.has_value()) {
            buffer_index = group;
        } else {
            if (!buffer_index.has_value()) {
                // Start every distinct buffer on `kTensorDataAlignment` so a reader can DMA out of the mapped
                // file directly. The padded position is what gets recorded, so readers never see the gap.
                const uint64_t aligned_offset = tt::align(next_buffer_offset, kTensorDataAlignment);
                next_buffer_offset = aligned_offset + buffer_size;
                buffers.push_back(SerializedTensorBuffer{.buffer = *buffer, .offset = aligned_offset});
                buffer_index = buffers.size() - 1;
                buffer_to_index.emplace(buffer_address, *buffer_index);
            }
            group = buffer_index;
        }
        const uint64_t shard_buffer_offset = buffers[*buffer_index].offset;

        auto inline_storage = ttnn::flatbuffer::InlineFileStorage(shard_buffer_offset, buffer_size);
        auto mesh_coord_offset = to_flatbuffer(coord, builder);

        auto shard_offset = ttnn::flatbuffer::CreateTensorShard(
            builder,
            ttnn::flatbuffer::TensorBuffer::InlineFileStorage,
            builder.CreateStruct(inline_storage).Union(),
            mesh_coord_offset);

        shards_vector.push_back(shard_offset);
    }
    auto shards = builder.CreateVector(shards_vector);

    auto mesh_shape_offset = to_flatbuffer(distributed_buffer.shape(), builder);

    auto topology_offset = to_flatbuffer(topology, builder);

    auto tensor_offset =
        ttnn::flatbuffer::CreateTensor(builder, tensor_spec_offset, mesh_shape_offset, shards, topology_offset);

    return tensor_offset;
}

std::vector<FlatbufferShardExtent> shard_extents(const ttnn::flatbuffer::Tensor* fb_tensor, uint64_t data_size) {
    std::vector<FlatbufferShardExtent> extents;
    extents.reserve(fb_tensor->shards()->size());
    for (size_t i = 0; i < fb_tensor->shards()->size(); ++i) {
        const auto* inline_storage = fb_tensor->shards()->Get(i)->buffer_as<ttnn::flatbuffer::InlineFileStorage>();
        TT_FATAL(inline_storage != nullptr, "Only InlineFileStorage is supported in flatbuffer deserialization");

        const uint64_t offset = inline_storage->offset();
        const uint64_t size = inline_storage->size();
        // The header is verified, but the data section is not: a file cut short after its header
        // (a writer killed mid-write) would otherwise yield a buffer that runs past the end of the file and
        // faults on the first use. Reject it here so callers can regenerate the file.
        TT_FATAL(
            offset <= data_size && size <= data_size - offset,
            "Tensor shard {} spans bytes [{}, {}) of a {}-byte data section: the file is truncated or corrupt",
            i,
            offset,
            offset + size,
            data_size);
        extents.push_back(FlatbufferShardExtent{.offset = offset, .size = size});
    }
    return extents;
}

Tensor from_flatbuffer(
    const ttnn::flatbuffer::Tensor* fb_tensor,
    ttsl::Span<std::byte> tensor_data,
    const tt::tt_metal::MemoryPin& memory_pin) {
    auto spec = ttnn::from_flatbuffer(fb_tensor->tensor_spec());
    return from_flatbuffer(
        fb_tensor, tensor_data.size(), [&](size_t, const FlatbufferShardExtent& extent) {
            return create_host_buffer_from_bytes(
                extent.size, spec, ttsl::Span<std::byte>(tensor_data.data() + extent.offset, extent.size), memory_pin);
        });
}

Tensor from_flatbuffer(
    const ttnn::flatbuffer::Tensor* fb_tensor, uint64_t data_size, const FlatbufferShardLoader& load_shard) {
    auto spec = ttnn::from_flatbuffer(fb_tensor->tensor_spec());

    const auto* mesh_shape = fb_tensor->mesh_shape();
    TT_FATAL(mesh_shape != nullptr, "Mesh shape is required for tensor");
    const tt::tt_metal::distributed::MeshShape ttnn_mesh_shape = from_flatbuffer(mesh_shape);

    // File shards are host-local. Loading them must not initialize MetalContext or acquire device locks.
    auto distributed_buffer = tt::tt_metal::DistributedHostBuffer::create(
        ttnn_mesh_shape,
        ttnn_mesh_shape,
        tt::tt_metal::distributed::MeshCoordinate::zero_coordinate(ttnn_mesh_shape.dims()),
        /*context=*/nullptr);
    const auto extents = shard_extents(fb_tensor, data_size);
    for (size_t i = 0; i < extents.size(); ++i) {
        const auto* shard = fb_tensor->shards()->Get(i);
        tt::tt_metal::HostBuffer host_buffer = load_shard(i, extents[i]);

        TT_FATAL(shard->mesh_coordinate() != nullptr, "Mesh coordinate is required for each shard");
        const auto coord = from_flatbuffer(shard->mesh_coordinate());
        distributed_buffer.emplace_shard(
            coord, [host_buffer = std::move(host_buffer)]() mutable { return std::move(host_buffer); });
    }

    // NOTE: Existing tensor cache files may not have a tensor topology.
    // Create tensor topology from flatbuffer if it exists, otherwise create a fully replicated topology.
    const auto* fb_topology = fb_tensor->tensor_topology();
    tt::tt_metal::TensorTopology topology =
        fb_topology != nullptr ? from_flatbuffer(fb_topology)
                               : tt::tt_metal::TensorTopology::create_fully_replicated_tensor_topology(ttnn_mesh_shape);

    return Tensor(
        tt::tt_metal::host_tensor_from_buffer_with_topology(std::move(distributed_buffer), spec, std::move(topology)));
}

}  // namespace ttnn
