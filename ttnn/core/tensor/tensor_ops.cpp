// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include "ttnn/core.hpp"
#include "tensor/tensor_ops.hpp"

#include "ttnn/common/queue_id.hpp"
#include "ttnn/tensor/storage.hpp"
#include "storage_checks.hpp"
#include "ttnn/tensor/tensor.hpp"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <ranges>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include "ttnn/tensor/tensor_impl.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/tensor/types.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/memory_config.hpp>
#include <tracy/Tracy.hpp>
#include <internal/graph_function_abort.hpp>
#include "ttnn/graph/graph_serialization.hpp"

#include <tt-metalium/memory/tensor/tensor_apis.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/experimental/tensor_host_pad_apis.hpp>
#include <tt-metalium/experimental/byte_based_tensor_transfers.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

using tt::tt_metal::BufferRegion;
using tt::tt_metal::DataType;
using tt::tt_metal::DistributedHostBuffer;
using tt::tt_metal::GraphTracker;
using tt::tt_metal::HostTensor;
using tt::tt_metal::is_uniform_write;
using tt::tt_metal::Layout;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::MeshTensor;
using tt::tt_metal::PageConfig;
using tt::tt_metal::Shape;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;
using tt::tt_metal::TensorTopology;
using ttnn::DeviceStorage;
using ttnn::is_cpu_tensor;
using ttnn::StorageType;
using ttnn::Tensor;

namespace ttnn {

namespace {

// The label of a tensor allocated across the mesh without a mapper, one shard per device: Replicate along every mesh
// axis, over every coordinate. create_device_tensor and allocate_tensor_on_host label their tensors alike.
TensorTopology replicated_over_mesh(const tt::tt_metal::distributed::MeshShape& mesh_shape) {
    // TODO (#25340): Implement correct logic and add test for this
    // River: why are we constructing the topology here like this instead of using the
    // TensorTopology::create_fully_replicated_tensor_topology function?
    //
    // Use Replicate as default value for placements in MeshMapperConfig
    ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement> placements(
        mesh_shape.dims(), tt::tt_metal::distributed::MeshMapperConfig::Replicate{});
    std::vector<tt::tt_metal::distributed::MeshCoordinate> coordinates;
    coordinates.reserve(mesh_shape.mesh_size());
    for (const auto& coord : tt::tt_metal::distributed::MeshCoordinateRange(mesh_shape)) {
        coordinates.push_back(coord);
    }
    return TensorTopology{mesh_shape, std::move(placements), std::move(coordinates)};
}

// A MeshBuffer that views `source`'s memory. An interleaved view takes the page size of its `spec`. A sharded view
// keeps the source's buffer config, which says where the shards are: a spec that places them elsewhere then differs
// from the buffer, which ops reject, instead of a buffer that claims shards where there is no data. `shards_from_spec`
// is for a view whose spec places the shards where they are, but in other pages.
std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> create_view_buffer(
    const Tensor& source, const TensorSpec& spec, bool shards_from_spec = false) {
    validate_reinterpretable(source.device_storage());
    const auto& source_buffer = source.device_storage().get_mesh_buffer();
    tt::tt_metal::distributed::DeviceLocalBufferConfig config = source_buffer.device_local_config();
    if (!is_sharded(config.sharding_args.buffer_layout())) {
        config.page_size = spec.compute_page_size_bytes();
    } else if (shards_from_spec) {
        config.page_size = spec.compute_page_size_bytes();
        config.sharding_args = spec.compute_buffer_sharding_args();
    }
    return tt::tt_metal::distributed::MeshBuffer::create_view(
        source_buffer, config, source_buffer.device(), source_buffer.address());
}

}  // namespace

Tensor allocate_tensor_on_host(const TensorSpec& tensor_spec, tt::tt_metal::distributed::MeshDevice* device) {
    auto distributed_host_buffer = DistributedHostBuffer::create(device->get_view());

    std::vector<tt::tt_metal::distributed::MeshCoordinate> coords;
    coords.reserve(device->shape().mesh_size());
    for (const auto& coord : tt::tt_metal::distributed::MeshCoordinateRange(device->shape())) {
        coords.push_back(coord);
    }

    distributed_host_buffer.emplace_shards(
        coords,
        [&](const auto&) {
            auto shard = HostTensor::allocate_for_overwrite(tensor_spec)
                             .buffer()
                             .get_shard(tt::tt_metal::distributed::MeshCoordinate(0, 0));
            TT_FATAL(shard.has_value(), "HostTensor::allocate_for_overwrite must produce a shard at (0, 0)");
            return std::move(*shard);
        },
        DistributedHostBuffer::ProcessShardExecutionPolicy::PARALLEL);

    return Tensor(host_tensor_from_buffer_with_topology(
        std::move(distributed_host_buffer), tensor_spec, replicated_over_mesh(device->shape())));
}

namespace {

Tensor create_device_tensor_impl(
    const TensorSpec& tensor_spec,
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    std::optional<TensorTopology> tensor_topology,
    std::optional<tt::tt_metal::DeviceAddr> address) {
    TT_FATAL(mesh_device != nullptr, "create_device_tensor requires a device");
    auto guard = tt::tt_metal::make_allocation_context_guard("ttnn.allocate_tensor_on_device");
    tt::tt_metal::internal::ScopedTrackedFunction tracked(
        "tt::tt_metal::create_device_tensor",
        tensor_spec.logical_shape(),
        tensor_spec.tensor_layout().get_data_type(),
        tensor_spec.tensor_layout().get_layout(),
        mesh_device,
        tensor_spec.tensor_layout().get_memory_config());

    Tensor output;
    auto topology = std::invoke([&]() {
        if (tensor_topology.has_value()) {
            return std::move(*tensor_topology);
        }
        return replicated_over_mesh(mesh_device->shape());
    });

    output = Tensor(
        address.has_value()
            ? allocate_mesh_tensor_on_device_with_topology(*mesh_device, tensor_spec, topology, *address)
            : allocate_mesh_tensor_on_device_with_topology(*mesh_device, tensor_spec, topology));
    output = ttnn::set_tensor_id(output);

    tracked.end(output);

    return output;
}

}  // namespace

Tensor create_device_tensor(
    const TensorSpec& tensor_spec,
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    std::optional<TensorTopology> tensor_topology) {
    return create_device_tensor_impl(tensor_spec, mesh_device, std::move(tensor_topology), /*address=*/std::nullopt);
}

Tensor create_device_tensor(
    const TensorSpec& tensor_spec,
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    std::optional<TensorTopology> tensor_topology,
    tt::tt_metal::DeviceAddr address) {
    return create_device_tensor_impl(tensor_spec, mesh_device, std::move(tensor_topology), address);
}

}  // namespace ttnn

namespace tt::tt_metal {

using ttnn::DeviceStorage;
using ttnn::is_cpu_tensor;
using ttnn::QueueId;
using ttnn::StorageType;
using ttnn::Tensor;

Tensor to_device(
    const Tensor& input_tensor,
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    ttsl::optional_reference<const MemoryConfig> mem_config,
    std::optional<QueueId> cq_id) {
    auto guard = make_allocation_context_guard("ttnn.to_device");
    GraphTracker::instance().track_function_start("Tensor::to_device", input_tensor, mesh_device, mem_config);
    if (input_tensor.storage_type() == StorageType::DEVICE) {
        TT_ASSERT(input_tensor.device() == mesh_device, "Currently do not support moving between devices");
        GraphTracker::instance().track_function_end(input_tensor);
        return input_tensor;
    }
    auto& cq = ttnn::core::current_mesh_command_queue(*mesh_device, cq_id);
    Tensor device_tensor;
    if (is_uniform_write(input_tensor.host_tensor(), *mesh_device)) {
        if (mem_config) {
            device_tensor = Tensor(cq.enqueue_write_tensor(input_tensor.host_tensor(), *mem_config));
        } else {
            device_tensor = Tensor(cq.enqueue_write_tensor(input_tensor.host_tensor()));
        }
    } else {
        auto [mesh_tensor, coords] = tt::tt_metal::non_uniform_data_movement::enqueue_write_tensor(
            cq, input_tensor.host_tensor(), *mesh_device, mem_config);
        device_tensor = Tensor(DeviceStorage(std::move(mesh_tensor), std::move(coords)));
    }
    GraphTracker::instance().track_function_end(device_tensor);
    return device_tensor;
}

Tensor to_layout(const Tensor& input_tensor, Layout target_layout) {
    GraphTracker::instance().track_function_start("Tensor::to_layout", input_tensor, target_layout);
    TT_FATAL(is_cpu_tensor(input_tensor), "Tensor must be on host for to_layout conversion");
    HostTensor host_output = ::tt::tt_metal::to_layout(input_tensor.host_tensor(), target_layout);
    Tensor output = Tensor(std::move(host_output));
    output = ttnn::set_tensor_id(output);
    GraphTracker::instance().track_function_end(output);
    return output;
}

}  // namespace tt::tt_metal

namespace ttnn {

void copy_to_device(const Tensor& host_tensor, Tensor& device_tensor, std::optional<QueueId> cq_id) {
    GraphTracker::instance().track_function_start("tt::tt_metal::copy_to_device", host_tensor, device_tensor, cq_id);
    auto& cq = ttnn::core::current_mesh_command_queue(*device_tensor.device(), cq_id);
    if (is_uniform_write(host_tensor.host_tensor(), *device_tensor.device())) {
        cq.enqueue_write_tensor(host_tensor.host_tensor(), device_tensor.device_storage().get_mesh_tensor());
    } else {
        auto coords = tt::tt_metal::non_uniform_data_movement::enqueue_write_tensor(
            cq, host_tensor.host_tensor(), device_tensor.device_storage().get_mesh_tensor());
        device_tensor.device_storage() = DeviceStorage(device_tensor.device_storage(), std::move(coords));
    }
    device_tensor = ttnn::set_tensor_id(device_tensor);
    GraphTracker::instance().track_function_end(device_tensor);
}

void copy_to_device(
    tt::tt_metal::distributed::MeshCommandQueue& queue,
    const std::byte* src,
    Tensor& device_tensor,
    const std::optional<BufferRegion>& region) {
    GraphTracker::instance().track_function_start("tt::tt_metal::copy_to_device", queue, src, device_tensor, region);
    enqueue_write_tensor(queue, src, device_tensor.device_storage().get_mesh_tensor(), region);
    GraphTracker::instance().track_function_end(device_tensor);
}

void copy_to_host(
    tt::tt_metal::distributed::MeshCommandQueue& queue,
    const Tensor& device_tensor,
    std::byte* dst,
    const std::optional<BufferRegion>& region,
    bool blocking) {
    GraphTracker::instance().track_function_start(
        "tt::tt_metal::copy_to_host", queue, device_tensor, dst, region, blocking);
    enqueue_read_tensor(queue, device_tensor.mesh_tensor(), dst, region, blocking);
    GraphTracker::instance().track_function_end(device_tensor);
}

void copy_to_host(const Tensor& device_tensor, Tensor& host_tensor, bool blocking, std::optional<QueueId> cq_id) {
    GraphTracker::instance().track_function_start(
        "tt::tt_metal::copy_to_host", device_tensor, host_tensor, blocking, cq_id);
    auto& cq = ttnn::core::current_mesh_command_queue(*device_tensor.device(), cq_id);
    if (device_tensor.device_storage().is_uniform_storage()) {
        cq.enqueue_read_tensor(device_tensor.mesh_tensor(), host_tensor.host_storage().host_tensor(), blocking);
    } else {
        auto coords = device_tensor.device_storage().get_coords();
        tt::tt_metal::non_uniform_data_movement::enqueue_read_tensor(
            cq, device_tensor.mesh_tensor(), host_tensor.host_storage().host_tensor(), coords, blocking);
    }
    GraphTracker::instance().track_function_end(host_tensor);
}

Tensor cpu(const Tensor& input_tensor, bool blocking, std::optional<QueueId> cq_id) {
    if (input_tensor.storage_type() != StorageType::DEVICE) {
        return input_tensor;
    }

    GraphTracker::instance().track_function_start("Tensor::cpu", input_tensor, blocking);

    auto& cq = ttnn::core::current_mesh_command_queue(*input_tensor.device(), cq_id);
    Tensor output;
    if (input_tensor.device_storage().is_uniform_storage()) {
        output = Tensor(cq.enqueue_read_tensor(input_tensor.mesh_tensor(), blocking));
    } else {
        auto coords = input_tensor.device_storage().get_coords();
        output = Tensor(
            tt::tt_metal::non_uniform_data_movement::enqueue_read_tensor(
                cq, input_tensor.mesh_tensor(), coords, blocking));
    }
    // The read labels the host tensor with the MeshTensor's topology; a storage that labels its own shards
    // (get_device_tensors) carries that label to the host instead.
    output.update_tensor_topology(input_tensor.tensor_topology());
    output = ttnn::set_tensor_id(output);
    GraphTracker::instance().track_function_end(output);
    return output;
}

std::vector<Tensor> cpu_shards(
    const Tensor& input_tensor,
    const std::vector<tt::tt_metal::distributed::MeshCoordinate>& coords,
    bool blocking,
    std::optional<QueueId> cq_id) {
    TT_FATAL(is_device_tensor(input_tensor), "cpu_shards needs a device tensor, got {}", input_tensor.storage_type());
    TT_FATAL(!coords.empty(), "cpu_shards needs at least one coordinate");
    const auto& held = input_tensor.device_storage().get_coords();
    for (size_t i = 0; i < coords.size(); ++i) {
        const auto& coord = coords[i];
        TT_FATAL(
            std::find(held.begin(), held.end(), coord) != held.end(),
            "cpu_shards: the tensor holds no shard at {}",
            coord);
        TT_FATAL(
            std::find(coords.begin(), coords.begin() + i, coord) == coords.begin() + i,
            "cpu_shards: coordinate {} is listed twice",
            coord);
    }
    // A storage restricted to `coords` shares the mesh tensor, so one read fetches exactly those shards. Each comes
    // back as a single-device host tensor over the read's memory, labelled as one device: no result lists shards it
    // does not hold, and nothing here writes a label to the mesh tensor.
    const Tensor host = cpu(Tensor(DeviceStorage(input_tensor.device_storage(), coords)), blocking, cq_id);
    const auto& buffer = host.host_storage().buffer();
    std::vector<Tensor> shards;
    shards.reserve(coords.size());
    for (const auto& coord : coords) {
        auto shard = buffer.get_shard(coord);
        TT_FATAL(shard.has_value(), "cpu_shards: the read returned no shard at {}", coord);
        shards.emplace_back(std::move(*shard), host.tensor_spec());
    }
    return shards;
}

Tensor pad(
    const Tensor& input_tensor,
    const tt::tt_metal::Shape& output_padded_shape,
    const tt::tt_metal::Shape& input_tensor_start,
    float pad_value) {
    GraphTracker::instance().track_function_start(
        "Tensor::pad", input_tensor, output_padded_shape, input_tensor_start, pad_value);
    TT_FATAL(is_cpu_tensor(input_tensor), "Tensor must be on host for padding");
    // TODO: Flip to assert when we remove use cases in python and c++
    if (input_tensor.layout() != Layout::ROW_MAJOR) {
        log_warning(
            tt::LogOp,
            "Tensor layout {} must be ROW_MAJOR for padding! Returning original tensor!",
            input_tensor.layout());
        return input_tensor;
    }

    auto output =
        Tensor(::tt::tt_metal::pad(input_tensor.host_tensor(), output_padded_shape, input_tensor_start, pad_value));
    output = ttnn::set_tensor_id(output);
    GraphTracker::instance().track_function_end(output);
    return output;
}

Tensor unpad(
    const Tensor& input_tensor,
    const tt::tt_metal::Shape& output_tensor_start,
    const tt::tt_metal::Shape& output_tensor_end) {
    GraphTracker::instance().track_function_start(
        "Tensor::unpad", input_tensor, output_tensor_start, output_tensor_end);
    TT_FATAL(is_cpu_tensor(input_tensor), "Tensor must be on host for unpadding");
    auto output = Tensor(::tt::tt_metal::unpad(input_tensor.host_tensor(), output_tensor_start, output_tensor_end));
    output = ttnn::set_tensor_id(output);
    GraphTracker::instance().track_function_end(output);
    return output;
}

Tensor pad_to_tile(const Tensor& input_tensor, float pad_value) {
    // TODO: Flip to assert when we remove use cases in python and c++
    if (input_tensor.layout() != Layout::ROW_MAJOR) {
        log_warning(
            tt::LogOp,
            "Tensor layout {} must be ROW_MAJOR for padding! Returning original tensor!",
            input_tensor.layout());
        return input_tensor;
    }

    GraphTracker::instance().track_function_start("Tensor::pad_to_tile", input_tensor, pad_value);
    TT_FATAL(is_cpu_tensor(input_tensor), "Tensor must be on host for pad_to_tile conversion");
    auto output = Tensor(::tt::tt_metal::pad_to_tile(input_tensor.host_tensor(), pad_value));
    output = ttnn::set_tensor_id(output);
    GraphTracker::instance().track_function_end(output);
    return output;
}

Tensor unpad_from_tile(const Tensor& input_tensor, const tt::tt_metal::Shape& output_tensor_shape) {
    GraphTracker::instance().track_function_start("Tensor::unpad_from_tile", input_tensor, output_tensor_shape);
    TT_FATAL(is_cpu_tensor(input_tensor), "Tensor must be on host for unpad_from_tile conversion");
    auto output = Tensor(::tt::tt_metal::unpad_from_tile(input_tensor.host_tensor(), output_tensor_shape));
    output = ttnn::set_tensor_id(output);
    GraphTracker::instance().track_function_end(output);
    return output;
}

}  // namespace ttnn

namespace tt::tt_metal {

using ttnn::DeviceStorage;
using ttnn::is_cpu_tensor;
using ttnn::Tensor;

// ======================================================================================
//                                  .tensor_view()
// ======================================================================================

namespace {
Tensor view_device(const Tensor& input_tensor, const Shape& new_logical_shape, const Shape& new_padded_shape) {
    // Just edit shape if shape has a 0 dimension
    if (input_tensor.logical_volume() == 0) {
        TT_FATAL(new_logical_shape.volume() == 0, "Tensor volume is 0, but shape's volume is not");
    }
    const auto& input_memory_config = input_tensor.memory_config();
    auto output_memory_config = input_memory_config;
    bool is_row_major = input_tensor.layout() == Layout::ROW_MAJOR;
    bool changing_last_dim = false;

    if (input_memory_config.memory_layout() == TensorMemoryLayout::ND_SHARDED) {
        const auto old_rank = input_tensor.padded_shape().rank();
        const auto& old_nd_spec = input_memory_config.nd_shard_spec().value();

        // Rank-expansion of a 0D/1D tensor into a 2D shape — the original allow-listed
        // case. Requires the expanded 2D shape to still match the input's logical footprint.
        bool is_rank_expansion_to_2d = old_rank < 2 && new_padded_shape.rank() == 2 && new_padded_shape[0] == 1 &&
                                       (old_rank == 0 || new_padded_shape[1] == input_tensor.padded_shape()[-1]);

        // Logical-shape-only update: same rank and same padded shape as the input. No bytes
        // move, the physical tile layout is unchanged, and the per-core shard location and
        // size are unchanged. The caller is just reinterpreting which logical elements live
        // in which physical positions (e.g. a reduction op trimming logical dim after keeping
        // the padded tile intact). Safe for ND-sharded tensors.
        bool is_same_physical_shape =
            new_padded_shape.rank() == old_rank && new_padded_shape == input_tensor.padded_shape();

        TT_FATAL(
            is_rank_expansion_to_2d || is_same_physical_shape,
            "View is not supported for ND sharded tensors except for rank expansion to 2D "
            "or same-physical-shape (logical-only) metadata updates. Input shape: {}, New shape: {}",
            input_tensor.padded_shape(),
            new_padded_shape);

        if (is_same_physical_shape) {
            // Keep the input's MemoryConfig as-is (including nd_shard_spec + flags) — no
            // physical layout change means no metadata adjustment needed.
            output_memory_config = input_memory_config;
        } else {
            // Rank-expansion-to-2D path: synthesize a new nd_shard_spec for the expanded shape.
            ttsl::SmallVector<uint32_t> new_shard_shape =
                old_rank == 0 ? ttsl::SmallVector<uint32_t>{1, 1}
                              : ttsl::SmallVector<uint32_t>{1, old_nd_spec.shard_shape[-1]};
            output_memory_config =
                input_memory_config.with_nd_shard_spec(old_nd_spec.with_shard_shape(Shape(new_shard_shape)));
        }
    } else {
        changing_last_dim = new_padded_shape[-1] != input_tensor.padded_shape()[-1];
        TT_FATAL(
            !input_memory_config.is_sharded() || !changing_last_dim ||
                input_memory_config.shard_spec()->shape[1] == input_tensor.padded_shape()[-1],
            "Changing the last dimension of a sharded tensor is not supported unless the shard width matches the "
            "input last dimension. "
            "Input shape: {}, New shape: {}, Shard width: {}",
            input_tensor.padded_shape(),
            new_padded_shape,
            input_memory_config.shard_spec()->shape[1]);
        if (is_row_major && input_memory_config.is_sharded() && changing_last_dim) {
            auto shard_spec = input_memory_config.shard_spec().value();
            auto shard_volume = shard_spec.numel();
            TT_FATAL(
                new_padded_shape[-1] > 0,
                "Cannot reshape a sharded tensor to a zero last dimension, new shape: {}",
                new_padded_shape);
            shard_spec.shape[1] = new_padded_shape[-1];
            shard_spec.shape[0] = shard_volume / shard_spec.shape[1];
            output_memory_config = input_memory_config.with_shard_spec(shard_spec);
        } else if (
            input_memory_config.created_with_nd_shard_spec() && input_memory_config.shard_spec().has_value() &&
            input_memory_config.nd_shard_spec().has_value() && new_padded_shape != input_tensor.padded_shape()) {
            // Gated on created_with_nd_shard_spec: TensorSpec auto-populates a shadow nd spec on
            // every 2D-sharded config, so without it this rewrite would fire for ordinary sharded
            // views (ttnn::view is called in loops by repeat, expand, split) and replace a working
            // config wholesale. Only a user-authored ND spec carries the stale rank/extents.
            //
            // A config built from an ND shard spec that normalizes to 2D keeps the nd_shard_spec
            // attached. Once the padded shape changes it no longer describes the tensor (its rank may
            // exceed the new rank, or its extents were sized for the old shape), so drop it and keep
            // only the equivalent 2D shard_spec that the downstream view/recompute path relies on.
            // TensorSpec then re-derives an equivalent rank-<=2 nd spec for the new shape, so what is
            // actually lost is the ND provenance and the original shard rank, not the distribution.
            // Re-deriving a higher-rank ND spec here instead would be wrong: a view aliases the input
            // buffer's existing device_local_config, and an nd_shard_spec unconditionally overrides
            // the 2D distribution when sharding args are built, so the spec would describe a
            // shard->bank mapping the allocation does not have.
            {
                // Once per process -- views run in per-step model loops, and reshape_tiled takes
                // this path on its internal rank-normalizing view.
                static std::once_flag nd_shard_spec_dropped_warned;
                std::call_once(nd_shard_spec_dropped_warned, [&] {
                    log_warning(
                        tt::LogOp,
                        "Tensor::view: this view changes the padded shape ({} -> {}), so the "
                        "nd_shard_spec (shard_shape {}) no longer describes the tensor and is "
                        "dropped; the view keeps the equivalent 2D shard_spec and is {}-sharded, not "
                        "ND-sharded. If this view is an op's final output, pass an explicit ND "
                        "memory_config to keep ND sharding. This message is emitted once per process.",
                        input_tensor.padded_shape(),
                        new_padded_shape,
                        input_memory_config.nd_shard_spec()->shard_shape,
                        input_memory_config.memory_layout());
                });
            }
            // Carried over by hand: the 3-arg ctor drops the range lockstep flag, and unlike nd_shard_spec it is
            // not regenerated downstream. It requires the L1 sharded config this still is. A per-core allocated input
            // needs no flag here: create_view_buffer rejects it.
            const bool range_lockstep =
                tt::tt_metal::experimental::range_lockstep_allocation::is_range_lockstep_allocation(
                    input_memory_config);
            output_memory_config = MemoryConfig{
                input_memory_config.memory_layout(),
                input_memory_config.buffer_type(),
                input_memory_config.shard_spec()};
            if (range_lockstep) {
                tt::tt_metal::experimental::range_lockstep_allocation::set_range_lockstep_allocation(
                    output_memory_config, true);
            }
        }
    }

    auto new_spec = TensorSpec(
        new_logical_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            input_tensor.dtype(),
            input_tensor.tensor_spec().page_config(),
            output_memory_config,
            new_logical_shape,
            new_padded_shape));

    // TODO (#25340): Review tensor topology logic for reshape
    if (input_tensor.layout() != Layout::ROW_MAJOR || !changing_last_dim) {
        auto view_mesh_buffer = ttnn::create_view_buffer(input_tensor, new_spec);

        MeshTensor view_mesh_tensor = mesh_tensor_from_buffer_with_topology(
            std::move(*view_mesh_buffer), new_spec, input_tensor.tensor_topology());
        DeviceStorage view_storage(input_tensor.device_storage(), std::move(view_mesh_tensor));
        return Tensor(std::move(view_storage));
    }
    if (!input_tensor.memory_config().is_sharded()) {
        auto view_mesh_buffer = ttnn::create_view_buffer(input_tensor, new_spec);

        MeshTensor view_mesh_tensor = mesh_tensor_from_buffer_with_topology(
            std::move(*view_mesh_buffer), new_spec, input_tensor.tensor_topology());
        DeviceStorage view_storage(input_tensor.device_storage(), std::move(view_mesh_tensor));
        return Tensor(std::move(view_storage));
    }

    auto view_mesh_buffer = ttnn::create_view_buffer(input_tensor, new_spec, /*shards_from_spec=*/true);

    ttnn::DeviceStorage view_storage(
        input_tensor.device_storage(),
        mesh_tensor_from_buffer_with_topology(std::move(*view_mesh_buffer), new_spec, input_tensor.tensor_topology()));
    return Tensor(std::move(view_storage));
}

}  // namespace

Tensor view(const Tensor& input_tensor, const Shape& new_logical_shape, const Shape& new_padded_shape) {
    tt::tt_metal::GraphTracker::instance().track_function_start(
        "Tensor::reshape", input_tensor, new_logical_shape, new_padded_shape);

    Tensor output;
    if (is_cpu_tensor(input_tensor)) {
        output = Tensor(ttnn::tensor_impl::view(input_tensor.host_tensor(), new_logical_shape, new_padded_shape));
    } else {
        output = view_device(input_tensor, new_logical_shape, new_padded_shape);
    }

    output = ttnn::set_tensor_id(output);
    tt::tt_metal::GraphTracker::instance().track_function_end(output);
    return output;
}

Tensor view(const Tensor& input_tensor, const Shape& new_shape) {
    return tt::tt_metal::view(input_tensor, new_shape, new_shape);
}

}  // namespace tt::tt_metal

namespace ttnn {

Tensor unchecked_reinterpret_layout(const Tensor& input_tensor, Layout target_layout) {
    const auto& old_spec = input_tensor.tensor_spec();
    const auto& old_layout = old_spec.tensor_layout();

    TensorLayout new_tensor_layout(
        old_layout.get_data_type(), PageConfig(target_layout, old_layout.get_tile()), old_layout.get_memory_config());
    TensorSpec new_spec(old_spec.logical_shape(), new_tensor_layout);
    const auto& topology = input_tensor.tensor_topology();

    if (is_cpu_tensor(input_tensor)) {
        return Tensor(host_tensor_from_buffer_with_topology(input_tensor.host_tensor().buffer(), new_spec, topology));
    }

    // An interleaved buffer puts page i into bank i % num_banks, so other pages would put the source's bytes into other
    // banks and could reach past the source's allocation in each bank. A sharded view keeps each shard in place.
    const auto source_page_size = input_tensor.device_storage().get_mesh_buffer().page_size();
    TT_FATAL(
        new_spec.memory_config().is_sharded() || new_spec.compute_page_size_bytes() == source_page_size,
        "Reinterpreting an interleaved tensor as {} would change its page size from {} to {} bytes, which moves its "
        "pages to other banks",
        target_layout,
        source_page_size,
        new_spec.compute_page_size_bytes());

    // shards_from_spec: the source's config describes its own pages (tiles vs. rows), which the new layout splits
    // differently, so keeping it would give a page size that doesn't match the spec. Building it from the spec is safe
    // because a reinterpretation leaves every shard on the same node with the same shape.
    auto new_mesh_buffer = create_view_buffer(input_tensor, new_spec, /*shards_from_spec=*/true);
    // Row padding can make a shard larger in the new layout: a {32, 32} UINT8 tile takes 1024 bytes, but its 32-byte
    // rows each take 64 bytes at a 64-byte DRAM alignment, so 2048. A view whose shard is larger than the source's
    // would reach past the source's allocation in each bank. A rank whose devices are all remote has no local buffer
    // to measure, nor to overrun; the ranks that own the devices check.
    if (!input_tensor.device()->is_remote_only()) {
        const auto source_bytes_per_bank = input_tensor.device_storage().get_mesh_buffer().aligned_size_per_bank();
        TT_FATAL(
            new_mesh_buffer->aligned_size_per_bank() <= source_bytes_per_bank,
            "Reinterpreting the tensor as {} would take {} bytes per bank, more than the {} its buffer holds",
            target_layout,
            new_mesh_buffer->aligned_size_per_bank(),
            source_bytes_per_bank);
    }

    MeshTensor reinterpreted = mesh_tensor_from_buffer_with_topology(std::move(*new_mesh_buffer), new_spec, topology);
    DeviceStorage reinterpreted_storage(input_tensor.device_storage(), std::move(reinterpreted));
    return Tensor(std::move(reinterpreted_storage));
}

Tensor unchecked_reinterpret_dtype(const Tensor& input_tensor, DataType target_dtype) {
    TT_FATAL(!is_cpu_tensor(input_tensor), "unchecked_reinterpret_dtype takes a device tensor");
    const auto& old_spec = input_tensor.tensor_spec();
    const auto& old_layout = old_spec.tensor_layout();
    TensorSpec new_spec(
        old_spec.logical_shape(),
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            target_dtype,
            old_layout.get_page_config(),
            old_layout.get_memory_config(),
            old_spec.logical_shape(),
            old_spec.padded_shape()));
    const auto& source_buffer = input_tensor.device_storage().get_mesh_buffer();
    TT_FATAL(
        new_spec.compute_page_size_bytes() == source_buffer.page_size(),
        "Reinterpreting a {} tensor as {} would change its page size from {} to {} bytes",
        input_tensor.dtype(),
        target_dtype,
        source_buffer.page_size(),
        new_spec.compute_page_size_bytes());
    auto new_mesh_buffer = create_view_buffer(input_tensor, new_spec);
    MeshTensor reinterpreted =
        mesh_tensor_from_buffer_with_topology(std::move(*new_mesh_buffer), new_spec, input_tensor.tensor_topology());
    DeviceStorage reinterpreted_storage(input_tensor.device_storage(), std::move(reinterpreted));
    return Tensor(std::move(reinterpreted_storage));
}

}  // namespace ttnn

namespace tt::tt_metal {

using ttnn::Tensor;

// ======================================================================================
//                                  .tensor_reshape()
// ======================================================================================
Tensor reshape(
    const Tensor& input_tensor,
    const tt::tt_metal::Shape& new_logical_shape,
    const tt::tt_metal::Shape& new_padded_shape) {
    return tt::tt_metal::view(input_tensor, new_logical_shape, new_padded_shape);
}

Tensor reshape(const Tensor& input_tensor, const tt::tt_metal::Shape& new_shape) {
    return tt::tt_metal::reshape(input_tensor, new_shape, new_shape);
}

}  // namespace tt::tt_metal

namespace ttnn {

Tensor to_dtype(const Tensor& input_tensor, const DataType& dtype) {
    GraphTracker::instance().track_function_start("tt::tt_metal::to_dtype", input_tensor, dtype);
    auto output_tensor = Tensor(::tt::tt_metal::to_dtype(input_tensor.host_tensor(), dtype));
    GraphTracker::instance().track_function_end(output_tensor);
    return output_tensor;
}

}  // namespace ttnn
