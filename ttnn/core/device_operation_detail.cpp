// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>

#include "ttnn/device_operation_detail.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/distributed_tensor/topology/tensor_topology.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt_stl/small_vector.hpp>

#include "ttnn/distributed/types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::device_operation::detail {

// Bring mesh coordinate types into scope for readability.
using MeshCoordinate = tt::tt_metal::distributed::MeshCoordinate;
using MeshCoordinateRange = tt::tt_metal::distributed::MeshCoordinateRange;
using MeshCoordinateRangeSet = tt::tt_metal::distributed::MeshCoordinateRangeSet;

static bool is_fully_replicated(const tt::tt_metal::TensorTopology& topology) {
    for (const auto& placement : topology.placements()) {
        if (std::holds_alternative<tt::tt_metal::distributed::MeshMapperConfig::Shard>(placement)) {
            return false;
        }
    }
    return true;
}

// Factored from the former template get_output_placements_and_shape<device_operation_t>. The only
// reason it was templated was to call visit_object_of_type<Tensor> on tensor_args; callers now
// extract the tensors first and pass them as a vector.
std::pair<
    ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement>,
    tt::tt_metal::distributed::MeshShape>
compute_output_placements_and_shape(const std::vector<std::reference_wrapper<const ttnn::Tensor>>& tensors) {
    TT_FATAL(!tensors.empty(), "Cannot compute output placements and shape with no tensors");

    // Fast path: when every input tensor is fully replicated (all single-device ops and replicated multi-device ops),
    // skip allocating temporary topology/sharded vectors and the shard-dimension hash map.
    bool all_replicated = true;
    for (const auto& tensor_ref : tensors) {
        if (!is_fully_replicated(tensor_ref.get().tensor_topology())) {
            all_replicated = false;
            break;
        }
    }
    if (all_replicated) {
        const auto& first_shape = tensors.front().get().tensor_topology().distribution_shape();
        const size_t max_rank = first_shape.dims();
        ttsl::SmallVector<uint32_t> result_strides(max_rank, 1);
        for (const auto& tensor_ref : tensors) {
            const auto& dist_shape = tensor_ref.get().tensor_topology().distribution_shape();
            if (dist_shape.dims() == max_rank) {
                for (size_t i = 0; i < max_rank; ++i) {
                    result_strides[i] = std::max(result_strides[i], dist_shape[i]);
                }
            }
        }
        ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement> result_placements(
            max_rank, tt::tt_metal::distributed::MeshMapperConfig::Replicate{});
        return {std::move(result_placements), tt::tt_metal::distributed::MeshShape(std::move(result_strides))};
    }

    std::vector<std::reference_wrapper<const tt::tt_metal::TensorTopology>> topologies;
    topologies.reserve(tensors.size());
    for (const auto& tensor_ref : tensors) {
        topologies.emplace_back(tensor_ref.get().tensor_topology());
    }
    return compute_output_placements_and_shape(topologies);
}

std::pair<
    ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement>,
    tt::tt_metal::distributed::MeshShape>
compute_output_placements_and_shape(
    const std::vector<std::reference_wrapper<const tt::tt_metal::TensorTopology>>& topologies) {
    using TensorTopology = tt::tt_metal::TensorTopology;
    using Placement = tt::tt_metal::distributed::MeshMapperConfig::Placement;
    using Shard = tt::tt_metal::distributed::MeshMapperConfig::Shard;
    using Replicate = tt::tt_metal::distributed::MeshMapperConfig::Replicate;

    TT_FATAL(!topologies.empty(), "Cannot compute output placements and shape with no tensor topologies");

    std::vector<std::reference_wrapper<const TensorTopology>> sharded_topologies;
    sharded_topologies.reserve(topologies.size());
    for (const auto& topology_ref : topologies) {
        if (!is_fully_replicated(topology_ref.get())) {
            sharded_topologies.push_back(topology_ref);
        }
    }

    // Compute max distribution rank: use only sharded tensors if they exist, otherwise use all tensors (fully
    // replicated)
    size_t max_distribution_rank = 0;
    if (!sharded_topologies.empty()) {
        for (const auto& topology_ref : sharded_topologies) {
            max_distribution_rank = std::max(max_distribution_rank, topology_ref.get().distribution_shape().dims());
        }
    } else {
        const auto& first_topology = topologies.front().get();
        max_distribution_rank = first_topology.distribution_shape().dims();
    }

    auto result_strides = ttsl::SmallVector<uint32_t>(max_distribution_rank, 1);
    auto result_placements = ttsl::SmallVector<Placement>(max_distribution_rank, Replicate{});
    std::unordered_map<int, int> shard_dim_to_distribution_dim;
    bool dim_mismatch = false;

    // TODO: #25340 - Add back logging / validation. Currently, this results in a lot of log spam.
    constexpr bool kEnableLogging = false;
    for (const auto& topology_ref : topologies) {
        const TensorTopology& topology = topology_ref.get();
        // Augment output tensor distribution shape with the max strides of all input tensors with the max
        // distribution rank
        const auto& tensor_distribution_shape = topology.distribution_shape();
        if (tensor_distribution_shape.dims() == max_distribution_rank) {
            for (size_t i = 0; i < std::min(result_strides.size(), tensor_distribution_shape.dims()); i++) {
                result_strides[i] = std::max(result_strides[i], tensor_distribution_shape[i]);
            }

            const auto& tensor_placements = topology.placements();
            for (size_t i = 0; i < tensor_placements.size(); i++) {
                Placement output_placement = result_placements[i];
                if (std::holds_alternative<Shard>(tensor_placements[i])) {
                    auto new_shard_placement = std::get<Shard>(tensor_placements[i]);

                    // Only shard if the tensor dimension is not already sharded
                    if (!shard_dim_to_distribution_dim.contains(new_shard_placement.dim)) {
                        shard_dim_to_distribution_dim.insert({new_shard_placement.dim, static_cast<int>(i)});
                        if (std::holds_alternative<Shard>(output_placement)) {
                            auto existing_shard_placement = std::get<Shard>(output_placement);

                            // If a different tensor dim is sharded across this distribution dim, keep the
                            // earliest-seen shard dimension.
                            if (new_shard_placement.dim != existing_shard_placement.dim && kEnableLogging) {
                                log_warning(
                                    tt::LogOp,
                                    "Output tensor cannot shard different tensor dimensions across the same "
                                    "distribution "
                                    "dimension: tensor dims {} (kept) and {} (ignored) across distribution dim {}",
                                    existing_shard_placement.dim,
                                    new_shard_placement.dim,
                                    i);
                            }
                            continue;
                        }
                        output_placement = new_shard_placement;
                    } else if (
                        shard_dim_to_distribution_dim.at(new_shard_placement.dim) != static_cast<int>(i) &&
                        kEnableLogging) {
                        log_warning(
                            tt::LogOp,
                            "Duplicate tensor shard dimension {} across distribution dim {} replaced with "
                            "Replicate",
                            new_shard_placement.dim,
                            i);
                    }
                }
                result_placements[i] = output_placement;
            }
        } else if (!is_fully_replicated(topology)) {
            dim_mismatch = true;
        }
    }
    if (dim_mismatch && kEnableLogging) {
        log_warning(
            tt::LogOp,
            "Input tensors have different distribution ranks, only imputing output tensor topology with tensors that "
            "have the max distribution rank");
    }
    return {std::move(result_placements), tt::tt_metal::distributed::MeshShape(std::move(result_strides))};
}

// Checks if the MeshCoordinateRangeSet containing all coordinates in b is a subset of a.
static bool is_subset_of(const std::vector<MeshCoordinate>& a, const std::vector<MeshCoordinate>& b) {
    MeshCoordinateRangeSet a_set;
    MeshCoordinateRangeSet b_set;

    for (const auto& coord : a) {
        a_set.merge(MeshCoordinateRange(coord));
    }
    for (const auto& coord : b) {
        b_set.merge(MeshCoordinateRange(coord));
    }

    bool is_subset = false;
    for (const auto& b_range : b_set.ranges()) {
        is_subset = false;
        for (const auto& a_range : a_set.ranges()) {
            if (a_range.contains(b_range)) {
                is_subset = true;
                break;
            }
        }
        if (not is_subset) {
            return is_subset;
        }
    }
    return is_subset;
}

std::vector<MeshCoordinate> extract_tensor_coordinates_impl(
    const std::vector<std::reference_wrapper<const ttnn::Tensor>>& tensors,
    tt::tt_metal::distributed::MeshDevice* mesh_device) {
    using Tensor = ttnn::Tensor;

    // If no tensor is found, return zero coordinate
    if (tensors.empty()) {
        if (mesh_device == nullptr) {
            TT_THROW("No tensors found in tensor_args and no mesh_device provided to extract_tensor_coordinates");
        }
        return {MeshCoordinate::zero_coordinate(mesh_device->shape().dims())};
    }

    const Tensor& first_tensor = tensors.front().get();
    std::vector<ttnn::MeshCoordinate> tensor_coordinates;
    tensor_coordinates.reserve(first_tensor.device_storage().get_coords().size());
    std::transform(
        first_tensor.device_storage().get_coords().begin(),
        first_tensor.device_storage().get_coords().end(),
        std::back_inserter(tensor_coordinates),
        [](const auto& coord) { return coord; });

    // Verification Step: Assert if the tensors are placed on different coordinate ranges
    // that do not overlap.
    for (const auto& tensor_ref : tensors) {
        const Tensor& tensor = tensor_ref.get();
        if (tensor.device_storage().get_coords().size() != tensor_coordinates.size()) {
            std::vector<ttnn::MeshCoordinate> tensor_mesh_coords;
            tensor_mesh_coords.reserve(tensor.device_storage().get_coords().size());
            std::transform(
                tensor.device_storage().get_coords().begin(),
                tensor.device_storage().get_coords().end(),
                std::back_inserter(tensor_mesh_coords),
                [](const auto& coord) { return coord; });
            if (tensor_mesh_coords.size() < tensor_coordinates.size()) {
                TT_ASSERT(
                    is_subset_of(tensor_coordinates, tensor_mesh_coords),
                    "Tensors are placed on different MeshCoordinate ranges that do not intersect.");
                tensor_coordinates = std::move(tensor_mesh_coords);
            } else {
                TT_ASSERT(
                    is_subset_of(tensor_mesh_coords, tensor_coordinates),
                    "Tensors are placed on different MeshCoordinate ranges that do not intersect.");
            }
        }
    }
    return tensor_coordinates;
}

MeshCoordinateRangeSet launch_ranges_impl(
    const std::vector<std::reference_wrapper<const ttnn::Tensor>>& tensors,
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    bool uniform_storage) {
    TT_FATAL(mesh_device != nullptr, "launch_ranges_impl needs the MeshDevice the op launches on");
    // A mesh that several hosts share ([RING,RING] seam stage): every process launches on the chips it drives and
    // the co-owners launch on theirs. A tensor allocated on the whole mesh still lists every coordinate, so the remote
    // ones are dropped here; a program factory would otherwise ask for a device this process does not have.
    const bool shared_mesh = mesh_device->get_devices().size() != mesh_device->num_devices();
    MeshCoordinateRangeSet ranges;
    if (uniform_storage || tensors.empty()) {
        // Every tensor has a shard on every chip, or there is no tensor (a creation op such as prim::full or
        // RandDeviceOperation; one whose attributes restrict its output to some chips leaves the others to its program
        // factory): the op launches on the whole mesh, on a shared mesh on every chip this process owns.
        if (!shared_mesh) {
            ranges.merge(MeshCoordinateRange(mesh_device->shape()));
            return ranges;
        }
        for (const auto& coord : MeshCoordinateRange(mesh_device->shape())) {
            if (mesh_device->is_local(coord)) {
                ranges.merge(MeshCoordinateRange(coord, coord));
            }
        }
        return ranges;
    }
    for (const auto& coord : extract_tensor_coordinates_impl(tensors, mesh_device)) {
        if (!shared_mesh || mesh_device->is_local(coord)) {
            ranges.merge(MeshCoordinateRange(coord, coord));
        }
    }
    return ranges;
}

std::vector<std::uint32_t> compute_tensor_alias_signature(
    const std::vector<std::reference_wrapper<const ttnn::Tensor>>& tensors) {
    // Tensors without an allocated MeshTensor never alias: no binding can reference them.
    ttsl::SmallVector<std::pair<const tt::tt_metal::MeshTensor*, std::uint32_t>, 16> identities;
    for (std::uint32_t i = 0; i < tensors.size(); ++i) {
        const ttnn::Tensor& tensor = tensors[i].get();
        if (tensor.storage_type() == StorageType::DEVICE && tensor.is_allocated()) {
            identities.emplace_back(&tensor.mesh_tensor(), i);
        }
    }
    // Sorting by (MeshTensor, position) puts each MeshTensor's first position at the head of its run.
    std::sort(identities.begin(), identities.end());

    std::vector<std::uint32_t> signature;
    for (std::size_t run_start = 0, i = 1; i < identities.size(); ++i) {
        if (identities[i].first != identities[run_start].first) {
            run_start = i;
            continue;
        }
        if (signature.empty()) {
            signature.resize(tensors.size());
            std::iota(signature.begin(), signature.end(), 0u);
        }
        signature[identities[i].second] = identities[run_start].second;
    }
    return signature;
}

void validate_no_per_core_allocation(const ttnn::Tensor& tensor, std::string_view operation_name, size_t input_index) {
    // Ask device_local_config().sharding_args, not the MeshBuffer overload of
    // is_per_core_allocation. That overload resolves MeshBuffer::get_reference_buffer(), which
    // TT_THROWs "no local buffer found" when no shard is local -- and this runs before launch()'s
    // inactive-MeshDevice short-circuit, which exists precisely because most MeshDevice calls fail
    // there. A guard whose contract is to be inert must not be able to throw.
    // This is also the expression behind Tensor.is_per_core_allocated(), so the guard and the
    // accessor callers branch on cannot disagree about what per-core means.
    TT_FATAL(
        !tt::tt_metal::experimental::per_core_allocation::is_per_core_allocation(
            tensor.mesh_buffer().device_local_config().sharding_args),
        "{}: tensor {} is per-core allocated, but this operation has not opted in to per-core "
        "allocation. Ops address a buffer by a single L1 address, so a per-core buffer would be read as "
        "though every core shared the first core's allocation (#51354). If the operation resolves "
        "per-core addresses, declare `static constexpr bool supports_per_core_allocation = true` on it; "
        "otherwise build the tensor with a lockstep memory config. Memory config: {}",
        operation_name,
        input_index,
        tensor.memory_config());
}

}  // namespace ttnn::device_operation::detail
