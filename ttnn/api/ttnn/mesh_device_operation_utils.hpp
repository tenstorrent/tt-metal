// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <optional>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/utils/program_cache.hpp>
#include <tt_stl/concepts.hpp>
#include <tt_stl/overloaded.hpp>
#include <tt_stl/reflection.hpp>

#include "ttnn/core.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/operation_concepts.hpp"
#include "ttnn/device_operation_detail.hpp"

namespace ttnn::device_operation::mesh_device_operation_utils {

template <typename T>
using AdaptedCachedMeshWorkload = tt::tt_metal::program_cache::detail::AdaptedCachedMeshWorkload<T>;

template <typename OperationAttributes, typename TensorArgs>
ttnn::MeshDevice* get_mesh_device(const OperationAttributes& operation_attributes, const TensorArgs& tensor_args) {
    ttnn::MeshDevice* mesh_device;
    auto first_tensor = ttsl::reflection::get_first_object_of_type<Tensor>(tensor_args);
    // Try to get the mesh device from the first tensor
    if (first_tensor.has_value()) [[likely]] {
        mesh_device = first_tensor.value().device();
    } else {
        // If no tensor is found, try to get the mesh device from the operation attributes
        auto mesh_device_opt = ttsl::reflection::get_first_object_of_type<ttnn::MeshDevice*>(operation_attributes);
        if (mesh_device_opt.has_value()) [[likely]] {
            mesh_device = mesh_device_opt.value();
        } else {
            TT_THROW("No mesh device found in operation attributes or tensor args");
        }
    }

    return mesh_device;
}

// Returns true if all tensors have uniform storage, false otherwise.
template <typename TensorArgs>
bool all_tensors_have_uniform_storage(const TensorArgs& tensor_args) {
    bool uniform_storage = true;
    ttsl::reflection::visit_object_of_type<Tensor>(
        [&](const Tensor& tensor) { uniform_storage &= tensor.device_storage().is_uniform_storage(); }, tensor_args);
    return uniform_storage;
}

// Filters shards from `tensor_return_value` that are in `tensor_coordinates`.
// Returns a new TensorReturnValue with filtered coordinates (immutable operation).
template <typename TensorReturnValue>
TensorReturnValue filter_tensor_shards(
    const std::vector<ttnn::MeshCoordinate>& tensor_coordinates, const TensorReturnValue& tensor_return_value) {
    return ttsl::reflection::transform_object_of_type<Tensor>(
        [&](const Tensor& tensor) -> Tensor {
            const auto& old_storage = tensor.device_storage();

            // Build filtered coords list
            std::vector<ttnn::MeshCoordinate> filtered_coords;
            filtered_coords.reserve(tensor_coordinates.size());

            auto coord_it = tensor_coordinates.cbegin();
            auto storage_it = old_storage.get_coords().begin();
            while (coord_it != tensor_coordinates.end() && storage_it != old_storage.get_coords().end()) {
                if (*storage_it == *coord_it) {
                    filtered_coords.push_back(*storage_it);
                    ++coord_it;
                    ++storage_it;
                } else {
                    ++storage_it;
                }
            }

            // Create new storage with filtered coords, sharing the device memory
            return Tensor(ttnn::DeviceStorage(old_storage, std::move(filtered_coords)));
        },
        tensor_return_value);
}

// Every Tensor leaf of `tensor_args`, in reflection order.
template <typename TensorArgs>
std::vector<std::reference_wrapper<const Tensor>> collect_tensors(const TensorArgs& tensor_args) {
    std::vector<std::reference_wrapper<const Tensor>> tensors;
    ttsl::reflection::visit_object_of_type<Tensor>(
        [&tensors](const Tensor& t) { tensors.push_back(std::cref(t)); }, tensor_args);
    return tensors;
}

// Verifies all tensors span the same set of coordinates, and returns them in a vector.
// If no tensors are found, returns zero coordinate.
// This template extracts tensors and delegates to the non-template implementation
// in device_operation_detail.cpp to reduce per-operation template instantiation cost.
template <typename TensorArgs>
std::vector<ttnn::MeshCoordinate> extract_tensor_coordinates(
    const TensorArgs& tensor_args, ttnn::MeshDevice* mesh_device = nullptr) {
    return ttnn::device_operation::detail::extract_tensor_coordinates_impl(collect_tensors(tensor_args), mesh_device);
}

// The mesh ranges a launch creates programs on (see detail::launch_ranges_impl). Unlike extract_tensor_coordinates,
// which is global, this keeps only the chips this process owns when several hosts share the mesh.
template <typename TensorArgs>
ttnn::MeshCoordinateRangeSet launch_ranges(const TensorArgs& tensor_args, ttnn::MeshDevice* mesh_device) {
    return ttnn::device_operation::detail::launch_ranges_impl(
        collect_tensors(tensor_args), mesh_device, all_tensors_have_uniform_storage(tensor_args));
}

// Tracks all programs in `workload` and returns true if any program was hooked.
inline bool track_workload(tt::tt_metal::distributed::MeshWorkload& workload, ttnn::MeshDevice* mesh_device) {
    bool hook_program = false;
    for (auto& [_, program] : workload.get_programs()) {
        tt::tt_metal::GraphTracker::instance().track_program(&program, mesh_device);
        hook_program |= tt::tt_metal::GraphTracker::instance().hook_program(&program);
    }
    return hook_program;
}

// Applies override_runtime_arguments in a uniform way across different program factory interfaces because
// we have many different program factory interfaces we're currently supporting.
template <
    ProgramFactoryConcept ProgramFactory,
    typename OperationAttributes,
    typename TensorArgs,
    typename TensorReturnValue>
void apply_override_runtime_arguments(
    const ProgramFactory& factory,
    tt::tt_metal::Program& program,
    typename ProgramFactory::shared_variables_t& shared_vars,
    const OperationAttributes& attrs,
    const ttnn::MeshCoordinate& /*coord*/,
    const TensorArgs& tensor_args,
    TensorReturnValue& return_value) {
    if constexpr (requires {
                      typename ProgramFactory::cached_program_t;
                      factory.override_runtime_arguments(
                          std::declval<typename ProgramFactory::cached_program_t&>(), attrs, tensor_args, return_value);
                  }) {
        // Proxy references to `program` and `shared_vars` as a `CachedProgram` object.
        auto cached_program_proxy = ProgramFactory::cached_program_t::proxy(program, shared_vars);
        factory.override_runtime_arguments(cached_program_proxy, attrs, tensor_args, return_value);
    } else {
        factory.override_runtime_arguments(program, shared_vars, attrs, tensor_args, return_value);
    }
}

namespace detail {
template <typename T>
inline constexpr bool is_optional_v = false;
template <typename T>
inline constexpr bool is_optional_v<std::optional<T>> = true;
template <typename T>
inline constexpr bool is_range_v = false;
template <typename T>
inline constexpr bool is_range_v<std::vector<T>> = true;
template <typename T, size_t N>
inline constexpr bool is_range_v<std::array<T, N>> = true;
template <typename T>
inline constexpr bool is_tuple_v = false;
template <typename... Ts>
inline constexpr bool is_tuple_v<std::tuple<Ts...>> = true;
}  // namespace detail

/// Calls `callback` with each tensor that `object` holds under a std::optional, such as a preallocated output: an
/// optional tensor (const or not), or every tensor of an optional array, tuple or struct of tensors.
template <typename T, typename Callback>
void for_each_optional_tensor(const T& object, Callback&& callback) {
    using U = std::decay_t<T>;
    if constexpr (detail::is_optional_v<U>) {
        if (object.has_value()) {
            ttsl::reflection::visit_object_of_type<Tensor>(callback, *object);
        }
    } else if constexpr (std::same_as<U, Tensor>) {
        // A required tensor, such as an in-place input.
    } else if constexpr (detail::is_range_v<U>) {
        for (const auto& element : object) {
            for_each_optional_tensor(element, callback);
        }
    } else if constexpr (detail::is_tuple_v<U>) {
        std::apply(
            [&callback](const auto&... elements) { (for_each_optional_tensor(elements, callback), ...); }, object);
    } else if constexpr (requires { U::attribute_names; }) {
        for_each_optional_tensor(object.attribute_values(), callback);
    } else if constexpr (ttsl::concepts::Reflectable<U>) {
        reflect::for_each([&](auto I) { for_each_optional_tensor(reflect::get<I>(object), callback); }, object);
    }
}

/**
 * Returns the tensors the default output topology is computed from: `input_tensors` without a preallocated output.
 *
 * A preallocated output's topology describes the tensor it was allocated as, not the data the op writes into it. Ops
 * take a preallocated output as an optional argument, since they allocate one when it is absent, so it is recognized
 * as an optional tensor that shares an output's buffer. An in-place input shares the buffer too, and is kept: either it
 * is a required argument, or another argument also holds that buffer, as `ttnn.add(a, b, output_tensor=b)` passes `b`
 * as both the optional second input and the optional output.
 *
 * `input_tensors` must reference `tensor_args`' own tensors: preallocated outputs are matched by address.
 */
template <typename TensorArgs, typename TensorReturnValue>
std::vector<std::reference_wrapper<const Tensor>> topology_source_tensors(
    const TensorArgs& tensor_args,
    const std::vector<std::reference_wrapper<const Tensor>>& input_tensors,
    const TensorReturnValue& tensor_return_value) {
    std::unordered_set<const tt::tt_metal::Buffer*> output_buffers;
    ttsl::reflection::visit_object_of_type<Tensor>(
        [&output_buffers](const Tensor& t) {
            if (is_device_tensor(t) && t.is_allocated()) {
                output_buffers.insert(t.buffer());
            }
        },
        tensor_return_value);

    // How many arguments hold each output buffer: one held twice is also an input.
    std::unordered_map<const tt::tt_metal::Buffer*, size_t> output_buffer_uses;
    for (const auto& tensor : input_tensors) {
        const Tensor& t = tensor.get();
        if (is_device_tensor(t) && t.is_allocated() && output_buffers.contains(t.buffer())) {
            ++output_buffer_uses[t.buffer()];
        }
    }
    std::unordered_set<const Tensor*> preallocated_outputs;
    for_each_optional_tensor(tensor_args, [&](const Tensor& t) {
        if (is_device_tensor(t) && t.is_allocated() && output_buffer_uses.contains(t.buffer()) &&
            output_buffer_uses.at(t.buffer()) == 1) {
            preallocated_outputs.insert(&t);
        }
    });
    if (preallocated_outputs.empty()) {
        return input_tensors;
    }

    std::vector<std::reference_wrapper<const Tensor>> sources;
    for (const auto& tensor : input_tensors) {
        if (!preallocated_outputs.contains(&tensor.get())) {
            sources.push_back(tensor);
        }
    }
    // An op given only its output has nothing else to take the topology from.
    return sources.empty() ? input_tensors : sources;
}

/**
 * Update output tensor topologies with either custom topologies or imputed defaults.
 *
 * @param tensor_return_value The output tensor(s) to update (mutated in place).
 * @param input_tensors The tensors the default topology is computed from (see topology_source_tensors).
 * @param custom_topologies Optional custom topologies from the operation (empty if none provided).
 */
template <typename TensorReturnValue>
void update_output_tensor_topologies(
    TensorReturnValue& tensor_return_value,
    const std::vector<std::reference_wrapper<const Tensor>>& input_tensors,
    std::vector<tt::tt_metal::TensorTopology> custom_topologies) {
    std::vector<std::reference_wrapper<Tensor>> output_tensors;
    ttsl::reflection::update_object_of_type<Tensor>(
        [&output_tensors](Tensor& t) { output_tensors.push_back(std::ref(t)); }, tensor_return_value);

    if (!custom_topologies.empty()) {
        TT_FATAL(
            custom_topologies.size() == output_tensors.size(),
            "Number of custom topologies ({}) does not match number of output tensors ({})",
            custom_topologies.size(),
            output_tensors.size());

        for (auto i = 0ul; i < custom_topologies.size(); i++) {
            output_tensors[i].get().update_tensor_topology(custom_topologies[i]);
        }
    } else {
        auto output_topology_result =
            ttnn::device_operation::detail::compute_output_placements_and_shape(input_tensors);
        // An output's buffer spans the whole mesh, but its data lies on the devices of the inputs it was computed from.
        // When the inputs give no single list (see compute_output_mesh_coords), it keeps its own.
        const auto input_mesh_coords =
            ttnn::device_operation::detail::compute_output_mesh_coords(input_tensors, output_topology_result.second);

        for (auto& tensor : output_tensors) {
            auto topology = tt::tt_metal::TensorTopology(
                output_topology_result.second,
                output_topology_result.first,
                input_mesh_coords.value_or(tensor.get().tensor_topology().mesh_coords()));
            tensor.get().update_tensor_topology(topology);
        }
    }
}

}  // namespace ttnn::device_operation::mesh_device_operation_utils
