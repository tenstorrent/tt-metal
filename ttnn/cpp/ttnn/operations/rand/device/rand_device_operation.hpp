// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tuple>
#include <variant>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/distributed/tensor_topology.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::operations::rand {

struct RandDeviceOperation {
    struct operation_attributes_t {
        const ttnn::Shape shape;
        DataType dtype;
        Layout layout;
        const MemoryConfig memory_config;
        MeshDevice* device;
        const float lower_bound;
        const float upper_bound;
        uint32_t seed;
        ttsl::SmallVector<bool> mesh_dim_is_sharded;
        std::optional<tt::tt_metal::TensorTopology> tensor_topology;
        std::optional<std::vector<ttnn::MeshCoordinate>> restricted_mesh_coords;

        // Cache key. Seed, bounds, and topology-dependent seed mapping are dynamic and are re-applied per dispatch
        // via override_runtime_arguments. A restricted coordinate set changes which devices have programs, so it is
        // structural and must be included. `device` must be FIRST:
        // rand has no input tensor, so the framework discovers the mesh device via
        // get_first_object_of_type over attribute_values(), whose tuple path inspects only element 0.
        static constexpr auto attribute_names =
            std::forward_as_tuple("device", "shape", "dtype", "layout", "memory_config", "restricted_mesh_coords");
        auto attribute_values() const {
            return std::forward_as_tuple(device, shape, dtype, layout, memory_config, restricted_mesh_coords);
        }
    };

    struct tensor_args_t {};

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct RandProgramFactory {
        // The devices' programs differ only in the compute kernel's per-core seeds (offset by the device's shard
        // index), so each range runs one program with those seeds as per-device run args.
        static constexpr bool uses_per_device_run_args = true;

        static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);

        // Re-applies the hash-excluded seeds and bounds, and the output binding, once per range on every cache hit.
        static ttnn::device_operation::RangeRunArgs override_runtime_arguments(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output,
            const ttnn::MeshCoordinateRange& range);
    };
    using program_factory_t = std::variant<RandProgramFactory>;

    static void validate_inputs(const operation_attributes_t& attributes, const tensor_args_t& tensor_args);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::rand

namespace ttnn::prim {
// lower_bound and upper_bound are inclusive, dtype-representable output bounds
// selected by the caller from the public half-open interval.
ttnn::operations::rand::RandDeviceOperation::tensor_return_value_t uniform(
    const ttnn::Shape& shape,
    DataType dtype,
    Layout layout,
    const MemoryConfig& memory_config,
    MeshDevice& device,
    float lower_bound,
    float upper_bound,
    uint32_t seed,
    ttsl::SmallVector<bool> mesh_dim_is_sharded = {},
    std::optional<tt::tt_metal::TensorTopology> tensor_topology = std::nullopt);
}  // namespace ttnn::prim
