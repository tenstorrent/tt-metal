// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "ttnn/distributed/types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/core.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/workload_descriptor.hpp>

namespace ttnn::operations::ccl {

// Untilizes only the 32-row blocks of a TILE expert output that all_to_all_combine will read; every other row of the
// ROW_MAJOR output is left unwritten.
struct AllToAllCombineUntilizeDeviceOperation {
    struct operation_attributes_t {
        const MemoryConfig output_mem_config;
        const uint32_t num_width_chunks;
        const CoreRangeSet worker_core_range_set;
        static constexpr auto attribute_names =
            std::forward_as_tuple("output_mem_config", "num_width_chunks", "worker_core_range_set");
        auto attribute_values() const {
            return std::forward_as_tuple(output_mem_config, num_width_chunks, worker_core_range_set);
        };
    };
    struct tensor_args_t {
        const ttnn::Tensor input_tensor;
        const ttnn::Tensor mapping_tensor;
        const ttnn::Tensor metadata_tensor;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;

    using tensor_return_value_t = ttnn::Tensor;

    struct HitBlocks {
        // One program per mesh coordinate: the lookup of this device's experts depends on its linearized index.
        static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);
    };

    using program_factory_t = std::variant<HitBlocks>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};
}  // namespace ttnn::operations::ccl

namespace ttnn::prim {
ttnn::Tensor all_to_all_combine_untilize(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& expert_mapping_tensor,
    const ttnn::Tensor& expert_metadata_tensor,
    const ttnn::MemoryConfig& memory_config,
    uint32_t num_width_chunks,
    const CoreRangeSet& worker_core_range_set);
}  // namespace ttnn::prim
