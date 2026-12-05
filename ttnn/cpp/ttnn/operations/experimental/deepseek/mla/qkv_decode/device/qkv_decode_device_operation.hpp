// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include <variant>

#include "ttnn/distributed/types.hpp"

#include "ttnn/tensor/tensor.hpp"
#include "qkv_decode_device_operation_types.hpp"

namespace ttnn::operations::experimental::deepseek::mla::qkv_decode {

struct QkvDecodeDeviceOperation {
    using operation_attributes_t = qkv_decode::operation_attributes_t;
    using tensor_args_t = qkv_decode::tensor_args_t;
    using spec_return_value_t = qkv_decode::spec_return_value_t;
    using tensor_return_value_t = qkv_decode::tensor_return_value_t;

    // One program per chip coordinate: the fused indexer's fabric gather (idx_gather) depends on the chip's ring
    // position and fabric neighbours, and needs a cross-chip semaphore; without it every chip runs the same program.
    struct WorkloadFactory {
        static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);
    };
    using program_factory_t = std::variant<WorkloadFactory>;
    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return WorkloadFactory{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::deepseek::mla::qkv_decode
