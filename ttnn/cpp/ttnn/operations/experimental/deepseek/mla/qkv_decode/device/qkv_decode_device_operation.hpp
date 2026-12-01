// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "qkv_decode_device_operation_types.hpp"

namespace ttnn::operations::experimental::deepseek::mla::qkv_decode {

struct QkvDecodeDeviceOperation {
    using operation_attributes_t = qkv_decode::operation_attributes_t;
    using tensor_args_t = qkv_decode::tensor_args_t;
    using spec_return_value_t = qkv_decode::spec_return_value_t;
    using tensor_return_value_t = qkv_decode::tensor_return_value_t;

    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::deepseek::mla::qkv_decode
