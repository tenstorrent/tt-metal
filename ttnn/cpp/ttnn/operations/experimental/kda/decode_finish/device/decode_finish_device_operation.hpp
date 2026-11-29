// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include "decode_finish_program_factory.hpp"
#include "decode_finish_device_operation_types.hpp"

namespace ttnn::experimental::prim {

struct DecodeFinishDeviceOperation {
    using operation_attributes_t = DecodeFinishParams;
    using tensor_args_t = DecodeFinishTensorArgs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<DecodeFinishProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {
Tensor kda_decode_finish(const Tensor& o, const Tensor& fg, const Tensor& o_norm, uint32_t heads, float eps);
}  // namespace ttnn::prim
