// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>
#include "ct2_sub_conv0_dw0_device_operation_types.hpp"
#include "ct2_sub_conv0_dw0_program_factory.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

struct Ct2SubConv0Dw0DeviceOperation {
    using operation_attributes_t = Ct2SubConv0Dw0Params;
    using tensor_args_t = Ct2SubConv0Dw0Inputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2SubConv0Dw0ProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor ct2_sub_conv0_dw0(
    const Tensor& input,
    const Tensor& lengths,
    const Tensor& w0_mat,
    const Tensor& w1_packed,
    const Tensor& e_sel,
    const Tensor& pw0_w,
    const Tensor& pw0_b,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    const tt::tt_metal::MemoryConfig& output_mem_config);

}  // namespace ttnn::prim
