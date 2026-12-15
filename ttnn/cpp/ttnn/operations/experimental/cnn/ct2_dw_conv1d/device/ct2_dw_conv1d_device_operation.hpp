// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "ct2_dw_conv1d_device_operation_types.hpp"
#include "ct2_dw_conv1d_program_factory.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

struct Ct2DwConv1dDeviceOperation {
    using operation_attributes_t = Ct2DwConv1dParams;
    using tensor_args_t = Ct2DwConv1dInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2DwConv1dProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor ct2_dw_conv1d(
    const Tensor& input,
    const Tensor& weight_packed,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t kernel_size,
    bool apply_silu,
    bool out_bfp8,
    const tt::tt_metal::MemoryConfig& output_mem_config);

}  // namespace ttnn::prim
