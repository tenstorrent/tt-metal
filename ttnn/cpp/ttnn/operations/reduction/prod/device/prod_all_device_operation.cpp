// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "prod_all_device_operation.hpp"
#include "prod_compute_config.hpp"
#include "ttnn/operations/reduction/reduce_op_validation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::prim {
void ProdAllDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    ttnn::prim::validate_reduce_op_default_tile(tensor_args.input, "Prod", "the input");
    const auto& input = tensor_args.input;

    TT_FATAL(
        input.storage_type() == ttnn::StorageType::DEVICE,
        "Operands need to be on device! Got storage type: {}",
        input.storage_type());
    TT_FATAL(input.is_allocated(), "Operands need to be allocated in buffers on device!");
    TT_FATAL(
        input.layout() == tt::tt_metal::Layout::TILE, "Input Layout must be tilized, got layout: {}", input.layout());
    TT_FATAL(
        input.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
        "Memory layout must be INTERLEAVED, got: {}",
        input.memory_config().memory_layout());
    TT_FATAL(
        input.dtype() == tt::tt_metal::DataType::BFLOAT16 || input.dtype() == tt::tt_metal::DataType::FLOAT32 ||
            input.dtype() == tt::tt_metal::DataType::BFLOAT8_B || input.dtype() == tt::tt_metal::DataType::BFLOAT4_B,
        "Error - unsupported data type for prod, expected BFLOAT16, FLOAT32, BFLOAT8_B or BFLOAT4_B but got {}.",
        input.dtype());
    validate_prod_numerics(input, args.compute_kernel_config, args.fast_and_approximate_mode);
}

ProdAllDeviceOperation::spec_return_value_t ProdAllDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input = tensor_args.input;
    // The per-element partial products leave DEST at its width and are folded on the host.
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({1, 1, 1, input.tensor_spec().tile().get_tile_hw()}),
        tt::tt_metal::TensorLayout(
            args.compute_kernel_config.fp32_dest_acc_en ? tt::tt_metal::DataType::FLOAT32
                                                        : tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            args.output_mem_config));
}

ProdAllDeviceOperation::tensor_return_value_t ProdAllDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.input.device());
}

ttnn::Tensor prod_all(
    const ttnn::Tensor& input,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    bool fast_and_approximate_mode) {
    using OperationType = ProdAllDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .output_mem_config = output_mem_config,
            .compute_kernel_config = prod_compute_kernel_config(input.device()->arch(), compute_kernel_config),
            .fast_and_approximate_mode = fast_and_approximate_mode},
        OperationType::tensor_args_t{.input = input});
}

}  // namespace ttnn::prim
