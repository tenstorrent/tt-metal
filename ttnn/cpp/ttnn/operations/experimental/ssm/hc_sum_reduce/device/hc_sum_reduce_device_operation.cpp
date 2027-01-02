// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "hc_sum_reduce_device_operation.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {
void HCSumReduceDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    using namespace tt::constants;
    const auto& input_tensor_a = tensor_args.input;
    TT_FATAL((input_tensor_a.layout() == Layout::TILE), "Inputs to ssm_1d_sum_reduce must be tilized");
    // The kernels size and index every input tile as 32x32.
    const auto tile_shape = input_tensor_a.tensor_spec().tile().get_tile_shape();
    TT_FATAL(
        tile_shape[0] == TILE_HEIGHT && tile_shape[1] == TILE_WIDTH,
        "ssm_1d_sum_reduce supports only {}x{} tiles, but the input has a {}x{} tile",
        TILE_HEIGHT,
        TILE_WIDTH,
        tile_shape[0],
        tile_shape[1]);

    // TODO: Uplift to support mixed precision
    TT_FATAL(
        input_tensor_a.storage_type() == StorageType::DEVICE, "Operands to ssm_1d_sum_reduce need to be on device!");
    TT_FATAL(input_tensor_a.is_allocated(), "Operands to ssm_1d_sum_reduce need to be allocated in buffers on device!");

    TT_FATAL(
        input_tensor_a.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "Unsupported memory layout for input a!");
    TT_FATAL(
        input_tensor_a.dtype() == tt::tt_metal::DataType::BFLOAT16 ||
            input_tensor_a.dtype() == tt::tt_metal::DataType::BFLOAT8_B,
        "Unsupported data format for input a!");

    TT_FATAL(
        args.memory_config.memory_layout() == TensorMemoryLayout::INTERLEAVED, "Unsupported memory layout for output!");
    TT_FATAL(
        args.dtype == tt::tt_metal::DataType::BFLOAT16 || args.dtype == tt::tt_metal::DataType::BFLOAT8_B,
        "Unsupported data format for output!");

    constexpr uint32_t latent = 32;
    const auto& ashape = input_tensor_a.padded_shape();
    TT_FATAL((ashape[0] == 1 and ashape[1] == 1), "Dim 1 and 2 are expected to be 1 in input a!");
    TT_FATAL((ashape[2] % TILE_HEIGHT == 0), "Batch size must be divisible by 32 for input a!");
    TT_FATAL((ashape[3] % TILE_WIDTH == 0), "Final dim must be a multiple of 32!");
    TT_FATAL(((ashape[3] / TILE_WIDTH) % latent == 0), "Final dim/TILE_SIZE must be a multiple of latent size!");
}

tt::tt_metal::TensorSpec HCSumReduceDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    constexpr uint32_t latent = 32;
    const auto& input_tensor_a = tensor_args.input;
    const auto& logical_shape = input_tensor_a.logical_shape();
    const auto& padded_shape = input_tensor_a.padded_shape();
    Shape output_shape({logical_shape[0], logical_shape[1], logical_shape[2], padded_shape[3] / latent});
    return tt::tt_metal::TensorSpec(
        output_shape, TensorLayout(args.dtype, PageConfig(Layout::TILE), args.memory_config));
}

Tensor HCSumReduceDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.input.device());
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor hc_sum_reduce(
    const Tensor& input,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<DataType> dtype,
    std::optional<tt::tt_metal::MathFidelity> math_fidelity) {
    using OperationType = ttnn::experimental::prim::HCSumReduceDeviceOperation;

    auto operation_attributes = OperationType::operation_attributes_t{
        .memory_config = memory_config.value_or(input.memory_config()),
        .dtype = dtype.value_or(input.dtype()),
        .math_fidelity = math_fidelity.value_or(tt::tt_metal::MathFidelity::HiFi4),
    };
    auto tensor_args = OperationType::tensor_args_t{.input = input};

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
