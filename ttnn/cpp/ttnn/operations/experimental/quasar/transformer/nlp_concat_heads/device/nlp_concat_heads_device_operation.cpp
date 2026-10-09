// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/transformer/nlp_concat_heads/device/nlp_concat_heads_device_operation.hpp"

#include <tt-metalium/constants.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::prim::qsr {

using namespace tt::tt_metal;

void NlpConcatHeadsDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args;

    TT_FATAL(
        input_tensor.storage_type() == StorageType::DEVICE, "quasar nlp_concat_heads: input tensor must be on device");
    TT_FATAL(
        input_tensor.buffer() != nullptr, "quasar nlp_concat_heads: input tensor must be allocated in a device buffer");
    TT_FATAL(
        input_tensor.dtype() == DataType::BFLOAT16,
        "quasar nlp_concat_heads: input dtype must be BFLOAT16 but got {}",
        input_tensor.dtype());
    TT_FATAL(
        input_tensor.layout() == Layout::TILE,
        "quasar nlp_concat_heads: input layout must be TILE but got {}",
        input_tensor.layout());
    const auto& tile = input_tensor.tensor_spec().tile();
    TT_FATAL(
        tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH,
        "quasar nlp_concat_heads: input tile must be {}x{} but got {}x{}",
        tt::constants::TILE_HEIGHT,
        tt::constants::TILE_WIDTH,
        tile.get_height(),
        tile.get_width());
    TT_FATAL(
        input_tensor.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "quasar nlp_concat_heads: input memory layout must be INTERLEAVED but got {}",
        input_tensor.memory_config().memory_layout());
    TT_FATAL(
        args.output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "quasar nlp_concat_heads: output memory layout must be INTERLEAVED but got {}",
        args.output_mem_config.memory_layout());

    const auto& logical_shape = input_tensor.logical_shape();
    const auto& padded_shape = input_tensor.padded_shape();
    TT_FATAL(
        logical_shape.rank() == 4,
        "quasar nlp_concat_heads: input must be 4-D [B, H, S, D] but got rank {}",
        logical_shape.rank());
    TT_FATAL(logical_shape[0] == 1, "quasar nlp_concat_heads: batch must be 1 but got {}", logical_shape[0]);
    TT_FATAL(
        logical_shape[3] % tt::constants::TILE_WIDTH == 0,
        "quasar nlp_concat_heads: head_dim ({}) must be a multiple of {}",
        logical_shape[3],
        tt::constants::TILE_WIDTH);
    TT_FATAL(
        padded_shape[2] % tt::constants::TILE_HEIGHT == 0,
        "quasar nlp_concat_heads: padded sequence length ({}) must be a multiple of {}",
        padded_shape[2],
        tt::constants::TILE_HEIGHT);
}

NlpConcatHeadsDeviceOperation::spec_return_value_t NlpConcatHeadsDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args;
    const auto& input_shape = input_tensor.logical_shape();

    Shape output_shape({input_shape[0], 1, input_shape[2], input_shape[1] * input_shape[3]});

    return TensorSpec(
        output_shape, TensorLayout(input_tensor.dtype(), PageConfig(Layout::TILE), args.output_mem_config));
}

NlpConcatHeadsDeviceOperation::tensor_return_value_t NlpConcatHeadsDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.device());
}

Tensor nlp_concat_heads(const Tensor& input_tensor, const std::optional<MemoryConfig>& memory_config) {
    return ttnn::device_operation::launch<NlpConcatHeadsDeviceOperation>(
        NlpConcatHeadsParams{.output_mem_config = memory_config.value_or(input_tensor.memory_config())}, input_tensor);
}

}  // namespace ttnn::prim::qsr
