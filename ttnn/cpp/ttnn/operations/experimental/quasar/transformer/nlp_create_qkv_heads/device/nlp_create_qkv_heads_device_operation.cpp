// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/transformer/nlp_create_qkv_heads/device/nlp_create_qkv_heads_device_operation.hpp"

#include <tt-metalium/constants.hpp>
#include <cstdint>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::prim::qsr {

using namespace tt::tt_metal;

void NlpCreateQkvHeadsDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args;

    TT_FATAL(
        input_tensor.storage_type() == StorageType::DEVICE,
        "quasar nlp_create_qkv_heads: input tensor must be on device");
    TT_FATAL(
        input_tensor.buffer() != nullptr,
        "quasar nlp_create_qkv_heads: input tensor must be allocated in a device buffer");
    TT_FATAL(
        input_tensor.dtype() == DataType::BFLOAT16,
        "quasar nlp_create_qkv_heads: input dtype must be BFLOAT16 but got {}",
        input_tensor.dtype());
    TT_FATAL(
        input_tensor.layout() == Layout::TILE,
        "quasar nlp_create_qkv_heads: input layout must be TILE but got {}",
        input_tensor.layout());
    const auto& tile = input_tensor.tensor_spec().tile();
    TT_FATAL(
        tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH,
        "quasar nlp_create_qkv_heads: input tile must be {}x{} but got {}x{}",
        tt::constants::TILE_HEIGHT,
        tt::constants::TILE_WIDTH,
        tile.get_height(),
        tile.get_width());
    TT_FATAL(
        input_tensor.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "quasar nlp_create_qkv_heads: input memory layout must be INTERLEAVED but got {}",
        input_tensor.memory_config().memory_layout());
    TT_FATAL(
        args.output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "quasar nlp_create_qkv_heads: output memory layout must be INTERLEAVED but got {}",
        args.output_mem_config.memory_layout());

    const auto& logical_shape = input_tensor.logical_shape();
    const auto& padded_shape = input_tensor.padded_shape();
    const auto rank = logical_shape.rank();
    TT_FATAL(
        (rank == 4 && logical_shape[0] == 1 && logical_shape[1] == 1) || (rank == 3 && logical_shape[0] == 1),
        "quasar nlp_create_qkv_heads: input must be [1, 1, S, C] or [1, S, C] but got {}",
        logical_shape);
    TT_FATAL(
        logical_shape[rank - 1] == padded_shape[rank - 1],
        "quasar nlp_create_qkv_heads: input width ({}) must be a multiple of {}",
        logical_shape[rank - 1],
        tt::constants::TILE_WIDTH);
    TT_FATAL(
        args.num_kv_heads == args.num_q_heads || args.num_kv_heads == 0,
        "quasar nlp_create_qkv_heads: num_kv_heads ({}) must equal num_heads ({}) or be 0",
        args.num_kv_heads,
        args.num_q_heads);
    TT_FATAL(
        args.head_dim % tt::constants::TILE_WIDTH == 0,
        "quasar nlp_create_qkv_heads: head_dim ({}) must be a multiple of {}",
        args.head_dim,
        tt::constants::TILE_WIDTH);
    TT_FATAL(
        padded_shape[rank - 1] == (args.num_q_heads + 2 * args.num_kv_heads) * args.head_dim,
        "quasar nlp_create_qkv_heads: input width ({}) must equal (num_heads + 2 * num_kv_heads) * head_dim ({})",
        padded_shape[rank - 1],
        (args.num_q_heads + 2 * args.num_kv_heads) * args.head_dim);
}

NlpCreateQkvHeadsDeviceOperation::spec_return_value_t NlpCreateQkvHeadsDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args;
    const auto& input_shape = input_tensor.logical_shape();
    const std::uint32_t sequence_length = input_shape[input_shape.rank() - 2];

    const TensorLayout layout(input_tensor.dtype(), PageConfig(Layout::TILE), args.output_mem_config);
    const Shape q_output_shape({1, args.num_q_heads, sequence_length, args.head_dim});
    const Shape kv_output_shape({1, args.num_kv_heads, sequence_length, args.head_dim});

    return {
        TensorSpec(q_output_shape, layout), TensorSpec(kv_output_shape, layout), TensorSpec(kv_output_shape, layout)};
}

NlpCreateQkvHeadsDeviceOperation::tensor_return_value_t NlpCreateQkvHeadsDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto output_specs = compute_output_specs(operation_attributes, tensor_args);
    return {
        create_device_tensor(std::get<0>(output_specs), tensor_args.device()),
        create_device_tensor(std::get<1>(output_specs), tensor_args.device()),
        create_device_tensor(std::get<2>(output_specs), tensor_args.device()),
    };
}

std::tuple<Tensor, Tensor, Tensor> nlp_create_qkv_heads(
    const Tensor& input_tensor,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    const std::optional<MemoryConfig>& memory_config) {
    return ttnn::device_operation::launch<NlpCreateQkvHeadsDeviceOperation>(
        NlpCreateQkvHeadsParams{
            .num_q_heads = num_q_heads,
            .num_kv_heads = num_kv_heads,
            .head_dim = head_dim,
            .output_mem_config = memory_config.value_or(input_tensor.memory_config())},
        input_tensor);
}

}  // namespace ttnn::prim::qsr
