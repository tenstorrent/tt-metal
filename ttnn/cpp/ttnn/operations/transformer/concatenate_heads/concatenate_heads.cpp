// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "concatenate_heads.hpp"

#include "ttnn/operations/experimental/transformer/nlp_concat_heads/device/nlp_concat_heads_device_operation.hpp"
#include "ttnn/operations/data_movement/squeeze/squeeze.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

using namespace tt::tt_metal;

namespace ttnn::transformer {

ttnn::Tensor concatenate_heads(
    const Tensor& input_tensor, const std::optional<MemoryConfig>& memory_config, bool runtime_rows) {
    // Additional validation for concatenate_heads wrapper
    const auto& input_logical_shape = input_tensor.logical_shape();
    const auto head_size = input_logical_shape[-1];
    const auto padded_head_size = input_tensor.padded_shape()[-1];

    TT_FATAL(input_logical_shape.rank() == 4, "Input tensor must have rank 4. Shape: {}", input_logical_shape);

    TT_FATAL(
        head_size % ttnn::types::TILE_SIZE == 0,
        "Head size must be a multiple of {} but was found to be {}. Update the matmul that uses the output of this "
        "operation to include padding in the weights.",
        ttnn::types::TILE_SIZE,
        head_size);

    TT_FATAL(
        padded_head_size - head_size == 0,
        "Head size ({}) cannot have tile padding. Ensure that the head size is not padded.",
        head_size);

    // The sharded program path only supports sharded-to-sharded operation.
    // When input is sharded but output is interleaved, fall back to the interleaved path
    // by converting the input to DRAM/L1 interleaved first.
    const auto& resolved_mem_config = memory_config.value_or(input_tensor.memory_config());
    const auto& actual_input =
        (input_tensor.is_sharded() && !resolved_mem_config.is_sharded())
            ? ttnn::to_memory_config(
                  input_tensor, MemoryConfig{TensorMemoryLayout::INTERLEAVED, resolved_mem_config.buffer_type()})
            : input_tensor;

    if (actual_input.logical_volume() == 0) [[unlikely]] {
        // The sharded program derives its output shard shape from nonempty input tiles.
        TT_FATAL(!actual_input.is_sharded(), "Empty concatenate_heads requires an interleaved output");
        using Op = ttnn::experimental::prim::NLPConcatHeadsDeviceOperation;
        const Op::operation_attributes_t args{.output_mem_config = resolved_mem_config, .runtime_rows = runtime_rows};
        Op::validate_on_program_cache_miss(args, actual_input);
        if (runtime_rows) {
            Op::validate_on_program_cache_hit(args, actual_input);
        }
        const auto& input_shape = actual_input.logical_shape();
        ttnn::Shape output_logical_shape({input_shape[0], input_shape[2], input_shape[1] * input_shape[3]});
        return create_device_tensor(
            TensorSpec(
                output_logical_shape,
                TensorLayout(actual_input.dtype(), PageConfig(Layout::TILE), resolved_mem_config)),
            actual_input.device(),
            actual_input.tensor_topology());
    }

    auto output = ttnn::prim::nlp_concat_heads(actual_input, memory_config, runtime_rows);

    return ttnn::squeeze(output, 1);
}

}  // namespace ttnn::transformer
