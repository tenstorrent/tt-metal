// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "split_query_key_value_and_split_heads.hpp"

#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"

#include "ttnn/operations/experimental/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads.hpp"
#include "ttnn/operations/experimental/transformer/nlp_create_qkv_heads_falcon7b/nlp_create_qkv_heads_falcon7b.hpp"
#include "ttnn/operations/experimental/transformer/create_qkv_heads/create_qkv_heads.hpp"

#include "ttnn/operations/experimental/reshape/view.hpp"

namespace ttnn::operations::transformer::detail {
std::tuple<Tensor, Tensor, Tensor> reshape_outputs_of_split_query_key_value_and_split_heads(
    const std::tuple<Tensor, Tensor, Tensor>& outputs,
    const uint32_t sequence_size,
    const uint32_t sequence_size_padded,
    const bool transpose_key,
    const std::optional<MemoryConfig>& memory_config = std::nullopt) {
    auto [query, key, value] = outputs;

    auto batch_size = query.logical_shape()[0];
    auto num_heads = query.logical_shape()[1];
    auto head_size = query.logical_shape()[-1];
    auto head_size_padded = query.padded_shape()[-1];

    auto num_kv_heads = value.logical_shape()[1];

    // Forward `memory_config` to the inner reshapes so callers that pass an explicit
    // layout (e.g. via the public op below) can lock in the spec their downstream ops
    // are tuned for. With a nullopt, ttnn::reshape derives the spec as before.
    query = ttnn::reshape(
        query,
        ttnn::Shape({batch_size, num_heads, sequence_size, head_size}),
        ttnn::Shape({batch_size, num_heads, sequence_size_padded, head_size_padded}),
        memory_config);

    if (transpose_key) {
        key = ttnn::reshape(
            key,
            ttnn::Shape({batch_size, num_kv_heads, head_size, sequence_size}),
            ttnn::Shape({batch_size, num_kv_heads, head_size_padded, sequence_size_padded}),
            memory_config);
    } else {
        key = ttnn::reshape(
            key,
            ttnn::Shape({batch_size, num_kv_heads, sequence_size, head_size}),
            ttnn::Shape({batch_size, num_kv_heads, sequence_size_padded, head_size_padded}),
            memory_config);
    }

    value = ttnn::reshape(
        value,
        ttnn::Shape({batch_size, num_kv_heads, sequence_size, head_size}),
        ttnn::Shape({batch_size, num_kv_heads, sequence_size_padded, head_size_padded}),
        memory_config);
    return {query, key, value};
}
}  // namespace ttnn::operations::transformer::detail

namespace ttnn::transformer {

std::tuple<Tensor, Tensor, Tensor> split_query_key_value_and_split_heads(
    const Tensor& input_tensor,
    const std::optional<Tensor>& input_tensor_kv,
    const uint32_t num_heads,
    const std::optional<uint32_t> num_kv_heads,
    const bool transpose_key,
    const std::optional<MemoryConfig>& memory_config,
    const bool use_falcon7b_backend) {
    const auto& input_shape = input_tensor.logical_shape();
    const auto& padded_input_shape = input_tensor.padded_shape();
    TT_FATAL(input_shape.rank() == 3, "Invalid input tensor: expected 3 dimensions, but found {}.", input_shape.rank());
    TT_FATAL(num_heads > 0, "num_heads must be greater than 0");
    TT_FATAL(!num_kv_heads.has_value() || num_kv_heads.value() > 0, "num_kv_heads must be greater than 0");

    // MX (Quasar) tiles carry one shared scale per 32-element block and can only be moved whole. The head split itself
    // moves whole tiles, but the default K transpose reorders elements inside a tile and the reshapes below are not
    // wired for MX, so an MX input is split in bfloat16 and each output is packed back to its input's MX dtype. The
    // detour is interleaved, so a sharded input or output would silently change placement: reject it.
    const bool mx_input = tt::tt_metal::is_mx(input_tensor.dtype());
    const bool mx_input_kv = input_tensor_kv.has_value() && tt::tt_metal::is_mx(input_tensor_kv->dtype());
    if (mx_input || mx_input_kv) {
        TT_FATAL(
            !input_tensor.is_sharded() && !(input_tensor_kv.has_value() && input_tensor_kv->is_sharded()) &&
                !(memory_config.has_value() && memory_config->is_sharded()),
            "split_query_key_value_and_split_heads of an MX tensor ({}) supports interleaved inputs and outputs only; "
            "convert with ttnn.to_memory_config first.",
            mx_input ? input_tensor.dtype() : input_tensor_kv->dtype());
        const DataType q_dtype = input_tensor.dtype();
        const DataType kv_dtype = input_tensor_kv.has_value() ? input_tensor_kv->dtype() : q_dtype;
        const Tensor q_bf16 = mx_input ? ttnn::typecast(input_tensor, DataType::BFLOAT16) : input_tensor;
        std::optional<Tensor> kv_bf16 = input_tensor_kv;
        if (mx_input_kv) {
            kv_bf16 = ttnn::typecast(*input_tensor_kv, DataType::BFLOAT16);
        }
        auto [query, key, value] = split_query_key_value_and_split_heads(
            q_bf16, kv_bf16, num_heads, num_kv_heads, transpose_key, memory_config, use_falcon7b_backend);
        if (mx_input) {
            query = ttnn::typecast(query, q_dtype);
        }
        if (tt::tt_metal::is_mx(kv_dtype)) {
            key = ttnn::typecast(key, kv_dtype);
            value = ttnn::typecast(value, kv_dtype);
        }
        return {query, key, value};
    }
    // Every head takes at least one column; bounding the head counts by the width they split also keeps the
    // uint32_t head-count sums below from wrapping to 0.
    const uint64_t kv_heads = num_kv_heads.value_or(num_heads);
    const uint64_t heads_in_input = input_tensor_kv.has_value() ? uint64_t{num_heads} : num_heads + 2 * kv_heads;
    TT_FATAL(
        heads_in_input <= input_shape[2],
        "{} heads do not fit in the hidden dimension ({})",
        heads_in_input,
        input_shape[2]);
    TT_FATAL(
        !input_tensor_kv.has_value() || 2 * kv_heads <= input_tensor_kv->logical_shape()[-1],
        "2 * num_kv_heads ({}) exceeds the KV hidden dimension",
        kv_heads);

    TT_FATAL(
        input_tensor.layout() == tt::tt_metal::Layout::TILE,
        "Invalid layout: input tensor must use TILE_LAYOUT, but found {}.",
        static_cast<int>(input_tensor.layout()));

    TT_FATAL(
        input_tensor.storage_type() == ttnn::StorageType::DEVICE,
        "Invalid storage type: input tensor must be on a device, but found {}.",
        static_cast<int>(input_tensor.storage_type()));

    const uint32_t sequence_size = input_shape[1];
    const uint32_t sequence_size_padded = padded_input_shape[1];

    if (use_falcon7b_backend) {
        TT_FATAL(
            num_kv_heads.has_value() && !input_tensor_kv.has_value(),
            "Invalid configuration: use_falcon7b_backend requires num_kv_heads to be set and no separate KV tensor.");

        TT_FATAL(
            !transpose_key,
            "Invalid configuration: Transpose is set to true, but this is not supported when separate num_kv_heads is "
            "used.");

        uint32_t qkv_heads_times_head_dim = input_shape[2];
        uint32_t qkv_heads_times_head_dim_padded = padded_input_shape[2];
        auto head_size = qkv_heads_times_head_dim / (num_heads + (num_kv_heads.value() * 2));
        auto padded_head_size = qkv_heads_times_head_dim_padded / (num_heads + (num_kv_heads.value() * 2));

        TT_FATAL(
            head_size % TILE_SIZE == 0,
            "Invalid head size: {} is not a multiple of tile size {}. Update the preceding matmul to include padding "
            "in the weights.",
            head_size,
            TILE_SIZE);

        TT_FATAL(
            padded_head_size == head_size,
            "Invalid padding: Head size {} should not have additional tile padding, but padded size is {}.",
            head_size,
            padded_head_size);

        const auto input_4d = ttnn::experimental::view(
            input_tensor, ttnn::Shape{padded_input_shape[0], 1, padded_input_shape[1], padded_input_shape[2]});

        auto outputs = ttnn::experimental::nlp_create_qkv_heads_falcon7b(
            input_4d, memory_config.value_or(input_tensor.memory_config()));
        return ttnn::operations::transformer::detail::reshape_outputs_of_split_query_key_value_and_split_heads(
            {std::get<0>(outputs), std::get<1>(outputs), std::get<2>(outputs)},
            sequence_size,
            sequence_size_padded,
            transpose_key,
            memory_config);
    }

    uint32_t hidden_dim_padded = 0, hidden_dim = 0;
    if (input_tensor_kv.has_value()) {
        const auto input_shape_kv = input_tensor_kv.value().logical_shape();
        TT_FATAL(
            input_shape_kv[0] == input_shape[0],
            "Dimension mismatch: KV tensor batch dimension ({}) must match Q tensor batch dimension ({}).",
            input_shape_kv[0],
            input_shape[0]);

        TT_FATAL(
            input_shape_kv[1] == input_shape[1],
            "Dimension mismatch: KV tensor sequence length ({}) must match Q tensor sequence length ({}).",
            input_shape_kv[1],
            input_shape[1]);

        TT_FATAL(
            (input_shape[2] % num_heads) == 0,
            "Query dimension ({}) must be divisible by num_heads ({}).",
            input_shape[2],
            num_heads);

        TT_FATAL(
            (input_shape_kv[2] % (2 * num_kv_heads.value_or(num_heads))) == 0,
            "KV dimension ({}) must be divisible by 2 * num_kv_heads ({}).",
            input_shape_kv[2],
            (2 * num_kv_heads.value_or(num_heads)));

        TT_FATAL(
            (input_shape_kv[2] / (2 * num_kv_heads.value_or(num_heads))) == (input_shape[2] / num_heads),
            "Dimension mismatch: KV head size ({}) must be equal to query head size ({}).",
            (input_shape_kv[2] / (2 * num_kv_heads.value_or(num_heads))),
            (input_shape[2] / num_heads));

        hidden_dim = input_shape[2];
        hidden_dim_padded = padded_input_shape[2];
    } else {
        hidden_dim = input_shape[2];
        hidden_dim_padded = padded_input_shape[2];
    }

    // For separate Q and KV tensors: hidden_dim is Q's dimension, so head_size = hidden_dim / num_heads
    // For fused QKV tensor: hidden_dim contains Q+K+V, so head_size = hidden_dim / (num_heads + 2*num_kv_heads)
    uint32_t head_size_divisor =
        input_tensor_kv.has_value() ? num_heads : (num_heads + (2 * num_kv_heads.value_or(num_heads)));
    uint32_t head_size = hidden_dim / head_size_divisor;
    uint32_t padded_head_size = hidden_dim_padded / head_size_divisor;
    TT_FATAL(
        head_size % tt::constants::TILE_WIDTH == 0,
        "Invalid head size: {}. The head size must be a multiple of the tile width ({}). Please adjust the dimensions "
        "accordingly.",
        head_size,
        tt::constants::TILE_WIDTH);

    TT_FATAL(
        padded_head_size == head_size,
        "Padding error: Head size {} should not include additional tile padding, but padded head size was found to be "
        "{}. Ensure that no extra padding is applied.",
        head_size,
        padded_head_size);

    if (input_tensor.is_sharded()) {
        TT_FATAL(
            !input_tensor_kv.has_value(),
            "Invalid operation: KV tensor should not be provided when the input tensor is sharded. Please ensure that "
            "the KV tensor is only used in non-sharded configurations.");

        const auto input_tensor_4d = ttnn::experimental::view(
            input_tensor, ttnn::Shape{padded_input_shape[0], 1, padded_input_shape[1], padded_input_shape[2]});
        return ttnn::operations::transformer::detail::reshape_outputs_of_split_query_key_value_and_split_heads(
            ttnn::experimental::create_qkv_heads(
                input_tensor_4d,
                num_heads,
                num_kv_heads.value_or(num_heads),
                transpose_key,
                memory_config.value_or(input_tensor.memory_config())),
            sequence_size,
            sequence_size_padded,
            transpose_key,
            memory_config);
    }
    const auto input_tensor_4d = ttnn::experimental::view(
        input_tensor, ttnn::Shape{padded_input_shape[0], 1, padded_input_shape[1], padded_input_shape[2]});
    std::optional<Tensor> input_tensor_kv_4d = std::nullopt;
    if (input_tensor_kv.has_value()) {
        auto padded_input_shape_kv = input_tensor_kv.value().padded_shape();
        input_tensor_kv_4d = ttnn::experimental::view(
            input_tensor_kv.value(),
            ttnn::Shape{padded_input_shape_kv[0], 1, padded_input_shape_kv[1], padded_input_shape_kv[2]});
    }
    const auto outputs = ttnn::experimental::nlp_create_qkv_heads(
        input_tensor_4d,
        input_tensor_kv_4d,
        num_heads,
        num_kv_heads.value_or(num_heads),
        transpose_key,
        /*kv_tied=*/false,
        memory_config.value_or(input_tensor.memory_config()));
    return ttnn::operations::transformer::detail::reshape_outputs_of_split_query_key_value_and_split_heads(
        outputs, sequence_size, sequence_size_padded, transpose_key, memory_config);
}

}  // namespace ttnn::transformer
