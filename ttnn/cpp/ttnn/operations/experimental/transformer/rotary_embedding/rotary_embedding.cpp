// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/transformer/rotary_embedding/rotary_embedding.hpp"

#include "ttnn/operations/experimental/transformer/rotary_embedding/device/rotary_embedding_device_operation.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp"

namespace ttnn::experimental {

ttnn::Tensor rotary_embedding(
    const Tensor& input_tensor,
    const Tensor& cos_cache,
    const Tensor& sin_cache,
    const std::optional<uint32_t> token_index,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<const ttnn::DeviceComputeKernelConfig> compute_kernel_config) {
    using namespace tt::constants;

    using ttnn::PadValue;

    // MX (Quasar) tiles are not run through the rotary kernels: their hand-rolled unpacker / packer reconfiguration
    // assumes the intermediates share the input's format (which would repack every stage to MX), and the single-tile
    // path fuses a matmul with eltwise ops, which is not MXFP4-safe. An MX operand is rotated in bfloat16 instead and
    // the result is packed back to the input's MX dtype. The detour is interleaved, so a sharded MX operand or a
    // sharded output would silently change placement: reject it.
    if (tt::tt_metal::is_mx(input_tensor.dtype()) || tt::tt_metal::is_mx(cos_cache.dtype()) ||
        tt::tt_metal::is_mx(sin_cache.dtype())) {
        TT_FATAL(
            !input_tensor.is_sharded() && !cos_cache.is_sharded() && !sin_cache.is_sharded() &&
                !(memory_config.has_value() && memory_config->is_sharded()),
            "rotary_embedding with an MX operand (input {}, cos {}, sin {}) supports interleaved inputs and "
            "output only; convert with ttnn.to_memory_config first.",
            input_tensor.dtype(),
            cos_cache.dtype(),
            sin_cache.dtype());
        const auto as_bf16 = [](const Tensor& tensor) {
            return tt::tt_metal::is_mx(tensor.dtype()) ? ttnn::typecast(tensor, DataType::BFLOAT16) : tensor;
        };
        Tensor rotated = rotary_embedding(
            as_bf16(input_tensor),
            as_bf16(cos_cache),
            as_bf16(sin_cache),
            token_index,
            memory_config,
            compute_kernel_config);
        return tt::tt_metal::is_mx(input_tensor.dtype()) ? ttnn::typecast(rotated, input_tensor.dtype()) : rotated;
    }

    TT_FATAL(
        input_tensor.padded_shape()[-1] == TILE_WIDTH || input_tensor.padded_shape()[-1] % (TILE_WIDTH * 2) == 0,
        "Input X dimension ({}) must be either {} (single tile) or divisible by {} (rotate_half midpoint "
        "must align with a tile boundary).",
        input_tensor.padded_shape()[-1],
        TILE_WIDTH,
        TILE_WIDTH * 2);

    uint32_t seq_len = input_tensor.padded_shape()[-2];
    uint32_t X = input_tensor.padded_shape()[-1];

    TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Input tensor must be on device");
    TT_FATAL(
        cos_cache.logical_shape() == sin_cache.logical_shape(),
        "Cosine and Sine cache dimensions must match. Cos cache dimensions: {}, Sin cache dimensions: {}.",
        cos_cache.padded_shape(),
        sin_cache.padded_shape());

    TT_FATAL(
        cos_cache.padded_shape()[0] == 1 && cos_cache.padded_shape()[1] == 1 && cos_cache.padded_shape()[-1] == X,
        "Cosine cache dimensions must match input dimensions. Expected (1, 1, {}), but got {}.",
        X,
        cos_cache.padded_shape());

    uint32_t cos_seq_len = cos_cache.logical_shape()[-2];
    if (token_index.has_value()) {
        seq_len = input_tensor.padded_shape()[0];
        TT_FATAL(
            seq_len == 1,
            "When token index is provided, sequence length must be 1. Current sequence length: {}.",
            seq_len);

        TT_FATAL(
            cos_seq_len > token_index.value(),
            "Cosine cache must cover the token index. Token index: {}, Cos cache sequence length: {}.",
            token_index.value(),
            cos_seq_len);
    } else {
        uint32_t input_seq_len = input_tensor.logical_shape()[-2];
        TT_FATAL(
            cos_seq_len >= input_seq_len,
            "Cosine cache must cover the input sequence length. Input sequence length: {}, "
            "Cos cache sequence length: {}.",
            input_seq_len,
            cos_seq_len);
    }

    auto arch = input_tensor.device()->arch();
    auto kernel_config_val =
        init_device_compute_kernel_config(arch, compute_kernel_config, tt::tt_metal::MathFidelity::HiFi4, true, false, false);

    tt::tt_metal::MemoryConfig default_memory_config = tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG;
    if (input_tensor.storage_type() == StorageType::DEVICE) {
        default_memory_config = input_tensor.memory_config();
    }

    auto padded_shape_input = ttnn::operations::data_movement::pad_to_tile_shape(input_tensor.padded_shape());
    auto padded_shape_cos = ttnn::operations::data_movement::pad_to_tile_shape(cos_cache.padded_shape());
    auto padded_shape_sin = ttnn::operations::data_movement::pad_to_tile_shape(sin_cache.padded_shape());
    Tensor formatted_input =
        ttnn::tilize_with_val_padding(input_tensor, padded_shape_input, PadValue(0.0f), input_tensor.memory_config());
    Tensor formatted_cos =
        ttnn::tilize_with_val_padding(cos_cache, padded_shape_cos, PadValue(0.0f), cos_cache.memory_config());
    Tensor formatted_sin =
        ttnn::tilize_with_val_padding(sin_cache, padded_shape_sin, PadValue(0.0f), sin_cache.memory_config());

    return ttnn::prim::rotary_embedding(
        formatted_input,
        formatted_cos,
        formatted_sin,
        seq_len,
        token_index,
        memory_config.value_or(default_memory_config),
        kernel_config_val);
}

}  // namespace ttnn::experimental
