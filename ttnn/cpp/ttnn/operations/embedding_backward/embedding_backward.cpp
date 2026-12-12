// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/embedding_backward/embedding_backward.hpp"

#include <utility>

#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/common/constants.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/embedding_backward/device/embedding_backward_device_operation.hpp"
#include "ttnn/operation.hpp"

namespace ttnn {

Tensor embedding_bw(
    const Tensor& input_tensor_arg,
    const Tensor& weight_tensor_arg,
    const Tensor& output_gradient_tensor_arg,
    const std::optional<const DataType> dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor) {
    auto num_embeddings = weight_tensor_arg.logical_shape()[-2];

    const auto& input_shape = input_tensor_arg.logical_shape();
    auto batch_size = input_shape[0];
    auto sentence_size = input_shape[-1];
    auto input_tensor = ttnn::reshape(input_tensor_arg, ttnn::Shape({batch_size, 1, 1, sentence_size}));

    const auto output_mem_config = memory_config.value_or(output_gradient_tensor_arg.memory_config());
    const auto out_dtype = dtype.value_or(output_gradient_tensor_arg.dtype());
    // Both programs format the output from out_dtype; a preallocated tensor of another dtype would be written in the
    // wrong format, so require the two to agree.
    TT_FATAL(
        !optional_output_tensor.has_value() || optional_output_tensor->dtype() == out_dtype,
        "embedding_bw: preallocated output dtype {} must match the requested dtype {}",
        optional_output_tensor.has_value() ? optional_output_tensor->dtype() : out_dtype,
        out_dtype);

    // A bfloat16 gradient takes the output-stationary program: it accumulates every hit of an output tile in FP32
    // DEST and writes the tile once, so a bfloat16 output is rounded once with no FLOAT32 intermediate to cast back.
    const bool onehot =
        ttnn::prim::embedding_backward_uses_onehot(input_tensor, output_gradient_tensor_arg, num_embeddings);
    if (onehot && out_dtype == DataType::BFLOAT16) {
        return ttnn::prim::embedding_backward(
            input_tensor,
            output_gradient_tensor_arg,
            output_mem_config,
            DataType::BFLOAT16,
            num_embeddings,
            optional_output_tensor);
    }

    // Quasar reshuffles scatter tiles in 16-bit DEST only. Keep the existing narrow-dtype path.
    if (output_gradient_tensor_arg.device()->arch() == tt::ARCH::QUASAR) {
        TT_FATAL(
            out_dtype != DataType::FLOAT32 && output_gradient_tensor_arg.dtype() != DataType::FLOAT32,
            "embedding_bw: FLOAT32 scatter is not supported on Quasar");
        return ttnn::prim::embedding_backward(
            input_tensor,
            output_gradient_tensor_arg,
            output_mem_config,
            out_dtype,
            num_embeddings,
            optional_output_tensor);
    }

    // The scatter program adds each index's gradient rows into its partial output one chunk at a time. Kept in bfloat16
    // or bfloat8_b, that running sum stops absorbing small terms once it grows, so a row that many indices hit loses
    // most of its gradient. Accumulate in FLOAT32 (the kernel reads the gradient in its own dtype) and round to the
    // requested dtype once at the end. For a non-FLOAT32 output this holds a num_embeddings x hidden FLOAT32
    // intermediate until the typecast (about 4 extra bytes per element at peak).
    const bool fp32_output = out_dtype == DataType::FLOAT32;
    auto accumulated = ttnn::prim::embedding_backward(
        input_tensor,
        output_gradient_tensor_arg,
        output_mem_config,
        DataType::FLOAT32,
        num_embeddings,
        fp32_output ? optional_output_tensor : std::nullopt);
    if (fp32_output) {
        return accumulated;
    }
    auto output = ttnn::typecast(accumulated, out_dtype, output_mem_config, optional_output_tensor);
    accumulated.deallocate();
    return output;
}

}  // namespace ttnn
