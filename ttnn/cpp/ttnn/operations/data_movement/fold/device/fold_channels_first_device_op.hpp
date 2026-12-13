// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::data_movement {

// fold(channels_first=True): an NCHW TILE tensor [N, C, H, W] in DRAM straight into the collapsed NHWC fold
// [1, 1, N * H/s * W/s, C * s * s] in TILE (one program; the channel order is fold's, (dh * s + dw) * C + c), into a
// height-sharded L1 output (as ttnn.conv2d takes it) or interleaved; every core of the grid builds output faces and
// writes them wherever the output's tiles live. The stride-2 fold of a CNN image for its stem convolution (ResNet's
// 4 x 4, Panoptic-DeepLab's 2 x 2 after folding).
struct FoldChannelsFirst {
    struct operation_attributes_t {
        uint32_t stride{};
        tt::tt_metal::MemoryConfig output_memory_config;
    };

    struct tensor_args_t {
        const Tensor& input_tensor;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t& output);
};

}  // namespace ttnn::operations::data_movement

namespace ttnn::prim {
Tensor fold_channels_first(
    const Tensor& input_tensor, uint32_t stride, const std::optional<tt::tt_metal::MemoryConfig>& memory_config);
}  // namespace ttnn::prim
