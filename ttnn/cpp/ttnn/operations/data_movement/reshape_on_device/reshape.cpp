// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/common/constants.hpp"
#include "ttnn/operation.hpp"
#include "reshape.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <ttnn/operations/functions.hpp>
#include "ttnn/tensor/host_buffer/functions.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "device/reshape_op.hpp"

#include "ttnn/operations/experimental/reshape/view.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape_common.hpp"
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

namespace ttnn::operations::data_movement::detail {

static Tensor manual_insertion(
    const Tensor& input_tensor,
    const ttnn::Shape& logical_shape,
    const ttnn::Shape& padded_shape,
    tt::tt_metal::distributed::MeshDevice* device,
    const MemoryConfig& output_mem_config) {
    TT_ASSERT(input_tensor.layout() == Layout::ROW_MAJOR);
    TT_ASSERT(
        logical_shape.volume() == input_tensor.logical_volume(),
        "Required shape volume ({}) must match old shape volume ({})",
        logical_shape.volume(),
        input_tensor.logical_volume());
    auto cpu_tensor = input_tensor.cpu();
    auto output_spec = tt::tt_metal::TensorSpec(
        logical_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}, logical_shape, padded_shape));
    auto output = Tensor(tt::tt_metal::host_tensor_from_buffer_with_topology(
                             cpu_tensor.host_storage().buffer(), std::move(output_spec), cpu_tensor.tensor_topology()))
                      .to_layout(Layout::ROW_MAJOR);
    if (device != nullptr) {
        output = output.to_device(device, output_mem_config);
    }
    return output;
}

}  // namespace ttnn::operations::data_movement::detail

namespace ttnn {

ttnn::Tensor reshape_on_device(
    const ttnn::Tensor& input_tensor,
    const ttnn::Shape& logical_output_shape,
    const ttnn::Shape& padded_output_shape,
    const std::optional<MemoryConfig>& memory_config_arg) {
    using namespace tt::constants;
    auto output_mem_config = memory_config_arg.value_or(input_tensor.memory_config());
    // No-op (Will do a tensor copy)
    if (((input_tensor.layout() == Layout::TILE or input_tensor.layout() == Layout::ROW_MAJOR) &&
         padded_output_shape[3] == input_tensor.padded_shape()[3])) {
        // Don't need to do a check here to see the H and W both divisible by 32
        // since handled within the tensor reshape method
        auto viewed = ttnn::experimental::view(input_tensor, logical_output_shape, padded_output_shape);
        if (memory_config_arg.has_value() && viewed.memory_config() != output_mem_config) {
            TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Input tensor must be on device");
            return ttnn::to_memory_config(viewed, output_mem_config, std::nullopt);
        }
        return viewed;
    }
    if (input_tensor.padded_shape() == padded_output_shape) {
        if (memory_config_arg.has_value() && input_tensor.memory_config() != output_mem_config) {
            TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Input tensor must be on device");
            return ttnn::to_memory_config(input_tensor, output_mem_config, std::nullopt);
        }
        return input_tensor;
    }
    // The remaining branches move data, so they need a device tensor.
    TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Input tensor must be on device");
    uint32_t ROW_MAJOR_WIDTH = 8;
    if (input_tensor.layout() == Layout::ROW_MAJOR &&
        (input_tensor.padded_shape()[3] % ROW_MAJOR_WIDTH != 0 || padded_output_shape[3] % ROW_MAJOR_WIDTH != 0) &&
        ((padded_output_shape.volume() / padded_output_shape[-1]) % TILE_HEIGHT != 0 ||
         padded_output_shape[-1] % TILE_WIDTH != 0 || input_tensor.padded_shape()[-1] % TILE_WIDTH != 0 ||
         (input_tensor.physical_volume() / input_tensor.padded_shape()[-1]) % TILE_HEIGHT != 0)) {
        TT_FATAL(
            input_tensor.dtype() == DataType::BFLOAT16,
            "Input tensor dtype must be BFLOAT16 for this reshape operation but got {}",
            input_tensor.dtype());

        return operations::data_movement::detail::manual_insertion(
            (ttnn::Tensor)input_tensor,
            logical_output_shape,
            padded_output_shape,
            input_tensor.device(),
            output_mem_config);
    }
    return ttnn::prim::reshape_on_device(input_tensor, logical_output_shape, padded_output_shape, output_mem_config);
}

ttnn::Tensor reshape_on_device(
    const ttnn::Tensor& input_tensor,
    const ttnn::Shape& logical_output_shape,
    const std::optional<MemoryConfig>& memory_config_arg) {
    return reshape_on_device(input_tensor, logical_output_shape, logical_output_shape, memory_config_arg);
}

ttnn::Tensor reshape_on_device(
    const ttnn::Tensor& input_tensor,
    ttsl::Span<const int32_t> shape_vector,
    const std::optional<MemoryConfig>& memory_config_arg) {
    return reshape_on_device(
        input_tensor,
        operations::data_movement::detail::infer_dims_for_reshape(input_tensor, shape_vector),
        memory_config_arg);
}

}  // namespace ttnn
