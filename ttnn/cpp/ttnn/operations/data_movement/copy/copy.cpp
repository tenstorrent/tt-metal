// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/copy/copy.hpp"

#include <utility>

#include "device/copy_device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

using namespace tt::tt_metal;

namespace ttnn {

namespace {
// A sharded output takes the default tile grid, so an input with whole padding tiles is rebuilt on it first.
Tensor source_for(const Tensor& input, const MemoryConfig& output_mem_config) {
    return output_mem_config.is_sharded() ? operations::data_movement::with_default_tile_padding(input) : input;
}
}  // namespace

Tensor copy(const Tensor& src_tensor, const Tensor& dst_tensor) {
    return ttnn::prim::copy(
        source_for(src_tensor, dst_tensor.memory_config()),
        dst_tensor.memory_config(),
        dst_tensor.dtype(),
        std::make_optional(dst_tensor));
}

Tensor assign(
    const Tensor& input,
    const MemoryConfig& output_mem_config,
    std::optional<const DataType> output_dtype,
    const std::optional<Tensor>& optional_output_tensor) {
    return ttnn::prim::copy(
        source_for(input, output_mem_config),
        output_mem_config,
        output_dtype.value_or(input.dtype()),
        optional_output_tensor);
}

Tensor assign(const Tensor& input_a, const Tensor& input_b) {
    return ttnn::prim::copy(
        source_for(input_a, input_b.memory_config()),
        input_b.memory_config(),
        input_b.dtype(),
        std::make_optional(input_b));
}

}  // namespace ttnn
