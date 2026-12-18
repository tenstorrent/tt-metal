// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/sharded_to_interleaved/sharded_to_interleaved.hpp"
#include "device/sharded_to_interleaved_device_operation.hpp"
#include "ttnn/operations/experimental/quasar/to_memory_config/to_memory_config_op.hpp"

namespace ttnn::operations::experimental::quasar {

ttnn::Tensor sharded_to_interleaved(
    const ttnn::Tensor& input_tensor, const MemoryConfig& memory_config, const std::optional<DataType>& output_dtype) {
    if (!input_tensor.is_sharded()) {
        return input_tensor;
    }

    if (!input_tensor.shard_spec().has_value()) {
        TT_FATAL(
            memory_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "sharded_to_interleaved: output memory config must be interleaved");
        return to_memory_config(input_tensor, memory_config, output_dtype.value_or(input_tensor.dtype()));
    }

    return ttnn::prim::qsr::sharded_to_interleaved(
        input_tensor, memory_config, output_dtype.value_or(input_tensor.dtype()));
}

}  // namespace ttnn::operations::experimental::quasar
