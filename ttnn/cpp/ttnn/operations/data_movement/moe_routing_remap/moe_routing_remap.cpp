// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operation.hpp"
#include "device/moe_routing_remap_device_operation.hpp"
#include "moe_routing_remap.hpp"
#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp"

namespace ttnn {

Tensor moe_routing_remap(
    const Tensor& routing_weights_tensor,
    const uint32_t non_zero_weight_size,
    const uint32_t expert_parallel_size,
    const uint32_t cluster_axis,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor) {
    const auto out_mem_config = optional_output_tensor.has_value()
                                    ? optional_output_tensor->memory_config()
                                    : memory_config.value_or(routing_weights_tensor.memory_config());
    // The writer writes a whole row as one page, which only holds for interleaved outputs. For a sharded
    // row-major output (a page is one sub-row) compute interleaved, then reshard into the requested layout.
    if (out_mem_config.is_sharded()) {
        const auto interleaved = prim::moe_routing_remap(
            routing_weights_tensor,
            non_zero_weight_size,
            expert_parallel_size,
            cluster_axis,
            MemoryConfig(TensorMemoryLayout::INTERLEAVED, out_mem_config.buffer_type()),
            std::nullopt);
        if (optional_output_tensor.has_value()) {
            return ttnn::interleaved_to_sharded(
                interleaved, out_mem_config, std::nullopt, std::nullopt, optional_output_tensor);
        }
        return ttnn::to_memory_config(interleaved, out_mem_config, std::nullopt);
    }
    return prim::moe_routing_remap(
        routing_weights_tensor,
        non_zero_weight_size,
        expert_parallel_size,
        cluster_axis,
        memory_config,
        optional_output_tensor);
}

}  // namespace ttnn
