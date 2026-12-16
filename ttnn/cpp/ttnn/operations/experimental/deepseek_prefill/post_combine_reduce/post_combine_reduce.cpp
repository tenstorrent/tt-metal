// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <optional>

#include "post_combine_reduce.hpp"
#include "device/post_combine_reduce_device_operation.hpp"
#include "device/post_combine_reduce_scatter_device_operation.hpp"

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/experimental/reshape/view.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce {

ttnn::Tensor post_combine_reduce(
    const ttnn::Tensor& combine_output,
    const ttnn::Tensor& weights,
    const std::optional<ttnn::Tensor>& indices,
    const std::optional<ttnn::Tensor>& expert_dispatch_table,
    uint32_t expert_dim,
    const std::optional<tt::tt_metal::MemoryConfig>& output_memory_config,
    const std::optional<ttnn::Tensor>& combine_row_index,
    uint32_t skip_row) {
    // Use default L1 memory config if not specified
    auto memory_config = output_memory_config.value_or(ttnn::L1_MEMORY_CONFIG);

    return ttnn::prim::post_combine_reduce(
        combine_output,
        weights,
        indices,
        expert_dispatch_table,
        expert_dim,
        memory_config,
        combine_row_index,
        skip_row);
}

ttnn::Tensor post_combine_reduce_scatter(
    const ttnn::Tensor& combine_output,
    const ttnn::Tensor& weights,
    const std::optional<ttnn::Tensor>& indices,
    const std::optional<ttnn::Tensor>& expert_dispatch_table,
    uint32_t cluster_axis,
    uint32_t expert_dim,
    std::optional<uint32_t> num_links,
    std::optional<tt::tt_fabric::Topology> topology,
    uint32_t num_row_batches,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config) {
    // Links and topology resolve as in reduce_scatter.
    const auto ring_topology = ::ttnn::ccl::convert_2d_to_1d_topology(
        ::ttnn::ccl::get_usable_topology(combine_output, topology, cluster_axis));
    const uint32_t ring_links =
        num_links.value_or(ttnn::operations::ccl::common::get_num_links(*combine_output.device(), cluster_axis));

    const auto outputs = ttnn::prim::post_combine_reduce_scatter(
        combine_output,
        weights,
        indices,
        expert_dispatch_table,
        expert_dim,
        cluster_axis,
        ring_links,
        ring_topology,
        num_row_batches,
        memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG));

    // View away the row-batch dim.
    const auto& scattered = outputs.at(2);
    ttsl::SmallVector<uint32_t> dims;
    for (uint32_t i = 0; i < combine_output.logical_shape().rank() - 1; ++i) {
        if (i != expert_dim) {
            dims.push_back(combine_output.logical_shape()[i]);
        }
    }
    dims.push_back(scattered.logical_shape()[-1]);
    return ttnn::experimental::view(scattered, ttnn::Shape(dims));
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce
