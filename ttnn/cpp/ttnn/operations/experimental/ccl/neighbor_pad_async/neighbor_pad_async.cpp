// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "neighbor_pad_async.hpp"
#include "ttnn/operations/experimental/ccl/neighbor_pad_async/device/neighbor_pad_async_device_operation.hpp"
#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"

namespace ttnn::experimental {

ttnn::Tensor neighbor_pad_async(
    const ttnn::Tensor& input_tensor,
    std::vector<int32_t> dim,
    std::vector<uint32_t> padding_left,
    std::vector<uint32_t> padding_right,
    const std::string& padding_mode,
    std::vector<uint32_t> cluster_axis,
    std::vector<GlobalSemaphore> neighbor_semaphore,
    std::vector<GlobalSemaphore> barrier_semaphore,
    const std::optional<std::vector<size_t>>& num_preferred_links,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::ccl::Topology> topology,
    const std::optional<ttnn::Tensor>& persistent_output_buffer,
    uint32_t logical_h,
    uint32_t t_front_pad) {
    TT_FATAL(!dim.empty() && dim.size() <= 2, "dim must have 1 or 2 elements, got {}", dim.size());
    const size_t num_dims = dim.size();
    for (size_t i = 0; i < num_dims; i++) {
        TT_FATAL(dim[i] >= 0, "dim[{}] must be non-negative, got {}", i, dim[i]);
    }
    TT_FATAL(
        padding_left.size() == num_dims,
        "padding_left size ({}) must match dim size ({})",
        padding_left.size(),
        num_dims);
    TT_FATAL(
        padding_right.size() == num_dims,
        "padding_right size ({}) must match dim size ({})",
        padding_right.size(),
        num_dims);
    TT_FATAL(
        cluster_axis.size() == num_dims,
        "cluster_axis size ({}) must match dim size ({})",
        cluster_axis.size(),
        num_dims);
    TT_FATAL(!neighbor_semaphore.empty(), "neighbor_semaphore must not be empty");
    TT_FATAL(!barrier_semaphore.empty(), "barrier_semaphore must not be empty");

    std::vector<size_t> links = num_preferred_links.value_or(std::vector<size_t>(num_dims, 1));

    // neighbor_semaphore[0] is always the H (primary) neighbor semaphore.
    // neighbor_semaphore[1] is the W (secondary) neighbor semaphore for 2D padding.
    // For 1D padding, reuse [0] as the W semaphore (it won't be used).
    const auto& h_neighbor_sem = neighbor_semaphore[0];
    const auto& w_neighbor_sem = neighbor_semaphore.size() >= 2 ? neighbor_semaphore[1] : neighbor_semaphore[0];

    // Unpack secondary dimension if present
    std::optional<uint32_t> pad_dim2;
    uint32_t pad2_left = 0;
    uint32_t pad2_right = 0;
    std::optional<uint32_t> pad2_cluster_axis;
    std::optional<size_t> pad2_num_links;

    if (dim.size() == 2) {
        pad_dim2 = static_cast<uint32_t>(dim[1]);
        pad2_left = padding_left[1];
        pad2_right = padding_right[1];
        pad2_cluster_axis = cluster_axis[1];
        pad2_num_links = links.size() >= 2 ? links[1] : 1;
    }

    // memory_config must match the persistent buffer; the device op enforces this but the detour bypasses it.
    TT_FATAL(
        !persistent_output_buffer.has_value() || !memory_config.has_value() ||
            memory_config.value() == persistent_output_buffer->memory_config(),
        "neighbor_pad_async: memory_config must match the persistent_output_buffer's memory config.");

    // Writer pages whole rows; detour a sub-row (width/block) sharded output through interleaved, then reshard.
    const auto requested_mem = persistent_output_buffer.has_value()
                                   ? persistent_output_buffer->memory_config()
                                   : memory_config.value_or(input_tensor.memory_config());
    const bool rm_sharded_detour =
        requested_mem.is_sharded() && requested_mem.memory_layout() != tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED;
    // Staging pages the output's logical row but the writer transfers the input's padded row; a width-padded input
    // would overrun the staging buffer, so reject it on the detour path.
    const auto& in_logical = input_tensor.logical_shape();
    const auto& in_padded = input_tensor.padded_shape();
    TT_FATAL(
        !rm_sharded_detour || in_logical[in_logical.size() - 1] == in_padded[in_padded.size() - 1],
        "neighbor_pad_async: sub-row sharded output needs an unpadded input row (logical {} vs padded {}).",
        in_logical[in_logical.size() - 1],
        in_padded[in_padded.size() - 1]);
    // The writer pages at the input buffer's aligned_page_size, so stage in the input's buffer type to match that
    // stride (an L1 buffer under-spaces a DRAM-aligned narrow row); L1_SMALL can't be interleaved.
    auto prim_buffer_type = input_tensor.memory_config().buffer_type();
    if (prim_buffer_type == tt::tt_metal::BufferType::L1_SMALL) {
        prim_buffer_type = tt::tt_metal::BufferType::L1;
    }
    const std::optional<MemoryConfig> prim_mem =
        rm_sharded_detour
            ? std::optional<MemoryConfig>(MemoryConfig(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, prim_buffer_type))
            : memory_config;
    const std::optional<ttnn::Tensor> prim_out = rm_sharded_detour ? std::nullopt : persistent_output_buffer;

    auto output = ttnn::prim::neighbor_pad_async(
        input_tensor,
        dim[0],
        padding_left[0],
        padding_right[0],
        padding_mode,
        cluster_axis[0],
        h_neighbor_sem,
        w_neighbor_sem,
        barrier_semaphore[0],
        links[0],
        prim_mem,
        topology,
        pad_dim2,
        pad2_left,
        pad2_right,
        pad2_cluster_axis,
        pad2_num_links,
        prim_out,
        logical_h,
        t_front_pad);

    // to_memory_config fills the persistent buffer when given (else allocates) and falls back to copy for
    // ND or non-L1-aligned shards that interleaved_to_sharded rejects.
    if (rm_sharded_detour) {
        return ttnn::to_memory_config(output, requested_mem, std::nullopt, persistent_output_buffer);
    }
    return output;
}

}  // namespace ttnn::experimental
