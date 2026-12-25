// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "rotary_embedding_indexed.hpp"

#include "device/rotary_embedding_indexed_device_operation.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::rotary_embedding_indexed {

// Scalar form: no metadata tensor; kv_actual_global is a host scalar.
ttnn::Tensor rotary_embedding_indexed(
    const ttnn::Tensor& input,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    const ttnn::Tensor& trans_mat,
    uint32_t kv_actual_global,
    uint32_t cluster_axis,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<uint32_t>& seq_subshard_axis,
    const std::optional<uint32_t>& rotary_dim,
    uint32_t rotary_offset,
    const std::optional<ttnn::Tensor>& concat_prefix,
    bool row_major_output,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    uint32_t input_heads_per_group,
    uint32_t output_heads_per_group,
    bool pack_bfp8,
    bool round_bfp4) {
    return ttnn::prim::rotary_embedding_indexed(
        input,
        cos,
        sin,
        trans_mat,
        /*metadata=*/std::nullopt,
        kv_actual_global,
        cluster_axis,
        memory_config,
        compute_kernel_config,
        seq_subshard_axis,
        rotary_dim,
        rotary_offset,
        concat_prefix,
        row_major_output,
        sub_core_grids,
        input_heads_per_group,
        output_heads_per_group,
        pack_bfp8,
        round_bfp4);
}

// Tensor form: kv_actual_global is a 1-element uint32 DRAM tensor read on-device (element [0]); the
// scalar attr is unused on this path.
ttnn::Tensor rotary_embedding_indexed(
    const ttnn::Tensor& input,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    const ttnn::Tensor& trans_mat,
    const ttnn::Tensor& kv_actual_global,
    uint32_t cluster_axis,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<uint32_t>& seq_subshard_axis,
    const std::optional<uint32_t>& rotary_dim,
    uint32_t rotary_offset,
    const std::optional<ttnn::Tensor>& concat_prefix,
    bool row_major_output,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    uint32_t input_heads_per_group,
    uint32_t output_heads_per_group,
    bool pack_bfp8,
    bool round_bfp4) {
    return ttnn::prim::rotary_embedding_indexed(
        input,
        cos,
        sin,
        trans_mat,
        /*metadata=*/kv_actual_global,
        /*kv_actual_global=*/0,
        cluster_axis,
        memory_config,
        compute_kernel_config,
        seq_subshard_axis,
        rotary_dim,
        rotary_offset,
        concat_prefix,
        row_major_output,
        sub_core_grids,
        input_heads_per_group,
        output_heads_per_group,
        pack_bfp8,
        round_bfp4);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::rotary_embedding_indexed
