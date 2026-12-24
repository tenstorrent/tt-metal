// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flash_mqa_decode.hpp"

#include "device/flash_mqa_decode_device_operation.hpp"

namespace ttnn::experimental::deepseek {

Tensor flash_mqa_decode(
    const Tensor& q,
    const Tensor& kv,
    const Tensor& lengths,
    const std::optional<Tensor>& selected_kv,
    uint32_t selected_row_offset,
    uint32_t ring_rows,
    uint32_t selected_rows,
    const std::optional<Tensor>& attention_sink,
    std::optional<float> scale,
    uint32_t k_chunk_size,
    uint32_t num_s_blocks,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<const DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<Tensor>& cos,
    const std::optional<Tensor>& sin,
    const std::optional<Tensor>& new_kv,
    uint32_t num_rows,
    bool dense_selected,
    uint32_t row_groups,
    uint32_t head_dim_v,
    const std::optional<Tensor>& picks,
    const std::optional<Tensor>& page_table,
    const std::optional<Tensor>& kv_rows,
    const std::optional<Tensor>& w_uv,
    const std::optional<Tensor>& w_o,
    uint32_t cluster_axis,
    uint32_t num_links,
    uint32_t max_packet_bytes) {
    return ttnn::prim::flash_mqa_decode(
        q,
        kv,
        lengths,
        selected_kv,
        selected_row_offset,
        ring_rows,
        selected_rows,
        attention_sink,
        scale,
        k_chunk_size,
        num_s_blocks,
        memory_config,
        compute_kernel_config,
        cos,
        sin,
        new_kv,
        num_rows,
        dense_selected,
        row_groups,
        head_dim_v,
        picks,
        page_table,
        kv_rows,
        w_uv,
        w_o,
        cluster_axis,
        num_links,
        max_packet_bytes);
}

}  // namespace ttnn::experimental::deepseek
