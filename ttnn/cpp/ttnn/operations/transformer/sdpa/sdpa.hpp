// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tuple>
#include <variant>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/transformer/sdpa_config.hpp"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/types.hpp"
#include "ttnn/operations/transformer/sdpa/device/exp_ring_joint_sdpa_device_operation.hpp"

namespace ttnn::transformer {

// A logical (unpadded) sequence length: a host scalar, or a single-valued device tensor read on-device so
// the value can change between replays of one captured trace.
using LogicalLength = std::variant<std::size_t, ttnn::Tensor>;

ttnn::Tensor scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const std::optional<ttnn::Tensor>& attn_mask = std::nullopt,
    bool is_causal = true,
    std::optional<float> scale = std::nullopt,
    std::optional<uint32_t> sliding_window_size = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<operations::transformer::SDPAProgramConfig> program_config = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    const std::optional<ttnn::Tensor>& attention_sink = std::nullopt,
    const std::optional<ttnn::Tensor>& cu_window_seqlens = std::nullopt,
    /// Windowed mode only. Global row index of Q row 0, for a Q holding a contiguous slice of a longer
    /// sequence: Q and the output are indexed locally while cu_window_seqlens and K/V stay global, so this
    /// locates the slice among the windows. Must be a multiple of TILE_HEIGHT and satisfy offset+Sq <= Sk.
    uint32_t windowed_q_token_offset = 0,
    /// Windowed mode only. Per-device form of the offset above: a 1-element int32/uint32 ROW_MAJOR device
    /// tensor, read at runtime rather than baked into the program. Shard it on the sequence-parallel axis
    /// so every device runs the SAME program yet sees its own origin. Overrides the scalar when set.
    const std::optional<ttnn::Tensor>& windowed_q_token_offset_tensor = std::nullopt,
    bool output_concat_heads = false,
    /// Non causal with attn_mask only. [Bm, Hm, ceil(Sq / q_chunk), ceil(Sk / k_chunk)] int32/uint32 ROW_MAJOR, nonzero
    /// where a (q chunk, k chunk) block of the mask has a visible entry; the other blocks are skipped.
    const std::optional<ttnn::Tensor>& attn_mask_block_map = std::nullopt);

/// Chunked SDPA over paged K/V: one Q chunk per call, K/V in paged layout.
/// Two overloads: legacy (chunk_start_idx as int) or flexible (chunk_start_idx_tensor on device).

/// Legacy: chunk start index as scalar.
ttnn::Tensor chunked_scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& page_table_tensor,
    int64_t chunk_start_idx,  // Must be a multiple of program_config.q_chunk_size
    std::optional<float> scale = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<operations::transformer::SDPAProgramConfig> program_config = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    // Geometry override for an HMA-shared paged cache. Q drives head_dim; supply this
    // call's view (block_size + num_kv_heads) when the cache was allocated for a different
    // layer. nullopt ⇒ cache shape.
    std::optional<operations::transformer::PagedCacheGeometryOverride> paged_cache_geometry = std::nullopt,
    // Sliding window over absolute positions (the kernels offset the window by chunk_start_idx)
    // and a per-head learned attention sink, both as in scaled_dot_product_attention.
    std::optional<uint32_t> sliding_window_size = std::nullopt,
    const std::optional<ttnn::Tensor>& attention_sink = std::nullopt,
    // Write the heads side by side as [b x 1 x chunk_s x nqh*dh] (what nlp_concat_heads makes of the default output).
    bool output_concat_heads = false);

/// Flexible: chunk start index in device tensor [1] (int32). Read at runtime; use for trace.
ttnn::Tensor chunked_scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& page_table_tensor,
    const ttnn::Tensor& chunk_start_idx_tensor,
    std::optional<float> scale = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<operations::transformer::SDPAProgramConfig> program_config = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    std::optional<operations::transformer::PagedCacheGeometryOverride> paged_cache_geometry = std::nullopt,
    std::optional<uint32_t> sliding_window_size = std::nullopt,
    const std::optional<ttnn::Tensor>& attention_sink = std::nullopt,
    bool output_concat_heads = false);

/// Output of the *_ext / *_with_stats variants: the attention output alone, or (output, stats).
using SdpaOutputOrWithStats = std::variant<ttnn::Tensor, std::tuple<ttnn::Tensor, ttnn::Tensor>>;

/// Chunked SDPA over paged K/V (causal, one of chunk_start_idx / chunk_start_idx_tensor) with two optional
/// extensions, both needing compute_kernel_config.fp32_dest_acc_en=True:
///  - attn_mask: additive bf16 TILE mask [1 or B, 1 or NQH, Sq, page_table width * block_size], rows = local
///    Q rows, columns = virtual key positions; softmax(scale * QK^T + mask) on top of the causal mask.
///    Pre-multiplied by 1/scale on device first (as scaled_dot_product_attention does) unless
///    attn_mask_is_prescaled, in which case the kernel uses it as given (it must then hold mask / scale).
///  - return_stats: also returns the softmax statistics (layout: ttnn::prim::sdpa_stats_spec).
/// Without both it is exactly chunked_scaled_dot_product_attention.
SdpaOutputOrWithStats chunked_scaled_dot_product_attention_ext(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& page_table_tensor,
    std::optional<int64_t> chunk_start_idx = std::nullopt,
    const std::optional<ttnn::Tensor>& chunk_start_idx_tensor = std::nullopt,
    const std::optional<ttnn::Tensor>& attn_mask = std::nullopt,
    bool return_stats = false,
    std::optional<float> scale = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<operations::transformer::SDPAProgramConfig> program_config = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    bool attn_mask_is_prescaled = false);

/// scaled_dot_product_attention (non-chunked) plus the softmax statistics; returns (output, stats).
/// Needs compute_kernel_config.fp32_dest_acc_en=True. Stats layout: ttnn::prim::sdpa_stats_spec.
std::tuple<ttnn::Tensor, ttnn::Tensor> scaled_dot_product_attention_with_stats(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const std::optional<ttnn::Tensor>& attn_mask = std::nullopt,
    bool is_causal = true,
    std::optional<float> scale = std::nullopt,
    std::optional<uint32_t> sliding_window_size = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<operations::transformer::SDPAProgramConfig> program_config = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt);

std::tuple<ttnn::Tensor, ttnn::Tensor> joint_scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& joint_tensor_q,
    const ttnn::Tensor& joint_tensor_k,
    const ttnn::Tensor& joint_tensor_v,
    const std::string& joint_strategy,
    operations::transformer::SDPAProgramConfig program_config,
    std::optional<float> scale = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt);

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> ring_joint_scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const std::optional<ttnn::Tensor>& joint_tensor_q,
    const std::optional<ttnn::Tensor>& joint_tensor_k,
    const std::optional<ttnn::Tensor>& joint_tensor_v,
    ttnn::Tensor& persistent_output_buffer_k,
    ttnn::Tensor& persistent_output_buffer_v,
    const std::string& joint_strategy,
    // The tensor form of logical_l always selects the sharded-joint path (its placeholder is the padded
    // ring total); omit it for a replicated joint.
    const LogicalLength& logical_n,
    const LogicalLength& logical_l,
    operations::transformer::SDPAProgramConfig program_config,
    int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    uint32_t num_links,
    uint32_t cluster_axis,
    const MeshDevice& mesh_device,
    ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    CoreCoord ccl_core_grid_offset,
    bool is_causal = false,
    bool is_balanced = false,
    bool is_cross = false,
    std::optional<float> scale = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    ttnn::ccl::CoreAllocationStrategy core_allocation_strategy = ttnn::ccl::CoreAllocationStrategy::ROW_MAJOR,
    std::optional<uint32_t> kv_cache_batch_idx = std::nullopt,
    std::optional<uint32_t> kv_actual_isl = std::nullopt,
    const std::optional<ttnn::Tensor>& attention_sink = std::nullopt,
    std::optional<uint32_t> sliding_window_size = std::nullopt,
    bool circular_kv_cache = false,
    const std::optional<ttnn::Tensor>& persistent_output_buffer_joint_k = std::nullopt,
    const std::optional<ttnn::Tensor>& persistent_output_buffer_joint_v = std::nullopt,
    // Metadata / cache-fold contract: ring_joint_scaled_dot_product_attention docstring (sdpa_nanobind.cpp).
    // nullopt layers/idx resolve to 1/0.
    const std::optional<ttnn::Tensor>& slot_id = std::nullopt,
    const std::optional<ttnn::Tensor>& kv_actual_isl_tensor = std::nullopt,
    std::optional<uint32_t> kv_cache_num_layers = std::nullopt,
    std::optional<uint32_t> kv_cache_layer_idx = std::nullopt,
    // Metadata path only: global real-token count, so attention stops at the tile holding the last real token.
    const std::optional<ttnn::Tensor>& kv_valid_end_tensor = std::nullopt,
    // The per-chip padded length is a runtime quantity: one cached program serves every length up to the
    // gathered buffers' capacity. Supported feature set: validate_dynamic_local_n.
    bool dynamic_local_n = false);

std::tuple<ttnn::Tensor, ttnn::Tensor> ring_mla(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_kv,
    ttnn::Tensor& persistent_output_buffer_kv,
    uint32_t head_dim_v,
    std::size_t logical_n,
    operations::transformer::SDPAProgramConfig program_config,
    int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    uint32_t num_links,
    std::optional<uint32_t> cluster_axis,
    const MeshDevice& mesh_device,
    ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    CoreCoord ccl_core_grid_offset,
    bool is_balanced = false,
    std::optional<float> scale = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    ttnn::ccl::CoreAllocationStrategy core_allocation_strategy = ttnn::ccl::CoreAllocationStrategy::ROW_MAJOR,
    std::optional<uint32_t> kv_cache_batch_idx = std::nullopt,
    std::optional<uint32_t> kv_actual_isl = std::nullopt,
    // Metadata / cache-fold contract: ring_joint_scaled_dot_product_attention docstring (sdpa_nanobind.cpp).
    // nullopt layers/idx resolve to 1/0.
    const std::optional<ttnn::Tensor>& slot_id = std::nullopt,
    const std::optional<ttnn::Tensor>& kv_actual_isl_tensor = std::nullopt,
    std::optional<uint32_t> kv_cache_num_layers = std::nullopt,
    std::optional<uint32_t> kv_cache_layer_idx = std::nullopt,
    const std::optional<ttnn::Tensor>& kv_valid_end_tensor = std::nullopt);

struct ExecuteExpRingJointAttention {
    static std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> invoke(
        const ttnn::Tensor& input_tensor_q,
        const ttnn::Tensor& input_tensor_k,
        const ttnn::Tensor& input_tensor_v,
        const std::optional<ttnn::Tensor>& joint_tensor_q,
        const std::optional<ttnn::Tensor>& joint_tensor_k,
        const std::optional<ttnn::Tensor>& joint_tensor_v,
        ttnn::Tensor& persistent_output_buffer_k,
        ttnn::Tensor& persistent_output_buffer_v,
        const std::string& joint_strategy,
        // The tensor form transports the live length on-device so one captured trace replays at
        // different lengths (its placeholder is the padded ring total).
        const LogicalLength& logical_n,
        operations::transformer::SDPAProgramConfig program_config,
        int32_t dim,
        const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
        uint32_t num_links,
        uint32_t cluster_axis,
        const MeshDevice& mesh_device,
        ttnn::ccl::Topology topology,
        std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
        std::optional<float> scale = std::nullopt,
        std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
        uint32_t num_workers_per_link = 1,
        uint32_t num_buffers_per_channel = 8);
};

ttnn::Tensor flash_mla_prefill(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    uint32_t head_dim_v,
    const std::optional<ttnn::Tensor>& input_tensor_v = std::nullopt,
    const std::optional<ttnn::Tensor>& attn_mask = std::nullopt,
    bool is_causal = true,
    std::optional<float> scale = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<operations::transformer::SDPAProgramConfig> program_config = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt);

ttnn::Tensor chunked_flash_mla_prefill(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    uint32_t head_dim_v,
    const ttnn::Tensor& page_table_tensor,
    int64_t chunk_start_idx,
    std::optional<float> scale = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<operations::transformer::SDPAProgramConfig> program_config = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt);

ttnn::Tensor ring_distributed_scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    uint32_t ring_size,
    std::optional<uint32_t> ring_id =
        std::nullopt,  // Optional: if provided, uses this value; if nullopt, infers from device coordinate
    std::optional<float> scale = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<operations::transformer::SDPAProgramConfig>& program_config = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    const std::optional<ttnn::Tensor>& page_table = std::nullopt,
    std::optional<int64_t> chunk_start_idx = std::nullopt);

}  // namespace ttnn::transformer
