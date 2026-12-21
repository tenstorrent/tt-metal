// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_nanobind.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "sdpa.hpp"
#include "sol_sdpa.hpp"
#include "sparse_sdpa.hpp"
#include "sparse_sdpa_msa.hpp"
#include "sparse_ring_sdpa.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::transformer {

namespace {
std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> ring_joint_scaled_dot_product_attention_wrapper(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const std::optional<ttnn::Tensor>& joint_tensor_q,
    const std::optional<ttnn::Tensor>& joint_tensor_k,
    const std::optional<ttnn::Tensor>& joint_tensor_v,
    ttnn::Tensor& persistent_output_buffer_k,
    ttnn::Tensor& persistent_output_buffer_v,
    const std::string& joint_strategy,
    const ttnn::transformer::LogicalLength& logical_n,
    const ttnn::transformer::LogicalLength& logical_l,
    const SDPAProgramConfig& program_config,
    std::optional<float> scale,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    uint32_t num_links,
    uint32_t cluster_axis,
    const MeshDevice& mesh_device,
    ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    CoreCoord ccl_core_grid_offset,
    bool use_column_major_ccl,
    bool is_causal,
    bool is_balanced,
    bool is_cross,
    std::optional<uint32_t> kv_cache_batch_idx,
    std::optional<uint32_t> kv_actual_isl,
    const std::optional<ttnn::Tensor>& attention_sink,
    std::optional<uint32_t> sliding_window_size,
    bool circular_kv_cache,
    const std::optional<ttnn::Tensor>& persistent_output_buffer_joint_k,
    const std::optional<ttnn::Tensor>& persistent_output_buffer_joint_v,
    const std::optional<ttnn::Tensor>& slot_id,
    const std::optional<ttnn::Tensor>& kv_actual_isl_tensor,
    std::optional<uint32_t> kv_cache_num_layers,
    std::optional<uint32_t> kv_cache_layer_idx,
    const std::optional<ttnn::Tensor>& kv_valid_end_tensor,
    bool dynamic_local_n,
    bool output_concat_heads,
    bool v_heads_in_row) {
    auto strategy = use_column_major_ccl ? ttnn::ccl::CoreAllocationStrategy::COL_MAJOR
                                         : ttnn::ccl::CoreAllocationStrategy::ROW_MAJOR;

    auto outputs = ttnn::transformer::ring_joint_scaled_dot_product_attention(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        joint_tensor_q,
        joint_tensor_k,
        joint_tensor_v,
        persistent_output_buffer_k,
        persistent_output_buffer_v,
        joint_strategy,
        logical_n,
        logical_l,
        program_config,
        dim,
        multi_device_global_semaphore,
        num_links,
        cluster_axis,
        mesh_device,
        topology,
        subdevice_id,
        ccl_core_grid_offset,
        is_causal,
        is_balanced,
        is_cross,
        scale,
        compute_kernel_config,
        strategy,
        kv_cache_batch_idx,
        kv_actual_isl,
        attention_sink,
        sliding_window_size,
        circular_kv_cache,
        persistent_output_buffer_joint_k,
        persistent_output_buffer_joint_v,
        slot_id,
        kv_actual_isl_tensor,
        kv_cache_num_layers,
        kv_cache_layer_idx,
        kv_valid_end_tensor,
        dynamic_local_n,
        output_concat_heads,
        v_heads_in_row);
    return outputs;
}

std::tuple<ttnn::Tensor, ttnn::Tensor> ring_mla_wrapper(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_kv,
    ttnn::Tensor& persistent_output_buffer_kv,
    uint32_t head_dim_v,
    std::size_t logical_n,
    const SDPAProgramConfig& program_config,
    std::optional<float> scale,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    uint32_t num_links,
    std::optional<uint32_t> cluster_axis,
    const MeshDevice& mesh_device,
    ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    CoreCoord ccl_core_grid_offset,
    bool use_column_major_ccl,
    bool is_balanced,
    std::optional<uint32_t> kv_cache_batch_idx,
    std::optional<uint32_t> kv_actual_isl,
    const std::optional<ttnn::Tensor>& slot_id,
    const std::optional<ttnn::Tensor>& kv_actual_isl_tensor,
    std::optional<uint32_t> kv_cache_num_layers,
    std::optional<uint32_t> kv_cache_layer_idx,
    const std::optional<ttnn::Tensor>& kv_valid_end_tensor) {
    auto strategy = use_column_major_ccl ? ttnn::ccl::CoreAllocationStrategy::COL_MAJOR
                                         : ttnn::ccl::CoreAllocationStrategy::ROW_MAJOR;
    return ttnn::transformer::ring_mla(
        input_tensor_q,
        input_tensor_kv,
        persistent_output_buffer_kv,
        head_dim_v,
        logical_n,
        program_config,
        dim,
        multi_device_global_semaphore,
        num_links,
        cluster_axis,
        mesh_device,
        topology,
        subdevice_id,
        ccl_core_grid_offset,
        is_balanced,
        scale,
        compute_kernel_config,
        strategy,
        kv_cache_batch_idx,
        kv_actual_isl,
        slot_id,
        kv_actual_isl_tensor,
        kv_cache_num_layers,
        kv_cache_layer_idx,
        kv_valid_end_tensor);
}

ttnn::Tensor sparse_ring_sdpa_wrapper(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& block_mask,
    const std::optional<ttnn::Tensor>& pooled_k,
    const std::optional<ttnn::Tensor>& pooled_v,
    ttnn::Tensor& persistent_output_buffer_k,
    ttnn::Tensor& persistent_output_buffer_v,
    std::size_t logical_n,
    const SDPAProgramConfig& program_config,
    std::optional<float> scale,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    uint32_t num_links,
    uint32_t cluster_axis,
    const MeshDevice& mesh_device,
    ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    CoreCoord ccl_core_grid_offset,
    bool use_column_major_ccl,
    uint32_t block_size,
    std::optional<uint32_t> q_blocks_per_pass,
    const std::optional<ttnn::Tensor>& block_counts,
    const std::optional<ttnn::Tensor>& logical_n_tensor) {
    return ttnn::transformer::sparse_ring_sdpa(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        block_mask,
        pooled_k,
        pooled_v,
        persistent_output_buffer_k,
        persistent_output_buffer_v,
        logical_n,
        program_config,
        dim,
        multi_device_global_semaphore,
        num_links,
        cluster_axis,
        mesh_device,
        topology,
        subdevice_id,
        ccl_core_grid_offset,
        scale,
        compute_kernel_config,
        use_column_major_ccl ? ttnn::ccl::CoreAllocationStrategy::COL_MAJOR
                             : ttnn::ccl::CoreAllocationStrategy::ROW_MAJOR,
        block_size,
        q_blocks_per_pass,
        block_counts,
        logical_n_tensor);
}

ttnn::Tensor sol_sdpa_wrapper(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    float tau,
    const std::string& thresh_type,
    std::optional<float> scale,
    std::optional<std::size_t> logical_n,
    const std::optional<ttnn::Tensor>& logical_n_tensor,
    int32_t band,
    uint32_t sink_tokens,
    const std::optional<std::vector<std::pair<uint32_t, uint32_t>>>& sink_ranges,
    bool dense_prefix_queries,
    const std::optional<ttnn::Tensor>& exact_block_mask,
    uint32_t block_size,
    const std::optional<SDPAProgramConfig>& program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<ttnn::Tensor>& density_stats) {
    return ttnn::transformer::sol_sdpa(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        tau,
        thresh_type,
        scale,
        logical_n,
        logical_n_tensor,
        band,
        sink_tokens,
        sink_ranges,
        dense_prefix_queries,
        exact_block_mask,
        block_size,
        program_config,
        compute_kernel_config,
        memory_config,
        density_stats);
}

ttnn::Tensor sol_ring_sdpa_wrapper(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    ttnn::Tensor& persistent_output_buffer_k,
    ttnn::Tensor& persistent_output_buffer_v,
    std::size_t logical_n,
    const SDPAProgramConfig& program_config,
    std::optional<float> scale,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    uint32_t num_links,
    uint32_t cluster_axis,
    const MeshDevice& mesh_device,
    ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    CoreCoord ccl_core_grid_offset,
    bool use_column_major_ccl,
    float tau,
    const std::string& thresh_type,
    int32_t band,
    uint32_t sink_tokens,
    const std::optional<std::vector<std::pair<uint32_t, uint32_t>>>& sink_ranges,
    bool dense_prefix_queries,
    const std::optional<ttnn::Tensor>& exact_block_mask,
    const std::optional<ttnn::Tensor>& logical_n_tensor,
    uint32_t block_size,
    const std::optional<std::vector<GlobalSemaphore>>& pooled_ag_semaphores,
    const std::optional<ttnn::Tensor>& density_stats) {
    return ttnn::transformer::sol_ring_sdpa(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        persistent_output_buffer_k,
        persistent_output_buffer_v,
        logical_n,
        program_config,
        dim,
        multi_device_global_semaphore,
        num_links,
        cluster_axis,
        mesh_device,
        topology,
        subdevice_id,
        ccl_core_grid_offset,
        scale,
        compute_kernel_config,
        use_column_major_ccl ? ttnn::ccl::CoreAllocationStrategy::COL_MAJOR
                             : ttnn::ccl::CoreAllocationStrategy::ROW_MAJOR,
        tau,
        thresh_type,
        band,
        sink_tokens,
        sink_ranges,
        dense_prefix_queries,
        exact_block_mask,
        logical_n_tensor,
        block_size,
        pooled_ag_semaphores,
        density_stats);
}

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> exp_ring_joint_scaled_dot_product_attention_wrapper(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const std::optional<ttnn::Tensor>& joint_tensor_q,
    const std::optional<ttnn::Tensor>& joint_tensor_k,
    const std::optional<ttnn::Tensor>& joint_tensor_v,
    ttnn::Tensor& persistent_output_buffer_k,
    ttnn::Tensor& persistent_output_buffer_v,
    const std::string& joint_strategy,
    const ttnn::transformer::LogicalLength& logical_n,
    const SDPAProgramConfig& program_config,
    std::optional<float> scale,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    uint32_t num_links,
    uint32_t cluster_axis,
    const MeshDevice& mesh_device,
    ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    uint32_t num_workers_per_link,
    uint32_t num_buffers_per_channel) {
    return ttnn::transformer::ExecuteExpRingJointAttention::invoke(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        joint_tensor_q,
        joint_tensor_k,
        joint_tensor_v,
        persistent_output_buffer_k,
        persistent_output_buffer_v,
        joint_strategy,
        logical_n,
        program_config,
        dim,
        multi_device_global_semaphore,
        num_links,
        cluster_axis,
        mesh_device,
        topology,
        subdevice_id,
        scale,
        compute_kernel_config,
        num_workers_per_link,
        num_buffers_per_channel);
}

}  // namespace

namespace {
ttnn::Tensor flash_mla_prefill_wrapper(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const uint32_t head_dim_v,
    const std::optional<ttnn::Tensor>& attn_mask,
    bool is_causal,
    std::optional<float> scale,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<SDPAProgramConfig>& program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config) {
    return ttnn::transformer::flash_mla_prefill(
        input_tensor_q,
        input_tensor_k,
        head_dim_v,
        std::nullopt,
        attn_mask,
        is_causal,
        scale,
        memory_config,
        program_config,
        compute_kernel_config);
}

ttnn::Tensor flash_mla_prefill_wrapper_input_tensor(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const std::optional<ttnn::Tensor>& attn_mask,
    bool is_causal,
    std::optional<float> scale,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<SDPAProgramConfig>& program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config) {
    return ttnn::transformer::flash_mla_prefill(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v.logical_shape()[-1],
        input_tensor_v,
        attn_mask,
        is_causal,
        scale,
        memory_config,
        program_config,
        compute_kernel_config);
}

// Dispatch: chunk_start_idx_tensor present → flexible (runtime offset); else legacy (chunk_start_idx int).
// nanobind optional caster converts Python None|int at the wrapper boundary
// (GIL held); the body runs with the GIL released (call_guard applied by
// bind_function) and uses only C++ values.
ttnn::Tensor chunked_scaled_dot_product_attention_wrapper(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& page_table_tensor,
    std::optional<int64_t> chunk_start_idx_arg,
    std::optional<ttnn::Tensor> chunk_start_idx_tensor_opt,
    std::optional<float> scale,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<SDPAProgramConfig>& program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    std::optional<PagedCacheGeometryOverride> paged_cache_geometry,
    std::optional<uint32_t> sliding_window_size,
    const std::optional<ttnn::Tensor>& attention_sink) {
    if (chunk_start_idx_tensor_opt.has_value()) {
        return ttnn::transformer::chunked_scaled_dot_product_attention(
            input_tensor_q,
            input_tensor_k,
            input_tensor_v,
            page_table_tensor,
            chunk_start_idx_tensor_opt.value(),
            scale,
            memory_config,
            program_config,
            compute_kernel_config,
            paged_cache_geometry,
            sliding_window_size,
            attention_sink);
    }
    if (!chunk_start_idx_arg.has_value()) {
        throw std::runtime_error(
            "chunk_start_idx (int) is required for legacy chunked SDPA. For flexible path use "
            "chunk_start_idx_tensor=...");
    }
    return ttnn::transformer::chunked_scaled_dot_product_attention(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        page_table_tensor,
        *chunk_start_idx_arg,
        scale,
        memory_config,
        program_config,
        compute_kernel_config,
        paged_cache_geometry,
        sliding_window_size,
        attention_sink);
}

}  // namespace

void bind_sdpa(nb::module_& mod) {
    nb::enum_<ttnn::transformer::SparseKVFormat>(mod, "SparseKVFormat")
        .value("BF16", ttnn::transformer::SparseKVFormat::BF16)
        .value("FP8_E4M3", ttnn::transformer::SparseKVFormat::FP8_E4M3)
        .value("SCALED_FP8", ttnn::transformer::SparseKVFormat::SCALED_FP8);

    const auto* const doc =
        R"doc(
        Causal scaled dot product attention. `is_causal` defaults to `true` and is mutually exclusive
        with `attn_mask`, so pass `is_causal=False` when supplying a mask.
        The implementation is FlashAttention-2."

        Accepts a `SDPAProgramConfig` which specifies the grid size and chunk tiles in the Q and K sequence lengths. The op parallelizes over `b`, `nqh`, and Q's `s` dimension.

        Args:
            input_tensor_q (ttnn.Tensor): the input tensor.          [b x nqh x s x dh]
            input_tensor_k (ttnn.Tensor): the input tensor.          [b x nkv x s x dh]
            input_tensor_v (ttnn.Tensor): the input tensor.          [b x nkv x s x dh]

        Keyword args:
            attn_mask (ttnn.Tensor, optional): Defaults to `None`. Shape [b x nqh x s x s] where batch and head dims can each be 1 for broadcasting.
            is_causal (bool): Defaults to `true`.
            scale (float, optional): Defaults to `None`.
            sliding_window_size (int, optional): Defaults to `None`. Size of sliding window for attention. If provided && is_causal, only attends to the last `sliding_window_size` tokens. If provided && !is_causal, attends to a window of size `sliding_window_size` centered at the current position.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            program_config (SDPAProgramConfig, optional): Defaults to `None`.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): Defaults to `None`.
            attention_sink (ttnn.Tensor, optional): Defaults to `None`. [1 x nqh x 1 x 1]. Single attention sink value per head. The kernel will efficiently replicate this value across all query positions.
            cu_window_seqlens (ttnn.Tensor, optional): Defaults to `None`. 1D int32/uint32 ROW_MAJOR tensor of cumulative window boundaries [0, w1, w1+w2, ..., s]. When provided, computes block-diagonal (windowed) attention where each token attends only within its window; the mask is built on-device. With `is_causal=False` a token attends to its whole window; with `is_causal=True` token t in window [cu[i], cu[i+1]) attends to cu[i]..t (packed variable-length causal sequences). Mutually exclusive with attn_mask/sliding_window_size.
            windowed_q_token_offset (int): Defaults to `0`. Windowed mode only. Global row index of Q row 0, for a Q holding a contiguous slice of a longer sequence: Q and the output are indexed locally while `cu_window_seqlens` and K/V stay global, so this locates the slice among the windows. Must be a multiple of TILE_HEIGHT, and `offset + Sq` must not exceed `Sk`. Use it to split the Q dimension across devices under sequence parallelism.
            windowed_q_token_offset_tensor (ttnn.Tensor, optional): Defaults to `None`. Windowed mode only. The per-device form of `windowed_q_token_offset`: a 1-element int32/uint32 ROW_MAJOR on-device tensor holding the same global row index; when provided it overrides the scalar. Every device runs the same cached program, so a scalar cannot differ across a mesh -- shard this tensor on the sequence-parallel mesh axis (e.g. `arange(sp) * local_seq_len`) so each device reads its own shard's origin. The scalar's constraints apply to each device's value (a multiple of TILE_HEIGHT; `offset + Sq <= Sk`) but cannot be validated host-side -- they are the caller's responsibility.
            output_concat_heads (bool): Defaults to `False`. Write the heads side by side as [b x 1 x s x nqh*dh] (what `nlp_concat_heads` produces from the default layout) without that op. Plain SDPA only.
            attn_mask_block_map (ttnn.Tensor, optional): Defaults to `None`. Non causal with `attn_mask` only. [Bm x Hm x ceil(Sq / q_chunk) x ceil(Sk / k_chunk)] int32/uint32 ROW_MAJOR with the mask's batch and head dims, nonzero where a (q chunk, k chunk) block of the mask has a visible entry. Blocks flagged 0 are not read or computed; rows whose every block is 0 are unspecified. Heads whose K/V chunks are forwarded between their cores keep those chains, and stream every block, while fewer than 40 percent of the blocks in a sample of the map's rows are masked; skipping blocks pays only past that.


        Grouped-query attention (non-causal, `nqh > nkh`) is scheduled automatically. Cores working on the query
        heads of one KV head can share its K/V (read once, then forwarded core to core). With a single K chunk
        (`k_chunk_size >= s`, `fp32_dest_acc_en=False`), each core also keeps a KV head's K/V across its consecutive
        query chunks instead of re-reading it. When `q_chunk_size` does not divide `s`, a query chunk may run on into
        the next query head of its group if that lowers the most query chunks any core runs (no `attn_mask`, no
        `attention_sink`, tile-aligned unpadded `s`, `nkh == nvh`). None of this changes the output layout. Head
        crossing can change the rounding of some rows with `fp32_dest_acc_en=False`, not the accuracy.

        Returns:
            ttnn.Tensor: the output tensor [b x nqh x s x dh] (or [b x 1 x s x nqh*dh] with output_concat_heads).

        )doc";

    ttnn::bind_function<"scaled_dot_product_attention", "ttnn.transformer.">(
        mod,
        doc,
        &ttnn::transformer::scaled_dot_product_attention,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v").noconvert(),
        nb::kw_only(),
        nb::arg("attn_mask") = nb::none(),
        nb::arg("is_causal").noconvert() = true,
        nb::arg("scale") = nb::none(),
        nb::arg("sliding_window_size") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("program_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("attention_sink") = nb::none(),
        nb::arg("cu_window_seqlens") = nb::none(),
        nb::arg("windowed_q_token_offset") = 0,
        nb::arg("windowed_q_token_offset_tensor") = nb::none(),
        nb::arg("output_concat_heads") = false,
        nb::arg("attn_mask_block_map") = nb::none());

    ttnn::bind_function<"sparse_sdpa", "ttnn.transformer.">(
        mod,
        R"doc(
        Sparse MLA prefill (DeepSeek DSA), Blackhole single-chip. softmax(Q@Kᵀ·scale masked)@V over the
        top-k selected latents per query token; V = kv[..., :v_dim]. Masking is baked into `indices`
        (0xFFFFFFFF = masked; sentinels are a contiguous tail). Inputs are ROW-MAJOR DRAM-interleaved.
        K_DIM (the q/kv head dim) is taken from the tensors.

        Args:
            q (ttnn.Tensor):       [1, H, S, K_DIM] bf16 or fp8_e4m3 (H a multiple of 32)
            kv (ttnn.Tensor):      [1, 1, T, K_DIM] bf16/raw fp8, or one packed scaled-FP8 row per token;
                                   interpretation is selected only by `kv_format`, never inferred from width.
                                   The packed DSA row is [512 FP8 | 4 FP32 scales | 64 BF16 RoPE] = 656 bytes.
                                   Every scale must be a power of two from 2^-23 to 2^7: per_token_cast_to_fp8
                                   with round_scale_to_power_of_two=True, every 128-column block's max abs value at
                                   most 448 * 2^7 = 57344. The op does not check this; other scales give
                                   incorrect output.
                                   When cache_batch_idx is set, B may exceed 1 and kv may be ND-sharded.
            indices (ttnn.Tensor): [1, 1, S, TOPK] uint32
            v_dim (int):           width of V (leading v_dim cols of the K_DIM-wide cache); the output width.

        Keyword args:
            kv_format (SparseKVFormat): explicit physical/logical format of `kv`.
            attention_sink (ttnn.Tensor, optional): [1, 1, 1, H] unpadded interleaved ROW_MAJOR BF16
                tensor in DRAM. One scalar per head, shared across tokens. As in classic SDPA, the sink
                is multiplied by scale and contributes only to the softmax denominator. DeepSeek-V4
                sinks are already scaled logits: pass (model_sink / scale).reshape(1, 1, 1, H)
                (scale != 0) to contribute exp(model_sink). Defaults to None.
            scale (float, optional): defaults to K_DIM**-0.5.
            k_chunk_size (int): defaults to 128 (must divide TOPK, multiple of 32).
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional).
            cache_batch_idx (int, optional): select the batch slot of a shared [B, 1, T, K_DIM] kv cache.
                It is a dynamic runtime arg, so changing the slot does not recompile. Changing T also reuses the
                program for a plain interleaved cache, but recompiles for sharded or block-cyclic caches.
            block_cyclic_sp_axis (int, optional): when set (with block_cyclic_chunk_local), `indices` are NATURAL
                token positions and kv is stored block-cyclic across an SP-sharded cache; the kernel remaps each
                index natural->physical page on the fly (no host reorder needed). This is the MESH axis the cache
                was striped over: `sp` is read from the mesh shape on that axis (the op derives it, so it cannot
                disagree with the device). T % sp == 0 required. Both must be set together.
            block_cyclic_chunk_local (int, optional): the per-shard chunk length (chunk_size_global / sp).
                Required iff block_cyclic_sp_axis is set. Cross-checked against q's per-chip seq length: must be
                q_isl or tp*q_isl (tp = mesh_size/sp) — the only two values it can legally take.
            block_cyclic_cache_tp_sharded (bool): True = the cache is striped across ALL sp*tp devices (linear chip =
                sp_coord*tp + tp_coord), so stripes = sp*tp and per-stripe chunk = block_cyclic_chunk_local/tp.
            sub_core_grids (ttnn.CoreRangeSet, optional): restrict work to these cores (default: all cores of the
                first subdevice). Part of the program-cache key.
            memory_config (ttnn.MemoryConfig, optional): interleaved output in DRAM (default) or L1.
        Returns:
            ttnn.Tensor: [1, H, S, v_dim] ROW-MAJOR, interleaved, bf16 (for bf16 and fp8 q).
        )doc",
        &ttnn::transformer::sparse_sdpa,
        nb::arg("q").noconvert(),
        nb::arg("kv").noconvert(),
        nb::arg("indices").noconvert(),
        nb::arg("v_dim"),
        nb::kw_only(),
        nb::arg("kv_format"),
        nb::arg("scale") = nb::none(),
        nb::arg("k_chunk_size") = 128,
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("cache_batch_idx") = nb::none(),
        nb::arg("block_cyclic_sp_axis") = nb::none(),
        nb::arg("block_cyclic_chunk_local") = nb::none(),
        nb::arg("block_cyclic_cache_tp_sharded") = false,
        nb::arg("attention_sink") = nb::none(),
        nb::arg("sub_core_grids") = nb::none(),
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"sparse_sdpa_msa", "ttnn.transformer.">(
        mod,
        R"doc(
        MSA block-sparse prefill (MiniMax Sparse Attention), Blackhole single-chip.
        Attends the block_size-token K/V blocks named in `indices`; -1 (0xFFFFFFFF) sentinels mask a contiguous
        tail. Block selection bounds causality to block granularity; pass `chunk_start_idx` to additionally
        enforce a token-level causal mask on the diagonal block (required for correct causal prefill). RoPE and
        QK-norm are applied upstream.

        Args:
            q (ttnn.Tensor):       [1, H, S, d] bf16 | fp8_e4m3 ROW_MAJOR.
                                   H must be divisible by n_kv; H/n_kv may be 16 or a multiple of 32.
            k (ttnn.Tensor):       [B, n_kv, T, d] TILE bf16|bfloat8_b (B>1 only when indexed)
            v (ttnn.Tensor):       [B, n_kv, T, v_dim] TILE bf16|bfloat8_b
            indices (ttnn.Tensor): [1, n_kv, S, TOPK] uint32 block-ids (-1 = sentinel, contiguous tail).
                                   Each row must contain a valid block, and valid block ids must be < T / block_size.

        Keyword args:
            scale (float, optional): defaults to d to the power of -0.5.
            block_size (int): KV block size in tokens; defaults to 128. Must be a multiple of 32 and divide T.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional). fp8 q requires fp32_dest_acc_en.
            cache_batch_idx (int, optional): select the batch slot of a shared [B, n_kv, T, feature_dim] K/V cache.
                It is a dynamic runtime arg, so changing it (or T) does not recompile the kernels.
            chunk_start_idx (int, optional): global position of query row 0. When set, enforces a token-level
                causal mask on the diagonal block (the query's own block); toggling set/unset (None vs int)
		selects a different cached program. Requires bf16 q; fp8 q with this set is rejected.
            cluster_axis (int, optional): SP mesh axis used to derive the per-device chunk_start under
                sequence parallelism. Host-side only. Without a block-cyclic cache: chunk_start_idx + rank*S.
                With one: the KV writer's rotated per-device position, exact for a mid-slab (non-chunk-aligned)
                chunk_start_idx -- which must then be a multiple of 32 -- and the same geometry indexer_score_msa
                uses; a q also seq-sharded over the other mesh axis (block_cyclic_chunk_local == tp*S) takes its
                TP rank's S-row slice. Must equal block_cyclic_sp_axis.
            block_cyclic_sp_axis (int, optional): when set (with block_cyclic_chunk_local), the K/V cache is
                striped block-cyclic across SP on this mesh axis; the gather remaps each logical block id to its
                physical block in-kernel (invP), so no host reorder is needed. sp is read from the mesh.
            block_cyclic_chunk_local (int, optional): per-shard chunk length (chunk_size_global / sp). Required
                iff block_cyclic_sp_axis is set; cross-checked against q (must equal q_isl or tp*q_isl).
            enable_kv_block_cache (bool): per-core L1 cache for the gathered K/V blocks: a block selected again by
                a later query on the same core is read from L1 instead of DRAM; output is byte-identical either
                way. The slot count is sized per call from the free L1 (an estimate, not a reservation) and baked
                into the program, so a trace replays the count it captured unchecked. Default False.

        Returns:
            ttnn.Tensor: [1, H, S, v_dim] ROW-MAJOR, dtype = q.

        Additional preconditions: d and v_dim must be multiples of 32; TOPK times 4 and output row bytes must meet
        device DRAM alignment.
        )doc",
        &ttnn::transformer::sparse_sdpa_msa,
        nb::arg("q").noconvert(),
        nb::arg("k").noconvert(),
        nb::arg("v").noconvert(),
        nb::arg("indices").noconvert(),
        nb::kw_only(),
        nb::arg("scale") = nb::none(),
        nb::arg("block_size") = 128,
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("cache_batch_idx") = nb::none(),
        nb::arg("chunk_start_idx") = nb::none(),
        nb::arg("cluster_axis") = nb::none(),
        nb::arg("block_cyclic_sp_axis") = nb::none(),
        nb::arg("block_cyclic_chunk_local") = nb::none(),
        nb::arg("enable_kv_block_cache") = false);

    const auto* const chunked_doc =
        R"doc(
        Chunked causal scaled dot product attention for paged KV cache and long sequences.
        Processes one Q chunk at a time; K/V are provided as paged cache. The page table
        maps virtual block indices to physical blocks. Two calling conventions:

        **Legacy (chunk_start_idx as int):**
        Pass ``chunk_start_idx`` (integer). The offset is fixed at dispatch time. Use when
        iterating chunks from Python and passing a new scalar each call. Program is cached
        per (config, chunk_start_idx) for the first chunk; later chunks reuse when possible.

        **Flexible (chunk_start_idx_tensor):**
        Pass ``chunk_start_idx_tensor`` (ttnn.Tensor of shape [1], dtype int32) on device.
        The kernel reads the start index from device memory at runtime. Use for:

        - Trace capture/replay: capture one SDPA call, then replay with different
          chunk_start_idx by updating the tensor on device (no recompile).
          One program handles variable prefix lengths by updating the tensor each step.

        The program is compiled once (fixed max page table size); the trace key does not
        include the runtime offset.

        Args:
            input_tensor_q (ttnn.Tensor): Q chunk.          [b x nqh x chunk_s x dh]
            input_tensor_k (ttnn.Tensor): Paged K cache.    [max_blocks x nkv x block_s x dh]
            input_tensor_v (ttnn.Tensor): Paged V cache.    [max_blocks x nkv x block_s x dh]
            page_table_tensor (ttnn.Tensor): Page table.    [b x num_pages], int32.
            chunk_start_idx (int, optional): Legacy: absolute sequence index for this chunk.
                Must be a multiple of program_config.q_chunk_size.
                Must be a multiple of program_config.k_chunk_size (workaround for https://github.com/tenstorrent/tt-metal/issues/35225)
                Omit when using chunk_start_idx_tensor.
            chunk_start_idx_tensor (ttnn.Tensor, optional): Flexible: device tensor [1] int32
                holding the chunk start index; read at runtime. Use for trace or prefix caching.
                Must be a multiple of program_config.q_chunk_size.
                Must be a multiple of program_config.k_chunk_size (workaround for https://github.com/tenstorrent/tt-metal/issues/35225)

        Keyword args:
            scale (float, optional): Defaults to `None`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            program_config (SDPAProgramConfig, optional): Defaults to `None`.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): Defaults to `None`.
            paged_cache_geometry (PagedCacheGeometryOverride, optional): Geometry override for
                an HMA-shared paged cache. When the K/V cache was allocated for a different
                layer's view, pass this call's view with both `block_size` and `num_kv_heads`
                set; Q drives head_dim and the per-block element count must be invariant.
                Defaults to the cache's declared shape.
            sliding_window_size (int, optional): Sliding window in absolute positions; each query
                at absolute position p attends to keys in (p - window, p]. Defaults to `None`.
            attention_sink (ttnn.Tensor, optional): Per-head learned sink logit [1 x nqh x 1 x 1],
                as for `scaled_dot_product_attention`. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor [b x nqh x s x dh].

        )doc";

    ttnn::bind_function<"chunked_scaled_dot_product_attention", "ttnn.transformer.">(
        mod,
        chunked_doc,
        &chunked_scaled_dot_product_attention_wrapper,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v").noconvert(),
        nb::arg("page_table_tensor").noconvert(),
        nb::arg("chunk_start_idx") = nb::none(),
        nb::kw_only(),
        nb::arg("chunk_start_idx_tensor") = nb::none(),
        nb::arg("scale") = nb::none(),
        nb::arg("memory_config").noconvert() = nb::none(),
        nb::arg("program_config").noconvert() = nb::none(),
        nb::arg("compute_kernel_config").noconvert() = nb::none(),
        nb::arg("paged_cache_geometry").noconvert() = nb::none(),
        nb::arg("sliding_window_size") = nb::none(),
        nb::arg("attention_sink").noconvert() = nb::none());

    const auto* const joint_doc = R"doc(
        JointAttention operation that efficiently performs non-causal attention over two
        sets of query, key, and value tensors. Internally, these are concatenated in the sequence
        dimension (joint_strategy = "rear"), then attention is computed once. The
        output is split ("sliced") into two parts: one for the original Q/K/V chunk,
        and one for the joint Q/K/V chunk.

        This op handles optional padding via an attention mask to omit padded tokens from
        both the "original" and "joint" sequences.

        Args:
            input_tensor_q (ttnn.Tensor): Original queries  [b x nh x N x dh].
            input_tensor_k (ttnn.Tensor): Original keys     [b x nh x N x dh].
            input_tensor_v (ttnn.Tensor): Original values   [b x nh x N x dh].

            joint_tensor_q (ttnn.Tensor): Joint queries     [b x nh x L x dh].
            joint_tensor_k (ttnn.Tensor): Joint keys        [b x nh x L x dh].
            joint_tensor_v (ttnn.Tensor): Joint values      [b x nh x L x dh].

        Keyword args:
            joint_strategy (str): Strategy for joint attention. Must be "rear".
            program_config (ttnn.SDPAProgramConfig)
            scale (float, optional): Scale factor for QK^T. Defaults to None.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional):Defaults to None.

        Returns:
            (ttnn.Tensor, ttnn.Tensor):
              - The attention output for the original Q/K/V shape [b x nh x N x dh].
              - The attention output for the joint Q/K/V shape    [b x nh x L x dh].
        )doc";

    ttnn::bind_function<"joint_scaled_dot_product_attention", "ttnn.transformer.">(
        mod,
        joint_doc,
        &ttnn::transformer::joint_scaled_dot_product_attention,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v").noconvert(),
        nb::arg("joint_tensor_q").noconvert(),
        nb::arg("joint_tensor_k").noconvert(),
        nb::arg("joint_tensor_v").noconvert(),
        nb::kw_only(),
        nb::arg("joint_strategy"),
        nb::arg("program_config").noconvert(),
        nb::arg("scale") = nb::none(),
        nb::arg("compute_kernel_config").noconvert() = nb::none());

    const auto* const ring_joint_doc = R"doc(
        RingJointAttention operation supports both:

        - efficient non-causal attention over two sets of query, key, and value tensors, where the first set is sharded across devices in the sequence dimension.
          Internally, these are concatenated in the sequence dimension (joint_strategy = "rear"),
          then attention is computed once. The output is split ("sliced") into two parts: one for the original Q/K/V chunk,
          and one for the joint Q/K/V chunk.
        - funtional causal attention over a single set of query, key and value tensors with the option of handling zig-zag load balancing across devices.

        This op handles optional padding via an attention mask to omit padded tokens from
        both the "original" and "joint" sequences.

        Since N must be divisible by the number of devices, the logical N must be passed in.

        Args:
            input_tensor_q (ttnn.Tensor): Original queries  [b x nh x N/num_devices x dh].
            input_tensor_k (ttnn.Tensor): Original keys     [b x nh x N/num_devices x dh].
            input_tensor_v (ttnn.Tensor): Original values [b x nhv x N/num_devices x dv].

            joint_tensor_q (ttnn.Tensor, optional): Joint queries     [b x nh x L x dh]. Defaults to None.
            joint_tensor_k (ttnn.Tensor, optional): Joint keys        [b x nh x L x dh]. Defaults to None.
            joint_tensor_v (ttnn.Tensor, optional): Joint values [b x nhv x L x dv].
                Defaults to None when L == 0.

        Keyword args:
            persistent_output_buffer_k (ttnn.Tensor): Persistent buffer for gathered K tensor.
            persistent_output_buffer_v (ttnn.Tensor): Persistent buffer for gathered V tensor.
            joint_strategy (str): Strategy for joint attention. Must be "rear".
            logical_n (int or ttnn.Tensor): The logical sequence length N before sharding across devices.
                A single-valued int32/uint32 device tensor is read on-device each dispatch, so one captured
                trace can replay at different lengths (rewrite the tensor between replays). Not supported
                with sliding-window attention, chunked-shaped prefill, or the kv_actual_isl KV-pad path.
            logical_l (int or ttnn.Tensor, optional): The full prompt (joint) sequence length L before sharding.
                Pass the full L when joint_tensor_q/k/v are sharded L/P per device.
                Omit (or pass 0) when the joint is replicated; that is the default, backward-compatible path.
                The scalar form infers sharded only when per-device joint seq < logical_l (a scalar equal to
                the per-device length still resolves to replicated). The tensor form makes the value
                trace-dynamic and ALWAYS selects the sharded path (its placeholder is the padded ring total),
                so never pass a tensor with a replicated joint. Requires joint tensors present and ring_size > 1.
            program_config (ttnn.SDPAProgramConfig): Program configuration for the operation.
            scale (float, optional): Scale factor for QK^T. Defaults to None.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): Defaults to None.
            dim (int): Dimension along which to perform the ring all-gather operation.
            multi_device_global_semaphore (List[ttnn.GlobalSemaphore]): Global semaphores for multi-device synchronization.
            num_links (int): Number of communication links to use for ring all-gather.
            cluster_axis (int): Axis of the mesh device along which to perform the all-gather.
            mesh_device (ttnn.MeshDevice): Multi-device mesh for distributed computation.
            topology (ttnn.ccl.Topology): Communication topology (Ring or Linear).
            subdevice_id (Optional[tt.tt_metal.SubDeviceId]): Sub-device identifier. Defaults to None.
            ccl_core_grid_offset (ttnn.CoreCoord): Core grid offset for CCL operations.
            use_column_major_ccl (bool, optional): If True, allocate CCL worker cores in column-major order.
                This places CCL workers in a column (useful when reserving the last column for CCL).
                If False (default), uses row-major allocation. Defaults to False.
            is_causal (bool): Whether to use causal attention masking. Defaults to False.
            is_balanced (bool): Whether to use balanced attention computation. Defaults to False.
            is_cross (bool): Whether to use non-causal cross-attention (short Q, long K/V). Defaults to False.
            kv_cache_batch_idx (int, optional): Selects the shared K/V cache batch slot when K and V are full caches.
            kv_actual_isl (int, optional): Prior valid global KV length before this fixed-size chunk.
                When passed, enables KV-pad-aware rotation and derives current valid tokens as
                logical_n - kv_actual_isl.
            attention_sink (ttnn.Tensor, optional): Per-query-head attention sink with logical shape
                [1 x nqh x 1 x 1], sharded across the tensor-parallel head axis and replicated across
                the sequence-parallel ring. The ring-attention sink path requires BF16, streaming
                compute, causal separate-K/V attention, and supports both full-causal and
                sliding-window attention. Defaults to None.
            sliding_window_size (int, optional): Causal attention window in tokens. The ring reader and
                compute kernels prune K chunks outside the window. Ring attention currently supports the
                SP4/SP8 chunked prefill with BF16 Q, BFP8_B K/V, matching K/V heads, Q blocks 64/128,
                K blocks 128, and no joint tokens. The rounded window must fit one local Q slab.
                KV-pad rotation supports tile-aligned starts and partial groups natively. Compact K/V
                buffers need two predecessor-halo slots for wrapped Q. Metadata traces that may wrap Q
                must reserve both slots; one-slot traces must never require a second tail on replay.
                Each slot holds ceil((window - 1) / 128) * 128 tokens. Violating the one-slot contract
                triggers a device assertion when enabled. With assertions disabled, all metadata consumers
                fall back to prefix zero to keep accesses in bounds; outputs from that invalid replay
                must be discarded.
            circular_kv_cache (bool): The sliding KV cache is a circular buffer of whole chunk-sized
                slabs (chunk group g lives in local slab g % n_slabs; the writer wraps host-side). The
                slab count is derived on-device from the cache/Q geometry (>= 2 whole slabs required).
                logical_n / kv_actual_isl stay TRUE ABSOLUTE values. Requires sliding_window_size +
                kv_actual_isl with complete aligned groups. The metadata path is unsupported.
                Defaults to False.
            persistent_output_buffer_joint_k (ttnn.Tensor, optional): Persistent buffer for the
                gathered joint K tensor [b x nhv x L x dv]. Allocated internally when omitted.
            persistent_output_buffer_joint_v (ttnn.Tensor, optional): Persistent buffer for the
                gathered joint V tensor [b x nhv x L x dv]. Allocated internally when omitted.
            slot_id (ttnn.Tensor, optional): Cache-user slot read on-device during trace replay.
                Must be a one-element UINT32 ROW_MAJOR DRAM tensor on the same mesh device as Q.
                Must be supplied together with kv_actual_isl_tensor. Defaults to None.
            kv_actual_isl_tensor (ttnn.Tensor, optional): Prior valid global KV length read on-device
                during trace replay. Has the same one-element UINT32 ROW_MAJOR DRAM contract as slot_id
                and must be supplied together with it. Its value must be tile-aligned and below cache
                capacity. Padded Q rows beyond the cache boundary are ignored. Defaults to None.
            kv_cache_num_layers (int, optional): Number of layers packed into each cache-user slot.
                None uses 1. The selected cache batch is
                slot_id[0] * kv_cache_num_layers + kv_cache_layer_idx.
            kv_cache_layer_idx (int, optional): Layer within the cache-user slot. None uses 0 and the
                value must be less than kv_cache_num_layers.
            dynamic_local_n (bool): Treat the per-chip padded sequence length as a runtime quantity: the program
                hash ignores it, so one cached program serves every per-chip length up to the persistent
                buffers' capacity, and a cache hit rewrites the per-core work split only when the length changed.
                Requires logical_n as a tensor, MHA or grouped GQA (more than one K head per chip) with a
                separate V, no joint tensors and no balanced or cross attention; causal attention is served
                unbalanced. The program config should then be fixed per capacity, not per length. Defaults to
                False.
            output_concat_heads (bool): False: the output is [b x nh x s x dh]. True: write it as
                [b x 1 x s x nh*dh], the heads side by side (what `nlp_concat_heads` makes of [b x nh x s x dh]).
                Non-causal, unbalanced MHA self-attention only, with a tile-aligned head dim. Defaults to False.
            v_heads_in_row (bool): False: V (and its persistent gathered buffer) is [b x nh x s x dh]. True: they
                are [b x 1 x s x nh*dh], the heads side by side as the QKV projection writes them, so V needs no head
                split. Non-causal, unbalanced MHA self-attention only, with a tile-aligned head dim. Defaults to
                False.
            kv_valid_end_tensor (ttnn.Tensor, optional): Global count of real tokens, read on-device;
                attention stops at the tile holding the last real token of a partially filled chunk. Output
                rows in the tiles past it are not written and hold unspecified values. Same one-element
                UINT32 contract as slot_id; requires the metadata path (slot_id / kv_actual_isl_tensor on
                chunked-shaped prefill) and no sliding window. Defaults to None.

        Chunked-prefill mode is entered implicitly when input_tensor_q's per-device seq
        length is less than input_tensor_k's (Q is the latest slab; K is the populated
        prefix from chunk 0 through the current chunk). The op derives chunk_size and
        the absolute Q-row offset from the shapes plus sp_size — no extra args needed.
        Chunked prefill is mathematically causal; callers must pass is_causal=True.
        When kv_cache_batch_idx is provided, input_tensor_k and input_tensor_v may be whole caches.
        The same kv_cache_batch_idx selects the K and V cache slot, and the full K/V sequence
        dimension is treated as valid. When kv_actual_isl is provided, the chunked path switches
        to KV-pad-aware rotation: logical_n remains the total valid KV length after this iteration,
        while kv_actual_isl marks the prior valid cache length before the current chunk.

        Metadata (trace-safe) path: slot_id / kv_actual_isl_tensor replace the host kv_cache_batch_idx /
        kv_actual_isl (mixing the two forms is rejected) and the cache batch is slot * kv_cache_num_layers +
        kv_cache_layer_idx on both forms. On chunked shapes the kernels derive the padded logical extent
        as min(kv_actual_isl[0] + chunk, cache_capacity). The current chunk's actual end is not supplied;
        callers discard padded outputs. Causality protects real query rows from future padding. One
        program and one trace serve aligned and rotated chunks at every depth.

        Returns:
            (ttnn.Tensor, ttnn.Tensor, ttnn.Tensor):
              - The attention output for the original Q/K/V shape [b x nh x N/num_devices x dv].
              - The attention output for the joint Q/K/V shape [b x nh x L/num_devices x dv] (or [b x nh x L x dv] on the replicated path).
              - The final log-sum-exp of the operation.           [b x nh x (N/num_devices + L/num_devices) x 1]
        )doc";

    ttnn::bind_function<"ring_joint_scaled_dot_product_attention", "ttnn.transformer.">(
        mod,
        ring_joint_doc,
        &ring_joint_scaled_dot_product_attention_wrapper,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v").noconvert(),
        nb::arg("joint_tensor_q") = nb::none(),
        nb::arg("joint_tensor_k") = nb::none(),
        nb::arg("joint_tensor_v") = nb::none(),
        nb::kw_only(),
        nb::arg("persistent_output_buffer_k").noconvert(),
        nb::arg("persistent_output_buffer_v").noconvert(),
        nb::arg("joint_strategy"),
        nb::arg("logical_n"),
        nb::arg("logical_l") = 0,
        nb::arg("program_config").noconvert(),
        nb::arg("scale") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("dim"),
        nb::arg("multi_device_global_semaphore"),
        nb::arg("num_links"),
        nb::arg("cluster_axis"),
        nb::arg("mesh_device"),
        nb::arg("topology"),
        nb::arg("subdevice_id") = nb::none(),
        nb::arg("ccl_core_grid_offset"),
        nb::arg("use_column_major_ccl") = false,
        nb::arg("is_causal").noconvert() = false,
        nb::arg("is_balanced").noconvert() = false,
        nb::arg("is_cross").noconvert() = false,
        nb::arg("kv_cache_batch_idx").noconvert() = nb::none(),
        nb::arg("kv_actual_isl").noconvert() = nb::none(),
        nb::arg("attention_sink") = nb::none(),
        nb::arg("sliding_window_size") = nb::none(),
        nb::arg("circular_kv_cache") = false,
        nb::arg("persistent_output_buffer_joint_k").noconvert() = nb::none(),
        nb::arg("persistent_output_buffer_joint_v").noconvert() = nb::none(),
        nb::arg("slot_id").noconvert() = nb::none(),
        nb::arg("kv_actual_isl_tensor").noconvert() = nb::none(),
        nb::arg("kv_cache_num_layers").noconvert() = nb::none(),
        nb::arg("kv_cache_layer_idx").noconvert() = nb::none(),
        nb::arg("kv_valid_end_tensor").noconvert() = nb::none(),
        nb::arg("dynamic_local_n") = false,
        nb::arg("output_concat_heads") = false,
        nb::arg("v_heads_in_row") = false);

    ttnn::bind_function<"sparse_ring_sdpa", "ttnn.transformer.">(
        mod,
        R"doc(
        Block-sparse ring attention with the ring all-gather of K/V fused, non-causal, no joint tokens, batch 1.

        Blocks are square, block_size (B) tokens. Per head and local B-row Q block, `block_mask` names the global
        B-token K/V blocks computed exactly, and nothing else is added to it. A Q block whose softmax has no entry at
        all (no kept block, and no pooled entry in kept-only mode) outputs zeros. Two modes:

        - Sol-Attn: pass pooled_k and pooled_v. Every other block enters the same softmax through one pooled entry:
          score q * mean(k), value mean(v), weighted by the block's token count. The pooled-entry column bias is
          generated on device.
        - Kept blocks only (e.g. the VSA fine branch): omit pooled_k and pooled_v. The softmax normalizes over the
          kept blocks.

        The op balances each mask's work over cores and devices on device, every call (traces included). Balancing
        across devices keeps three DRAM buffers the size of input_tensor_q, block_mask and the output for each
        cached program.

        Args:
            input_tensor_q (ttnn.Tensor): [1, H, N/ring_size, D] TILE, sequence-sharded on cluster_axis; bf16,
                bfloat8_b or bfloat4_b: k, v and the pooled tensors share one dtype; q has it or is bf16.
            input_tensor_k (ttnn.Tensor): [1, H, N/ring_size, D] TILE, all-gather input.
            input_tensor_v (ttnn.Tensor): [1, H, N/ring_size, D] TILE, all-gather input.
            block_mask (ttnn.Tensor): [1, H, nqb_pad, ring_size * nb_pad] uint32 ROW_MAJOR. Entry
                [0, h, qb, s * nb_pad + b] != 0 computes block b of shard s exactly for local Q block qb.
            pooled_k (ttnn.Tensor, optional): [1, H, ring_size * nb_pad, D] TILE in k's dtype, mean K per block
                (zero padding). Omit together with pooled_v for kept-blocks-only attention.
            pooled_v (ttnn.Tensor, optional): [1, H, ring_size * nb_pad, D] TILE in k's dtype, mean V per block.

        Keyword args:
            persistent_output_buffer_k (ttnn.Tensor): gathered K buffer.
            persistent_output_buffer_v (ttnn.Tensor): gathered V buffer.
            logical_n (int): logical (unpadded) global sequence length.
            program_config (ttnn.SDPAProgramConfig): q_chunk_size must be 64 (the compute block); k_chunk_size sets
                the K/V piece size and must be a multiple of 64. k_chunk_size None (the default, unset): the op
                derives it, the smallest multiple of 64 that fits the per-device rows in 128 pieces, at least
                256 rows. With logical_n_tensor it is derived per call on device from the call's rows, under a ceiling
                derived from the gathered capacity (which sizes the buffers); requires kept blocks only.
            scale (float, optional): defaults to D to the power of -0.5.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional).
            dim (int): all-gather dimension; must be the sequence dimension (2 or -2).
            multi_device_global_semaphore (List[ttnn.GlobalSemaphore]): all-gather semaphores.
            num_links (int), cluster_axis (int), mesh_device (ttnn.MeshDevice), topology (ttnn.Topology),
            subdevice_id (optional), ccl_core_grid_offset (ttnn.CoreCoord), use_column_major_ccl (bool):
                as ring_joint_scaled_dot_product_attention.
            block_size (int): rows per block_mask entry along each axis: 64, 128 or 256 (128 and 256 for VSA's
                128- / 256-token tiles). The kernels compute in 64-row blocks and nb_pad = round_up(ceil(N/ring_size
                / 64), 32) counts those; with F = block_size / 64 each entry covers F x F of them, F consecutive local
                Q blocks by F consecutive K blocks of one shard, and block_mask is [1, H, nqb_pad / F, ring_size *
                nb_pad / F]: entry [0, h, qb // F, s * nb_pad / F + b // F]. block_size > 64 is kept blocks only:
                pooled_k / pooled_v must be omitted. Defaults to 64.
            q_blocks_per_pass (int, optional): at most this many Q blocks per core per pass (1 to 32). Every core
                keeps its Q blocks and their softmax state in L1; when they do not fit, each core's blocks are split
                into the same number of passes and each pass replays the ring over the K/V gathered once. Defaults
                to None: the most blocks whose buffers fit L1. The pass count may not exceed the smallest number of
                blocks a working core holds.
            block_counts (ttnn.Tensor, optional): [1, 1, 1, ring_size * nb_pad] uint32 ROW_MAJOR, replicated: the
                real tokens of each global block, per 64-row block (0 to 64, real tokens first) at any block_size,
                for padding inside the sequence (e.g. VSA's ragged 4x4x4 tiles). Tokens past a block's count are never
                attended; a block of count 0 is never computed or pooled. Defaults to None: full blocks except the
                shard and logical_n tails.
            logical_n_tensor (ttnn.Tensor, optional): [1, 1, 1, 1] uint32 in DRAM, replicated: the logical length,
                read on device at every call (and trace replay), so the host may rewrite it in place
                (ttnn.copy_host_to_device_tensor) between calls. logical_n is then only a placeholder. The per-device
                rows N/ring_size are then a runtime quantity too: neither the length nor the rows are in the program
                cache key, so one program serves every length and every row count whose K/V fits the gathered
                buffers (their capacity); a cache hit at a new row count rewrites the row-derived runtime args.
                Requires interleaved Q/K/V with no padding past their rows (a multiple of 32), more than one head
                per device, a gathered capacity of ring_size x a multiple of 32 rows, at most 128 K pieces per shard,
                and block_mask, block_counts and pooled K/V laid out at one nb_pad for every row count (the
                capacity's): blocks of a shard at or past its runtime block count are padding. Defaults to None.

        Returns:
            ttnn.Tensor: [1, H, N/ring_size, D], same layout as input_tensor_q.
        )doc",
        &sparse_ring_sdpa_wrapper,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v").noconvert(),
        nb::arg("block_mask").noconvert(),
        nb::arg("pooled_k").noconvert() = nb::none(),
        nb::arg("pooled_v").noconvert() = nb::none(),
        nb::kw_only(),
        nb::arg("persistent_output_buffer_k").noconvert(),
        nb::arg("persistent_output_buffer_v").noconvert(),
        nb::arg("logical_n"),
        nb::arg("program_config").noconvert(),
        nb::arg("scale") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("dim"),
        nb::arg("multi_device_global_semaphore"),
        nb::arg("num_links"),
        nb::arg("cluster_axis"),
        nb::arg("mesh_device"),
        nb::arg("topology"),
        nb::arg("subdevice_id") = nb::none(),
        nb::arg("ccl_core_grid_offset"),
        nb::arg("use_column_major_ccl") = false,
        nb::arg("block_size") = 64,
        nb::arg("q_blocks_per_pass") = nb::none(),
        nb::arg("block_counts").noconvert() = nb::none(),
        nb::arg("logical_n_tensor").noconvert() = nb::none());

    ttnn::bind_function<"sol_sdpa", "ttnn.transformer.">(
        mod,
        R"doc(
        Unified single-device Sol-Attn (arXiv:2607.24027v1, Algorithm 1): on-the-fly block-sparse
        attention with proxy-score reuse and zero O(N_b^2) DRAM mask materialization.
        )doc",
        &sol_sdpa_wrapper,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v").noconvert(),
        nb::kw_only(),
        nb::arg("tau") = 1.0f,
        nb::arg("thresh_type") = "diag",
        nb::arg("scale") = nb::none(),
        nb::arg("logical_n") = nb::none(),
        nb::arg("logical_n_tensor").noconvert() = nb::none(),
        nb::arg("band") = 1,
        nb::arg("sink_tokens") = 0,
        nb::arg("sink_ranges") = nb::none(),
        nb::arg("dense_prefix_queries") = false,
        nb::arg("exact_block_mask").noconvert() = nb::none(),
        nb::arg("block_size") = 64,
        nb::arg("program_config").noconvert() = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("density_stats").noconvert() = nb::none());

    ttnn::bind_function<"sol_ring_sdpa", "ttnn.transformer.">(
        mod,
        R"doc(
        Unified sequence-parallel ring Sol-Attn (arXiv:2607.24027v1, Algorithm 1) with fused K/V
        ring all-gather, on-the-fly routing, proxy-score reuse, and zero O(N_b^2) DRAM block_mask.
        )doc",
        &sol_ring_sdpa_wrapper,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v").noconvert(),
        nb::kw_only(),
        nb::arg("persistent_output_buffer_k").noconvert(),
        nb::arg("persistent_output_buffer_v").noconvert(),
        nb::arg("logical_n"),
        nb::arg("program_config").noconvert(),
        nb::arg("scale") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("dim"),
        nb::arg("multi_device_global_semaphore"),
        nb::arg("num_links"),
        nb::arg("cluster_axis"),
        nb::arg("mesh_device"),
        nb::arg("topology"),
        nb::arg("subdevice_id") = nb::none(),
        nb::arg("ccl_core_grid_offset"),
        nb::arg("use_column_major_ccl") = false,
        nb::arg("tau") = 1.0f,
        nb::arg("thresh_type") = "diag",
        nb::arg("band") = 1,
        nb::arg("sink_tokens") = 0,
        nb::arg("sink_ranges") = nb::none(),
        nb::arg("dense_prefix_queries") = false,
        nb::arg("exact_block_mask").noconvert() = nb::none(),
        nb::arg("logical_n_tensor").noconvert() = nb::none(),
        nb::arg("block_size") = 64,
        nb::arg("pooled_ag_semaphores") = nb::none(),
        nb::arg("density_stats").noconvert() = nb::none());

    const auto* const ring_mla_doc = R"doc(
        Causal Ring MLA attention over a single KV tensor.

        K and V are represented by one tensor. QK uses the full KV head dimension and
        QKT@V uses the first head_dim_v columns as V. The V dimension must be smaller
        than K and tile aligned. The KV tensor must have one shared KV head.

        Args:
            input_tensor_q (ttnn.Tensor): Queries [b x nqh x N/num_devices x dh] (N/S under split KV).
            input_tensor_kv (ttnn.Tensor): Shared KV tensor [b x nkv x N/num_devices x dh].

        Keyword args:
            persistent_output_buffer_kv (ttnn.Tensor): Persistent buffer for gathered KV tensor.
            head_dim_v (int): Tile-aligned V hidden dimension, read from KV's prefix.
            logical_n (int): Logical global sequence length before sharding.
            program_config (ttnn.SDPAProgramConfig): Program configuration for the operation.
            scale (float, optional): Scale factor for QK^T. Defaults to None.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): Defaults to None.
            dim (int): Dimension for ring all-gather.
            multi_device_global_semaphore (List[ttnn.GlobalSemaphore]): Global semaphores for CCL synchronization.
            num_links (int): Number of CCL links.
            cluster_axis (int, optional): Mesh axis for an axis ring. Pass None for one full-mesh snake ring.
            mesh_device (ttnn.MeshDevice): Multi-device mesh.
            topology (ttnn.ccl.Topology): Communication topology.
            subdevice_id (Optional[tt.tt_metal.SubDeviceId]): Sub-device identifier. Defaults to None.
            ccl_core_grid_offset (ttnn.CoreCoord): Core grid offset for CCL workers.
            use_column_major_ccl (bool): If true, allocate CCL workers column-major. Defaults to False.
            is_balanced (bool): Whether to use balanced causal work distribution. Defaults to False.
            kv_cache_batch_idx (int, optional): Selects one batch slot from an indexed K/V cache. Defaults to None.
            kv_actual_isl (int, optional): Prior valid global KV length before this fixed-size chunk.
                When passed, enables KV-pad-aware rotation and derives current valid tokens as
                logical_n - kv_actual_isl.
            slot_id (ttnn.Tensor, optional): Cache-user slot read on-device during trace replay.
                Must be a one-element UINT32 ROW_MAJOR DRAM tensor on the same mesh device as Q.
                Must be supplied together with kv_actual_isl_tensor. Defaults to None.
            kv_actual_isl_tensor (ttnn.Tensor, optional): Prior valid global KV length read on-device
                during trace replay. Has the same one-element UINT32 ROW_MAJOR DRAM contract as slot_id
                and must be supplied together with it. Its value must be tile-aligned and below cache
                capacity. Padded Q rows beyond the cache boundary are ignored. Defaults to None.
            kv_cache_num_layers (int, optional): Number of layers packed into each cache-user slot.
                None uses 1. The selected cache batch is
                slot_id[0] * kv_cache_num_layers + kv_cache_layer_idx.
            kv_cache_layer_idx (int, optional): Layer within the cache-user slot. None uses 0 and the
                value must be less than kv_cache_num_layers.
            kv_valid_end_tensor (ttnn.Tensor, optional): Global count of real tokens, read on-device; attention
                stops at the tile holding the last real token of a partially filled chunk. Output rows in
                the tiles past it are not written and hold unspecified values. Same one-element UINT32
                contract as slot_id; requires the metadata path and no sliding window. Defaults to None.

        Metadata path and cache fold: as ring_joint_scaled_dot_product_attention (see its docstring).

        Split KV (cluster_axis=None only): Q is sequence-sharded over the S devices of mesh axis 0
        only (heads may be split over axis 1) while KV is sequence-sharded over all R devices;
        R/S must equal the size of mesh axis 1. Q and the output then hold N/S rows per device.
        A Q slab of s tiles spans R/S KV regions of s*S/R tiles per global chunk of s*S tiles,
        laid out block-cyclically: global region g lives on row-major device g % R at local
        offset (g // R) * region. Attention covers the full causal prefix across all sources.
        Supported for dense causal chunked prefill only (no balancing, joint tokens, sliding
        window or circular cache) with fp32_dest_acc_en=False. The gathered KV buffer must hold
        at least R times the local KV extent, and logical_n must not exceed R times the local
        KV extent (not the gathered buffer size). Without
        kv_actual_isl or kv_actual_isl_tensor, logical_n must be a nonzero whole number of
        global chunks.

        Returns:
            (ttnn.Tensor, ttnn.Tensor):
              - Attention output [b x nqh x N/num_devices x head_dim_v] (N/S rows under split KV).
              - Streaming statistics scratch [b x nqh x 2*N/num_devices x 1] (2*N/S rows under split KV).
        )doc";

    ttnn::bind_function<"ring_mla", "ttnn.transformer.">(
        mod,
        ring_mla_doc,
        &ring_mla_wrapper,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_kv").noconvert(),
        nb::kw_only(),
        nb::arg("persistent_output_buffer_kv").noconvert(),
        nb::arg("head_dim_v").noconvert(),
        nb::arg("logical_n"),
        nb::arg("program_config").noconvert(),
        nb::arg("scale") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("dim"),
        nb::arg("multi_device_global_semaphore"),
        nb::arg("num_links"),
        nb::arg("cluster_axis"),
        nb::arg("mesh_device"),
        nb::arg("topology"),
        nb::arg("subdevice_id") = nb::none(),
        nb::arg("ccl_core_grid_offset"),
        nb::arg("use_column_major_ccl") = false,
        nb::arg("is_balanced").noconvert() = false,
        nb::arg("kv_cache_batch_idx").noconvert() = nb::none(),
        nb::arg("kv_actual_isl").noconvert() = nb::none(),
        nb::arg("slot_id").noconvert() = nb::none(),
        nb::arg("kv_actual_isl_tensor").noconvert() = nb::none(),
        nb::arg("kv_cache_num_layers").noconvert() = nb::none(),
        nb::arg("kv_cache_layer_idx").noconvert() = nb::none(),
        nb::arg("kv_valid_end_tensor").noconvert() = nb::none());

    const auto* exp_ring_joint_doc = R"doc(
        ExpRingJointAttention operation that efficiently performs non-causal attention over two
        sets of query, key, and value tensors, where the first set is sharded across devices in the sequence dimension.
        Internally, these are concatenated in the sequence dimension (joint_strategy = "rear"),
        then attention is computed once. The output is split ("sliced") into two parts: one for the original Q/K/V chunk,
        and one for the joint Q/K/V chunk.

        This op handles optional padding via an attention mask to omit padded tokens from
        both the "original" and "joint" sequences.

        Since N must be divisible by the number of devices, the logical N must be passed in.

        Args:
            input_tensor_q (ttnn.Tensor): Original queries  [b x nh x N/num_devices x dh].
            input_tensor_k (ttnn.Tensor): Original keys     [b x nh x N/num_devices x dh].
            input_tensor_v (ttnn.Tensor): Original values   [b x nh x N/num_devices x dh].

            joint_tensor_q (ttnn.Tensor, optional): Joint queries [b x nh x L x dh]. Defaults to None (self-attention).
            joint_tensor_k (ttnn.Tensor, optional): Joint keys    [b x nh x L x dh]. Defaults to None (self-attention).
            joint_tensor_v (ttnn.Tensor, optional): Joint values  [b x nh x L x dh]. Defaults to None (self-attention).
            Pass all three joints together or omit all; an empty (zero-length) joint is treated as None.

        Keyword args:
            persistent_output_buffer_k (ttnn.Tensor): Persistent buffer for gathered K tensor.
            persistent_output_buffer_v (ttnn.Tensor): Persistent buffer for gathered V tensor.
            joint_strategy (str): Strategy for joint attention. Must be "rear".
            logical_n (int or ttnn.Tensor): The logical sequence length N before sharding across devices.
                A single-valued int32/uint32 device tensor is read on-device each dispatch, so one captured
                trace can replay at different lengths (rewrite the tensor between replays).
            program_config (ttnn.SDPAProgramConfig): Program configuration for the operation.
            scale (float, optional): Scale factor for QK^T. Defaults to None.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): Defaults to None.
            dim (int): Dimension along which to perform the ring all-gather operation.
            multi_device_global_semaphore (List[ttnn.GlobalSemaphore]): Global semaphores for multi-device synchronization.
            num_links (int): Number of communication links to use for ring all-gather.
            cluster_axis (int): Axis of the mesh device along which to perform the all-gather.
            mesh_device (ttnn.MeshDevice): Multi-device mesh for distributed computation.
            topology (ttnn.ccl.Topology): Communication topology (Ring or Linear).
            subdevice_id (Optional[tt.tt_metal.SubDeviceId]): Sub-device identifier. Defaults to None.

        Returns:
            (ttnn.Tensor, ttnn.Tensor, ttnn.Tensor):
              - The attention output for the original Q/K/V shape [b x nh x N/num_devices x dh].
              - The attention output for the joint Q/K/V shape    [b x nh x L x dh].
              - The final log-sum-exp of the operation.           [b x nh x (N/num_devices + L) x 1]
        )doc";

    ttnn::bind_function<"exp_ring_joint_scaled_dot_product_attention", "ttnn.transformer.">(
        mod,
        exp_ring_joint_doc,
        &exp_ring_joint_scaled_dot_product_attention_wrapper,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v").noconvert(),
        nb::arg("joint_tensor_q") = nb::none(),
        nb::arg("joint_tensor_k") = nb::none(),
        nb::arg("joint_tensor_v") = nb::none(),
        nb::kw_only(),
        nb::arg("persistent_output_buffer_k").noconvert(),
        nb::arg("persistent_output_buffer_v").noconvert(),
        nb::arg("joint_strategy"),
        nb::arg("logical_n"),
        nb::arg("program_config").noconvert(),
        nb::arg("scale") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("dim"),
        nb::arg("multi_device_global_semaphore"),
        nb::arg("num_links"),
        nb::arg("cluster_axis"),
        nb::arg("mesh_device"),
        nb::arg("topology"),
        nb::arg("subdevice_id") = nb::none(),
        nb::arg("num_workers_per_link") = 1,
        nb::arg("num_buffers_per_channel") = 8);

    const auto* const mla_doc =
        R"doc(
        Causal MLA attention."

        Accepts a `SDPAProgramConfig` which specifies the grid size and chunk tiles in the Q and K sequence lengths. The op parallelizes over `b`, `nqh`, and Q's `s` dimension.

        Args:
            input_tensor_q (ttnn.Tensor): the input tensor.          [b x nqh x s x dh]
            input_tensor_k (ttnn.Tensor): the input tensor.          [b x nkv x s x dh]
            head_dim_v (uint32_t): the head dimension of V.

        Keyword args:
            attn_mask (ttnn.Tensor, optional): Defaults to `None`. [b x 1 x s x s]. Head broadcasting is implied.
            is_causal (bool): Defaults to `true`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            scale (float, optional): Defaults to `None`.
            program_config (SDPAProgramConfig, optional): Defaults to `None`.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): Defaults to `None`.


        Returns:
            ttnn.Tensor: the output tensor [b x nqh x s x dh].

        )doc";

    ttnn::bind_function<"flash_mla_prefill", "ttnn.transformer.">(
        mod,
        mla_doc,
        // Overload: head_dim_v as uint32_t (original MLA)
        ttnn::overload_t(
            &flash_mla_prefill_wrapper,
            nb::arg("input_tensor_q").noconvert(),
            nb::arg("input_tensor_k").noconvert(),
            nb::arg("head_dim_v").noconvert(),
            nb::kw_only(),
            nb::arg("attn_mask") = nb::none(),
            nb::arg("is_causal").noconvert() = true,
            nb::arg("scale") = nb::none(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("program_config") = nb::none(),
            nb::arg("compute_kernel_config") = nb::none()),
        // Overload: input_tensor_v as Tensor (V in embedding space)
        ttnn::overload_t(
            &flash_mla_prefill_wrapper_input_tensor,
            nb::arg("input_tensor_q").noconvert(),
            nb::arg("input_tensor_k").noconvert(),
            nb::arg("input_tensor_v").noconvert(),
            nb::kw_only(),
            nb::arg("attn_mask") = nb::none(),
            nb::arg("is_causal").noconvert() = true,
            nb::arg("scale") = nb::none(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("program_config") = nb::none(),
            nb::arg("compute_kernel_config") = nb::none()));

    const auto* const chunked_mla_doc =
        R"doc(
        Chunked causal scaled dot product attention for processing long sequences in chunks.
        This variant allows processing of sequences longer than the maximum supported length
        by splitting the input into chunks and maintaining KV cache state.
        The KV cache is page-based, and the page table tensor is used to map the page indices to the corresponding KV cache indices.

        Args:
            input_tensor_q (ttnn.Tensor): the input tensor.          [b x nqh x s x dh]
            input_tensor_k (ttnn.Tensor): the input tensor.          [b x nkv x s x dh]
            page_table_tensor (ttnn.Tensor): the page table tensor.  [b x num_pages]
            chunk_start_idx (int): Absolute position in the sequence where this chunk starts.
                Must be a multiple of program_config.q_chunk_size.
            head_dim_v (uint32_t): the head dimension of V.

        Keyword args:
            scale (float, optional): Defaults to `None`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            program_config (SDPAProgramConfig, optional): Defaults to `None`.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor [b x nqh x s x dh].

        )doc";

    ttnn::bind_function<"chunked_flash_mla_prefill", "ttnn.transformer.">(
        mod,
        chunked_mla_doc,
        &ttnn::transformer::chunked_flash_mla_prefill,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("head_dim_v").noconvert(),
        nb::arg("page_table_tensor").noconvert(),
        nb::arg("chunk_start_idx"),
        nb::kw_only(),
        nb::arg("scale") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("program_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none());

    const auto* const ring_distributed_doc =
        R"doc(
        Ring-distributed causal scaled dot product attention for multi-device execution.
        This optimization distributes query computation across multiple devices in a ring topology,
        with each device computing only a subset of queries to reduce redundant computation
        caused by causal masking. Each device gets two query chunks (one early, one late)
        to balance computational load.

        This operation is CAUSAL-ONLY and generates causal masks internally for each device's
        non-contiguous query assignments. Custom attention masks are not supported.

        Note: This operation outputs results contiguously for the device's assigned queries.
        Model-level code must perform all-gather and reshuffling to restore sequence order.

        Args:
            input_tensor_q (ttnn.Tensor): the input tensor.          [b x nqh x s x dh]
                The sequence length 's' must be divisible by 2*ring_size. Additionally, for proper tile alignment,
                's' should be divisible by TILE_HEIGHT * 2 * ring_size (typically 256 for ring_size=4).
            input_tensor_k (ttnn.Tensor): the input tensor.          [b x nkv x s x dh]
                When using paged KV cache (page_table is provided), this represents paged KV cache blocks with shape
                [max_num_blocks x nkv x block_size x dh], where block_size is the page block size.
            input_tensor_v (ttnn.Tensor): the input tensor.          [b x nkv x s x dh]
                When using paged KV cache (page_table is provided), this represents paged KV cache blocks with shape
                [max_num_blocks x nkv x block_size x dh], where block_size is the page block size.
            ring_size (uint32_t): Number of devices in the ring topology.
            ring_id (uint32_t, optional): This device's position in the ring (0 to ring_size-1).
                                         If None, automatically infers from device coordinate. Defaults to `None`.

        Keyword args:
            scale (float, optional): Attention scaling factor. Defaults to `None`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            program_config (SDPAProgramConfig, optional): Program configuration. Defaults to `None`.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): Compute kernel configuration. Defaults to `None`.
            page_table (ttnn.Tensor, optional): Page table tensor for paged KV cache access [b x num_pages]. Defaults to `None`.
            chunk_start_idx (int, optional): Absolute position in the sequence where this chunk starts (for prefix caching).
                Must be a multiple of program_config.q_chunk_size. Defaults to `None`.
            queue_id (int, optional): command queue id. Defaults to `0`.

        Returns:
            ttnn.Tensor: the output tensor with results for this device's assigned queries [b x nqh x local_s x dh].

        )doc";

    ttnn::bind_function<"ring_distributed_scaled_dot_product_attention", "ttnn.transformer.">(
        mod,
        ring_distributed_doc,
        &ttnn::transformer::ring_distributed_scaled_dot_product_attention,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v").noconvert(),
        nb::arg("ring_size").noconvert(),
        nb::arg("ring_id") = nb::none(),
        nb::kw_only(),
        nb::arg("scale") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("program_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("page_table") = nb::none(),
        nb::arg("chunk_start_idx") = nb::none());
}
}  // namespace ttnn::operations::transformer
