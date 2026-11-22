// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <mutex>
#include <tuple>
#include <utility>

#include "ttnn/operations/transformer/sdpa/sdpa.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/transformer/sdpa/device/sdpa_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/joint_sdpa_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/exp_ring_joint_sdpa_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_distributed_sdpa_device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/device.hpp"

namespace ttnn::transformer {

namespace detail {
void warn_ignored_compute_kernel_config(const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    static std::once_flag compute_once;
    if (compute_kernel_config.has_value()) {
        std::call_once(compute_once, [] {
            log_warning(
                tt::LogOp,
                "Prefill SDPA ignores compute_kernel_config (deprecated): the numerics come from precision= "
                "(ttnn.SDPAPrecision, STANDARD by default; ACCURATE for FP32 accumulation).");
        });
    }
}
}  // namespace detail

namespace {
// Empty joint (0 elements) == "no joint". Normalize to nullopt so self-attention callers passing
// zero-length dummy joints don't create duplicate input Buffer*s -> resolve_bindings() bails and the
// WorkloadDescriptor cache-hit path freezes stale addresses (#45452 / #45391). L=0 either way, so
// numerically identical.
// Prefill SDPA numerics come from `precision` (SDPAPrecision, STANDARD by default). compute_kernel_config and the
// program config's numerics / tuning fields are accepted for one release and ignored; warn once per process.
void warn_ignored_prefill_arguments(
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<ttnn::operations::transformer::SDPAProgramConfig>& program_config) {
    static std::once_flag program_once;
    detail::warn_ignored_compute_kernel_config(compute_kernel_config);
    if (program_config.has_value() &&
        (program_config->exp_approx_mode.has_value() || program_config->min_blocked_pack_tiles.has_value() ||
         program_config->matmul_math_fidelity.has_value() || program_config->sub_core_grids.has_value())) {
        std::call_once(program_once, [] {
            log_warning(
                tt::LogOp,
                "Prefill SDPA ignores SDPAProgramConfig exp_approx_mode, min_blocked_pack_tiles, matmul_math_fidelity "
                "and sub_core_grids (deprecated): it keeps the grid and the optional chunk sizes.");
        });
    }
}

// SDPAProgramConfig::streaming_fp32_dest asked main's ring joint op for FP32 accumulation. The precision recipes own
// the numerics, so the option is a numerics request: without precision= it selects the recipe the caller migration
// gives an FP32-DEST config, ACCURATE at HiFi3 / HiFi4 and BALANCED at HiFi2 / LoFi (compute_kernel_config's fidelity;
// HiFi2, main's ring joint default, when unset). precision= wins when both are passed.
std::optional<SDPAPrecision> ring_joint_precision(
    const MeshDevice& mesh_device,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<ttnn::operations::transformer::SDPAProgramConfig>& program_config,
    std::optional<SDPAPrecision> precision) {
    if (!program_config.has_value() || !program_config->streaming_fp32_dest) {
        return precision;
    }
    static std::once_flag streaming_once;
    if (precision.has_value()) {
        std::call_once(streaming_once, [] {
            log_warning(
                tt::LogOp,
                "ring_joint_scaled_dot_product_attention ignores SDPAProgramConfig streaming_fp32_dest (deprecated): "
                "precision= sets the numerics.");
        });
        return precision;
    }
    const auto arch = mesh_device.arch();
    const tt::tt_metal::MathFidelity fidelity = std::get<0>(ttnn::get_compute_kernel_config_args(
        arch,
        ttnn::init_device_compute_kernel_config(
            arch, compute_kernel_config, tt::tt_metal::MathFidelity::HiFi2, true, true, false)));
    const SDPAPrecision mapped =
        fidelity == tt::tt_metal::MathFidelity::HiFi4 || fidelity == tt::tt_metal::MathFidelity::HiFi3
            ? SDPAPrecision::ACCURATE
            : SDPAPrecision::BALANCED;
    std::call_once(streaming_once, [mapped] {
        log_warning(
            tt::LogOp,
            "ring_joint_scaled_dot_product_attention: SDPAProgramConfig streaming_fp32_dest is deprecated; it runs the "
            "{} recipe (FP32 accumulation at the compute config's fidelity). Pass precision= instead.",
            mapped == SDPAPrecision::ACCURATE ? "ACCURATE" : "BALANCED");
    });
    return mapped;
}

std::optional<ttnn::Tensor> drop_if_empty(const std::optional<ttnn::Tensor>& t) {
    if (t.has_value() && t->logical_shape().volume() == 0) {
        return std::nullopt;
    }
    return t;
}
}  // namespace

ttnn::Tensor scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const std::optional<ttnn::Tensor>& attn_mask,
    bool is_causal,
    std::optional<float> scale,
    std::optional<uint32_t> sliding_window_size,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<ttnn::Tensor>& attention_sink,
    const std::optional<ttnn::Tensor>& cu_window_seqlens,
    uint32_t windowed_q_token_offset,
    const std::optional<ttnn::Tensor>& windowed_q_token_offset_tensor,
    bool output_concat_heads,
    const std::optional<ttnn::Tensor>& attn_mask_block_map,
    std::optional<SDPAPrecision> precision) {
    warn_ignored_prefill_arguments(compute_kernel_config, program_config);
    // PyTorch semantics: softmax(Q·Kᵀ * scale + mask) · V. The recipe kernels fold `scale` into the exps and
    // multiply each attn_mask tile by 1 / scale on device, so the mask enters softmax unscaled.
    return ttnn::prim::sdpa(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        attn_mask,
        std::nullopt,  // page_table
        attention_sink,
        is_causal,
        scale,
        sliding_window_size,
        std::nullopt,  // chunk_start_idx
        std::nullopt,  // chunk_start_idx_tensor
        false,         // use_mla
        std::nullopt,  // head_dim_v
        memory_config.value_or(tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG),
        std::move(program_config),
        cu_window_seqlens,
        windowed_q_token_offset,
        windowed_q_token_offset_tensor,
        std::nullopt,  // paged_cache_geometry
        output_concat_heads,
        attn_mask_block_map,
        precision);
}

// Legacy: chunk_start_idx as scalar (part of program cache key).
ttnn::Tensor chunked_scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& page_table_tensor,
    int64_t chunk_start_idx,
    std::optional<float> scale,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    std::optional<ttnn::operations::transformer::PagedCacheGeometryOverride> paged_cache_geometry,
    std::optional<uint32_t> sliding_window_size,
    const std::optional<ttnn::Tensor>& attention_sink,
    std::optional<SDPAPrecision> precision) {
    warn_ignored_prefill_arguments(compute_kernel_config, program_config);
    return ttnn::prim::sdpa(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        std::nullopt,       // attn_mask
        page_table_tensor,  // page_table
        attention_sink,
        /*is_causal=*/true,  // Always causal for chunked version
        scale,
        sliding_window_size,
        chunk_start_idx,
        std::nullopt,  // chunk_start_idx_tensor
        false,         // use_mla
        std::nullopt,  // head_dim_v
        memory_config.value_or(tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG),
        std::move(program_config),
        std::nullopt,  // cu_window_seqlens
        0,             // windowed_q_token_offset (windowed mode only)
        std::nullopt,  // windowed_q_token_offset_tensor
        paged_cache_geometry,
        false,         // output_concat_heads
        std::nullopt,  // attn_mask_block_map
        precision);
}

// Flexible: chunk_start_idx in device tensor [1]; read at runtime (for tracing).
ttnn::Tensor chunked_scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& page_table_tensor,
    const ttnn::Tensor& chunk_start_idx_tensor,
    std::optional<float> scale,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    std::optional<ttnn::operations::transformer::PagedCacheGeometryOverride> paged_cache_geometry,
    std::optional<uint32_t> sliding_window_size,
    const std::optional<ttnn::Tensor>& attention_sink,
    std::optional<SDPAPrecision> precision) {
    warn_ignored_prefill_arguments(compute_kernel_config, program_config);
    return ttnn::prim::sdpa(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        std::nullopt,       // attn_mask
        page_table_tensor,  // page_table
        attention_sink,
        /*is_causal=*/true,
        scale,
        sliding_window_size,
        std::nullopt,
        chunk_start_idx_tensor,
        false,         // use_mla
        std::nullopt,  // head_dim_v
        memory_config.value_or(tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG),
        std::move(program_config),
        std::nullopt,  // cu_window_seqlens
        0,             // windowed_q_token_offset (windowed mode only)
        std::nullopt,  // windowed_q_token_offset_tensor
        paged_cache_geometry,
        false,         // output_concat_heads
        std::nullopt,  // attn_mask_block_map
        precision);
}

std::tuple<ttnn::Tensor, ttnn::Tensor> joint_scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& joint_tensor_q,
    const ttnn::Tensor& joint_tensor_k,
    const ttnn::Tensor& joint_tensor_v,
    const std::string& joint_strategy,
    ttnn::operations::transformer::SDPAProgramConfig program_config,
    std::optional<float> scale,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    std::optional<SDPAPrecision> precision) {
    warn_ignored_prefill_arguments(compute_kernel_config, program_config);
    if (joint_tensor_q.logical_shape()[2] == 0 && joint_tensor_k.logical_shape()[2] == 0 &&
        joint_tensor_v.logical_shape()[2] == 0) {
        // Zero-length joint tensors (FLUX.2 single-stream blocks): a plain dense call; the joint output is empty.
        auto output = ttnn::prim::sdpa(
            input_tensor_q,
            input_tensor_k,
            input_tensor_v,
            std::nullopt,  // attn_mask
            std::nullopt,  // page_table
            std::nullopt,  // attention_sink
            /*is_causal=*/false,
            scale,
            std::nullopt,  // sliding_window_size
            std::nullopt,  // chunk_start_idx
            std::nullopt,  // chunk_start_idx_tensor
            false,         // use_mla
            std::nullopt,  // head_dim_v
            tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG,
            program_config,
            std::nullopt,  // cu_window_seqlens
            0,             // windowed_q_token_offset
            std::nullopt,  // windowed_q_token_offset_tensor
            std::nullopt,  // paged_cache_geometry
            false,         // output_concat_heads
            std::nullopt,  // attn_mask_block_map
            precision);
        auto joint_output = ttnn::create_device_tensor(
            tt::tt_metal::TensorSpec(
                joint_tensor_q.logical_shape(),
                tt::tt_metal::TensorLayout(
                    input_tensor_q.dtype(),
                    tt::tt_metal::PageConfig(Layout::TILE),
                    tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG)),
            input_tensor_q.device());
        return {output, joint_output};
    }
    auto output_tensors = ttnn::prim::joint_scaled_dot_product_attention(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        joint_tensor_q,
        joint_tensor_k,
        joint_tensor_v,
        joint_strategy,
        program_config,
        scale,
        precision);
    return {output_tensors[prim::JOINT_SDPA_OUTPUT_IDX], output_tensors[prim::JOINT_SDPA_JOINT_OUTPUT_IDX]};
}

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
    const LogicalLength& logical_n,
    const LogicalLength& logical_l,
    ttnn::operations::transformer::SDPAProgramConfig program_config,
    const int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const uint32_t num_links,
    const uint32_t cluster_axis,
    const MeshDevice& mesh_device,
    const ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    const CoreCoord ccl_core_grid_offset,
    bool is_causal,
    bool is_balanced,
    bool is_cross,
    std::optional<float> scale,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    ttnn::ccl::CoreAllocationStrategy core_allocation_strategy,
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
    bool v_heads_in_row,
    std::optional<operations::transformer::SDPAPrecision> precision) {
    warn_ignored_prefill_arguments(compute_kernel_config, program_config);
    precision = ring_joint_precision(mesh_device, compute_kernel_config, program_config, precision);
    // Normalize empty joints to nullopt (see drop_if_empty).
    const std::optional<ttnn::Tensor> joint_q = drop_if_empty(joint_tensor_q);
    const std::optional<ttnn::Tensor> joint_k = drop_if_empty(joint_tensor_k);
    const std::optional<ttnn::Tensor> joint_v = drop_if_empty(joint_tensor_v);

    // Split each logical length into (scalar attribute, optional device tensor); on the tensor path the
    // attribute becomes the worst-case placeholder (see RingJointSDPAInputs).
    const std::size_t ring_size =
        (cluster_axis == 0) ? mesh_device.get_view().num_rows() : mesh_device.get_view().num_cols();
    const std::size_t padded_ring_n = static_cast<std::size_t>(input_tensor_k.logical_shape()[2]) * ring_size;
    const std::size_t padded_ring_l =
        joint_k.has_value() ? static_cast<std::size_t>(joint_k->logical_shape()[2]) * ring_size : 0;
    const auto split_logical_length =
        [](const LogicalLength& length,
           std::size_t placeholder) -> std::pair<std::size_t, std::optional<ttnn::Tensor>> {
        if (const auto* scalar = std::get_if<std::size_t>(&length)) {
            return {*scalar, std::nullopt};
        }
        return {placeholder, std::get<ttnn::Tensor>(length)};
    };
    const auto [logical_n_scalar, logical_n_tensor] = split_logical_length(logical_n, padded_ring_n);
    const auto [logical_l_scalar, logical_l_tensor] = split_logical_length(logical_l, padded_ring_l);

    auto topology_1d = ttnn::ccl::convert_2d_to_1d_topology(topology);
    auto output_tensors = ttnn::prim::ring_joint_scaled_dot_product_attention(
        input_tensor_q,
        input_tensor_k,  // AllGather input
        input_tensor_v,  // AllGather input
        joint_q,
        joint_k,
        joint_v,
        persistent_output_buffer_k,  // AllGather output / RingAttention input
        persistent_output_buffer_v,  // AllGather output / RingAttention input
        persistent_output_buffer_joint_k,
        persistent_output_buffer_joint_v,
        joint_strategy,
        logical_n_scalar,
        logical_l_scalar,
        std::move(program_config),
        dim,
        multi_device_global_semaphore,
        num_links,
        cluster_axis,
        mesh_device,
        topology_1d,
        ccl_core_grid_offset,
        subdevice_id,
        is_causal,
        is_balanced,
        is_cross,
        scale,
        core_allocation_strategy,
        kv_cache_batch_idx,
        kv_actual_isl,
        std::nullopt,  // latent_v_head_dim
        attention_sink,
        slot_id,
        kv_actual_isl_tensor,
        // Resolve to (1, 0) when unset so the readers compute slot = slot_id[0], the
        // pre-existing behaviour for callers that pass no layer packing.
        kv_cache_num_layers.value_or(1),
        kv_cache_layer_idx.value_or(0),
        sliding_window_size,
        circular_kv_cache,
        logical_n_tensor,
        logical_l_tensor,
        kv_valid_end_tensor,
        dynamic_local_n,
        output_concat_heads,
        v_heads_in_row,
        precision);
    return {
        output_tensors[prim::RING_JOINT_SDPA_OUTPUT_IDX],
        output_tensors[prim::RING_JOINT_SDPA_JOINT_OUTPUT_IDX],
        output_tensors[prim::RING_JOINT_SDPA_STATS_OUTPUT_IDX]};
}

std::tuple<ttnn::Tensor, ttnn::Tensor> ring_mla(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_kv,
    ttnn::Tensor& persistent_output_buffer_kv,
    const uint32_t head_dim_v,
    std::size_t logical_n,
    ttnn::operations::transformer::SDPAProgramConfig program_config,
    const int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const uint32_t num_links,
    const std::optional<uint32_t> cluster_axis,
    const MeshDevice& mesh_device,
    const ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    const CoreCoord ccl_core_grid_offset,
    bool is_balanced,
    std::optional<float> scale,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    ttnn::ccl::CoreAllocationStrategy core_allocation_strategy,
    std::optional<uint32_t> kv_cache_batch_idx,
    std::optional<uint32_t> kv_actual_isl,
    const std::optional<ttnn::Tensor>& slot_id,
    const std::optional<ttnn::Tensor>& kv_actual_isl_tensor,
    std::optional<uint32_t> kv_cache_num_layers,
    std::optional<uint32_t> kv_cache_layer_idx,
    const std::optional<ttnn::Tensor>& kv_valid_end_tensor,
    std::optional<operations::transformer::SDPAPrecision> precision) {
    warn_ignored_prefill_arguments(compute_kernel_config, program_config);
    auto topology_1d = ttnn::ccl::convert_2d_to_1d_topology(topology);
    auto output_tensors = ttnn::prim::ring_joint_scaled_dot_product_attention(
        input_tensor_q,
        input_tensor_kv,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        persistent_output_buffer_kv,
        std::nullopt,  // persistent_output_buffer_v
        std::nullopt,  // persistent_output_buffer_joint_k
        std::nullopt,  // persistent_output_buffer_joint_v
        "rear",
        logical_n,
        /*logical_l=*/static_cast<std::size_t>(0),
        std::move(program_config),
        dim,
        multi_device_global_semaphore,
        num_links,
        cluster_axis,
        mesh_device,
        topology_1d,
        ccl_core_grid_offset,
        subdevice_id,
        /*is_causal=*/true,
        is_balanced,
        /*is_cross=*/false,
        scale,
        core_allocation_strategy,
        kv_cache_batch_idx,
        kv_actual_isl,
        head_dim_v,
        std::nullopt,  // attention_sink
        slot_id,
        kv_actual_isl_tensor,
        kv_cache_num_layers.value_or(1),
        kv_cache_layer_idx.value_or(0),
        std::nullopt,  // sliding_window_size
        /*circular_kv_cache=*/false,
        std::nullopt,  // logical_n_tensor
        std::nullopt,  // logical_l_tensor
        kv_valid_end_tensor,
        /*dynamic_local_n=*/false,
        /*output_concat_heads=*/false,
        /*v_heads_in_row=*/false,
        precision);
    return {output_tensors[prim::RING_JOINT_SDPA_OUTPUT_IDX], output_tensors[prim::RING_JOINT_SDPA_STATS_OUTPUT_IDX]};
}

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> ExecuteExpRingJointAttention::invoke(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const std::optional<ttnn::Tensor>& joint_tensor_q,
    const std::optional<ttnn::Tensor>& joint_tensor_k,
    const std::optional<ttnn::Tensor>& joint_tensor_v,
    ttnn::Tensor& persistent_output_buffer_k,
    ttnn::Tensor& persistent_output_buffer_v,
    const std::string& joint_strategy,
    const LogicalLength& logical_n,
    operations::transformer::SDPAProgramConfig program_config,
    const int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const uint32_t num_links,
    const uint32_t cluster_axis,
    const MeshDevice& mesh_device,
    const ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    std::optional<float> scale,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    const uint32_t num_workers_per_link,
    const uint32_t num_buffers_per_channel,
    std::optional<operations::transformer::SDPAPrecision> precision) {
    warn_ignored_prefill_arguments(compute_kernel_config, program_config);
    // Normalize empty joints to nullopt (see drop_if_empty).
    const std::optional<ttnn::Tensor> joint_q = drop_if_empty(joint_tensor_q);
    const std::optional<ttnn::Tensor> joint_k = drop_if_empty(joint_tensor_k);
    const std::optional<ttnn::Tensor> joint_v = drop_if_empty(joint_tensor_v);

    // Tensor path: the scalar attribute becomes the worst-case placeholder (see ExpRingJointSDPAInputs).
    const std::size_t ring_size =
        (cluster_axis == 0) ? mesh_device.get_view().num_rows() : mesh_device.get_view().num_cols();
    const std::size_t padded_ring_n = static_cast<std::size_t>(input_tensor_k.logical_shape()[2]) * ring_size;
    std::size_t logical_n_scalar = padded_ring_n;
    std::optional<ttnn::Tensor> logical_n_tensor;
    if (const auto* scalar = std::get_if<std::size_t>(&logical_n)) {
        logical_n_scalar = *scalar;
    } else {
        logical_n_tensor = std::get<ttnn::Tensor>(logical_n);
    }

    auto output_tensors = ttnn::prim::exp_ring_joint_scaled_dot_product_attention(
        input_tensor_q,
        input_tensor_k,  // AllGather input
        input_tensor_v,  // AllGather input
        joint_q,
        joint_k,
        joint_v,
        persistent_output_buffer_k,  // AllGather output / RingAttention input
        persistent_output_buffer_v,  // AllGather output / RingAttention input
        joint_strategy,
        logical_n_scalar,
        std::move(program_config),
        dim,
        multi_device_global_semaphore,
        num_links,
        cluster_axis,
        mesh_device,
        topology,
        subdevice_id,
        scale,
        num_workers_per_link,
        num_buffers_per_channel,
        logical_n_tensor,
        precision);
    return {
        output_tensors[prim::EXP_RING_JOINT_SDPA_OUTPUT_IDX],
        output_tensors[prim::EXP_RING_JOINT_SDPA_JOINT_OUTPUT_IDX],
        output_tensors[prim::EXP_RING_JOINT_SDPA_STATS_OUTPUT_IDX]};
}

ttnn::Tensor flash_mla_prefill(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const uint32_t head_dim_v,
    const std::optional<ttnn::Tensor>& input_tensor_v,
    const std::optional<ttnn::Tensor>& attn_mask,
    bool is_causal,
    std::optional<float> scale,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    std::optional<SDPAPrecision> precision) {
    warn_ignored_prefill_arguments(compute_kernel_config, program_config);
    return ttnn::prim::sdpa(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        attn_mask,
        std::nullopt,  // page_table
        std::nullopt,  // attention_sink
        is_causal,
        scale,
        std::nullopt,  // sliding_window_size (not supported yet)
        std::nullopt,  // chunk_start_idx
        std::nullopt,  // chunk_start_idx_tensor
        true,          // use_mla
        head_dim_v,
        memory_config.value_or(tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG),
        std::move(program_config),
        std::nullopt,  // cu_window_seqlens
        0,             // windowed_q_token_offset
        std::nullopt,  // windowed_q_token_offset_tensor
        std::nullopt,  // paged_cache_geometry
        false,         // output_concat_heads
        std::nullopt,  // attn_mask_block_map
        precision);
}

ttnn::Tensor chunked_flash_mla_prefill(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const uint32_t head_dim_v,
    const ttnn::Tensor& page_table_tensor,
    int64_t chunk_start_idx,
    std::optional<float> scale,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    std::optional<SDPAPrecision> precision) {
    warn_ignored_prefill_arguments(compute_kernel_config, program_config);
    return ttnn::prim::sdpa(
        input_tensor_q,
        input_tensor_k,
        std::nullopt,       // V is implied by K in MLA mode
        std::nullopt,       // attn_mask
        page_table_tensor,  // page_table
        std::nullopt,       // attention_sink
        /*is_causal=*/true,
        scale,
        std::nullopt,  // sliding_window_size (not supported yet)
        chunk_start_idx,
        std::nullopt,  // chunk_start_idx_tensor
        true,          // use_mla
        head_dim_v,
        memory_config.value_or(tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG),
        std::move(program_config),
        std::nullopt,  // cu_window_seqlens
        0,             // windowed_q_token_offset
        std::nullopt,  // windowed_q_token_offset_tensor
        std::nullopt,  // paged_cache_geometry
        false,         // output_concat_heads
        std::nullopt,  // attn_mask_block_map
        precision);
}

ttnn::Tensor ring_distributed_scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    uint32_t ring_size,
    std::optional<uint32_t>
        ring_id,  // Optional: if provided, uses this value; if nullopt, infers from device coordinate
    std::optional<float> scale,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<ttnn::operations::transformer::SDPAProgramConfig>& program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<ttnn::Tensor>& page_table,
    std::optional<int64_t> chunk_start_idx,
    std::optional<SDPAPrecision> precision) {
    warn_ignored_prefill_arguments(compute_kernel_config, program_config);
    return ttnn::prim::ring_distributed_sdpa(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        ring_size,
        ring_id,  // Pass through the ring_id parameter (can be used or ignored)
        scale,
        memory_config.value_or(tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG),
        program_config,
        page_table,
        chunk_start_idx,
        precision);
}

}  // namespace ttnn::transformer
