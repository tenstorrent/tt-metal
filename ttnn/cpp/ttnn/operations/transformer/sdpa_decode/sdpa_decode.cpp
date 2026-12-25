// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_decode.hpp"

#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

#include <tt-logger/tt-logger.hpp>

#include "device/sdpa_decode_device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
using namespace tt::tt_metal;

namespace {
constexpr uint32_t kDefaultDecodeChunkSize = 32;
constexpr uint32_t kDefaultMaxCoresPerHeadBatch = 1;

inline uint32_t get_chunk_size(uint32_t s) {
    /*
    # find maximum power of 2 divisor of s
    for i in range(1, s):
        if s % (2**(i+1)) != 0:
            break
    */
    uint32_t i = 1;
    for (; i < s; i++) {
        if (s % (1 << (i + 1)) != 0) {
            break;
        }
    }
    return std::min(512, 1 << i);
}
}  // namespace

namespace ttnn::transformer {

ttnn::Tensor scaled_dot_product_attention_decode(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const bool is_causal,
    const std::optional<const Tensor>& attn_mask,
    const std::vector<uint32_t>& cur_pos,
    const std::optional<const Tensor>& cur_pos_tensor,
    const std::optional<const Tensor>& attention_sink,
    std::optional<float> scale,
    std::optional<uint32_t> sliding_window_size,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    std::optional<bool> share_cache) {
    uint32_t s = input_tensor_k.logical_shape()[-2];
    uint32_t k_chunk_size = get_chunk_size(s);
    if (program_config.has_value() && program_config.value().k_chunk_size > 0) {
        k_chunk_size = program_config.value().k_chunk_size;
        // assert chunk size must be power of 2 and multiple of 32
        TT_FATAL(
            (k_chunk_size & (k_chunk_size - 1)) == 0,
            "User provided k_chunk_size must be power of 2, got: {}",
            k_chunk_size);
        TT_FATAL(k_chunk_size % 32 == 0, "User provided k_chunk_size must be multiple of 32, got: {}", k_chunk_size);
    } else {
        TT_FATAL(
            k_chunk_size % 32 == 0,
            "Chunk size must be multiple of 32, but the maximum calculated k_chunk_size is: {}",
            k_chunk_size);
    }

    ttnn::verify_numerical_configuration(input_tensor_q.device()->arch(), compute_kernel_config);
    // get chunk size and then pass to sdpa decode as an attribute for prgm cache
    auto kernel_config_val = init_device_compute_kernel_config(
        input_tensor_q.device()->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi2, true, false, false);
    return ttnn::prim::sdpa_decode(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        cur_pos_tensor,
        std::nullopt,
        attn_mask,
        attention_sink,
        is_causal,
        false,
        cur_pos,
        scale,
        sliding_window_size,
        memory_config.value_or(operation::DEFAULT_OUTPUT_MEMORY_CONFIG),
        program_config,
        kernel_config_val,
        k_chunk_size,
        share_cache,
        std::nullopt,
        std::nullopt);
}

namespace {
// Shared body of paged_scaled_dot_product_attention_decode{,_with_stats}. stats_output (optional,
// preallocated with ttnn::prim::sdpa_decode_stats_spec) switches on the softmax-statistics output.
ttnn::Tensor paged_sdpa_decode_impl(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& page_table_tensor,
    const bool is_causal,
    const std::optional<const Tensor>& attn_mask,
    const std::optional<const Tensor>& cur_pos_tensor,
    const std::optional<const Tensor>& attention_sink,
    std::optional<float> scale,
    std::optional<uint32_t> sliding_window_size,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    std::optional<ttnn::operations::transformer::PagedCacheGeometryOverride> paged_cache_geometry,
    std::optional<uint32_t> cache_position_modulo,
    uint32_t spec_multi_pos_tiles,
    uint32_t spec_pack_heads,
    const std::optional<ttnn::Tensor>& stats_output) {
    if (!program_config.has_value()) {
        program_config = ttnn::operations::transformer::SDPAProgramConfig{
            input_tensor_q.device()->compute_with_storage_grid_size(),
            std::nullopt,
            kDefaultDecodeChunkSize,
            kDefaultDecodeChunkSize,
            std::nullopt,
            kDefaultMaxCoresPerHeadBatch};
        log_debug(
            tt::LogOp,
            "Paged SDPA decode default config: grid={}x{}, q_chunk_size={}, k_chunk_size={}, "
            "max_cores_per_head_batch={}",
            program_config->compute_with_storage_grid_size.x,
            program_config->compute_with_storage_grid_size.y,
            program_config->q_chunk_size,
            program_config->k_chunk_size,
            program_config->max_cores_per_head_batch);
    }

    // Use k_chunk_size as override; if k_chunk_size == 0, figure it out in kernels
    // uint32_t k_chunk_size = get_chunk_size(s);
    uint32_t k_chunk_size = 0;
    if (program_config.has_value() && program_config.value().k_chunk_size > 0) {
        k_chunk_size = program_config.value().k_chunk_size;
        // assert chunk size must be power of 2 and multiple of 32
        TT_FATAL(
            (k_chunk_size & (k_chunk_size - 1)) == 0,
            "User provided k_chunk_size must be power of 2, got: {}",
            k_chunk_size);
        TT_FATAL(k_chunk_size % 32 == 0, "User provided k_chunk_size must be multiple of 32, got: {}", k_chunk_size);
    }

    ttnn::verify_numerical_configuration(input_tensor_q.device()->arch(), compute_kernel_config);
    // get chunk size and then pass to sdpa decode as an attribute for prgm cache
    auto kernel_config_val = init_device_compute_kernel_config(
        input_tensor_q.device()->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi2, true, false, false);

    return ttnn::prim::sdpa_decode(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        cur_pos_tensor,
        page_table_tensor,
        attn_mask,
        attention_sink,
        is_causal,
        true,
        std::vector<uint32_t>(),
        scale,
        sliding_window_size,
        memory_config.value_or(operation::DEFAULT_OUTPUT_MEMORY_CONFIG),
        program_config,
        kernel_config_val,
        k_chunk_size,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        paged_cache_geometry,
        cache_position_modulo,
        spec_multi_pos_tiles,
        spec_pack_heads,
        stats_output);
}
}  // namespace

ttnn::Tensor paged_scaled_dot_product_attention_decode(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& page_table_tensor,
    const bool is_causal,
    const std::optional<const Tensor>& attn_mask,
    const std::optional<const Tensor>& cur_pos_tensor,
    const std::optional<const Tensor>& attention_sink,
    std::optional<float> scale,
    std::optional<uint32_t> sliding_window_size,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    std::optional<ttnn::operations::transformer::PagedCacheGeometryOverride> paged_cache_geometry,
    std::optional<uint32_t> cache_position_modulo,
    uint32_t spec_multi_pos_tiles,
    uint32_t spec_pack_heads) {
    return paged_sdpa_decode_impl(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        page_table_tensor,
        is_causal,
        attn_mask,
        cur_pos_tensor,
        attention_sink,
        scale,
        sliding_window_size,
        memory_config,
        std::move(program_config),
        compute_kernel_config,
        paged_cache_geometry,
        cache_position_modulo,
        spec_multi_pos_tiles,
        spec_pack_heads,
        std::nullopt);
}

std::tuple<ttnn::Tensor, ttnn::Tensor> paged_scaled_dot_product_attention_decode_with_stats(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& page_table_tensor,
    const bool is_causal,
    const std::optional<const Tensor>& attn_mask,
    const std::optional<const Tensor>& cur_pos_tensor,
    const std::optional<const Tensor>& attention_sink,
    std::optional<float> scale,
    std::optional<uint32_t> sliding_window_size,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    std::optional<ttnn::operations::transformer::PagedCacheGeometryOverride> paged_cache_geometry,
    std::optional<uint32_t> cache_position_modulo,
    uint32_t spec_multi_pos_tiles) {
    const std::optional<const Tensor> page_table_opt = page_table_tensor;
    ttnn::Tensor stats = ttnn::create_device_tensor(
        ttnn::prim::sdpa_decode_stats_spec(input_tensor_q, input_tensor_k, page_table_opt),
        input_tensor_q.device());
    ttnn::Tensor output = paged_sdpa_decode_impl(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        page_table_tensor,
        is_causal,
        attn_mask,
        cur_pos_tensor,
        attention_sink,
        scale,
        sliding_window_size,
        memory_config,
        std::move(program_config),
        compute_kernel_config,
        paged_cache_geometry,
        cache_position_modulo,
        spec_multi_pos_tiles,
        /*spec_pack_heads=*/0,
        stats);
    // Same distribution over the mesh as the attention output ([1, B, nh, *] in both).
    stats.update_tensor_topology(output.tensor_topology());
    return {output, stats};
}

ttnn::Tensor flash_multi_latent_attention_decode(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const std::optional<const Tensor>& input_tensor_v,
    const uint32_t head_dim_v,
    const bool is_causal,
    const std::optional<const Tensor>& attn_mask,
    const std::vector<uint32_t>& cur_pos,
    const std::optional<const Tensor>& cur_pos_tensor,
    const std::optional<const Tensor>& attention_sink,
    std::optional<float> scale,
    std::optional<uint32_t> sliding_window_size,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config) {
    uint32_t s = input_tensor_k.logical_shape()[-2];
    uint32_t k_chunk_size = get_chunk_size(s);
    if (program_config.has_value() && program_config.value().k_chunk_size > 0) {
        k_chunk_size = program_config.value().k_chunk_size;
        // assert chunk size must be power of 2 and multiple of 32
        TT_FATAL(
            (k_chunk_size & (k_chunk_size - 1)) == 0,
            "User provided k_chunk_size must be power of 2, got: {}",
            k_chunk_size);
        TT_FATAL(k_chunk_size % 32 == 0, "User provided k_chunk_size must be multiple of 32, got: {}", k_chunk_size);
    } else {
        TT_FATAL(
            k_chunk_size % 32 == 0,
            "Chunk size must be multiple of 32, but the maximum calculated k_chunk_size is: {}",
            k_chunk_size);
    }

    if (input_tensor_v.has_value()) {
        TT_FATAL(
            input_tensor_v.value().padded_shape()[-1] == head_dim_v,
            "Head dimension of the V tensor must be equal to head_dim_v parameter value, got {} and {}",
            input_tensor_v.value().padded_shape()[-1],
            head_dim_v);
    }
    ttnn::verify_numerical_configuration(input_tensor_q.device()->arch(), compute_kernel_config);
    // get chunk size and then pass to sdpa decode as an attribute for prgm cache
    auto kernel_config_val = init_device_compute_kernel_config(
        input_tensor_q.device()->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi2, true, false, false);

    return ttnn::prim::sdpa_decode(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        cur_pos_tensor,
        std::nullopt,
        attn_mask,
        attention_sink,
        is_causal,
        false,
        cur_pos,
        scale,
        sliding_window_size,
        memory_config.value_or(operation::DEFAULT_OUTPUT_MEMORY_CONFIG),
        program_config,
        kernel_config_val,
        k_chunk_size,
        std::nullopt,
        true,
        head_dim_v);
}

ttnn::Tensor paged_flash_multi_latent_attention_decode(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const std::optional<const Tensor>& input_tensor_v,
    const uint32_t head_dim_v,
    const ttnn::Tensor& page_table_tensor,
    const bool is_causal,
    const std::optional<const Tensor>& attn_mask,
    const std::optional<const Tensor>& cur_pos_tensor,
    const std::optional<const Tensor>& attention_sink,
    std::optional<float> scale,
    std::optional<uint32_t> sliding_window_size,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config) {
    // NOTE: If V tensor is not provided, the operator assumes that V is subset of K in the hidden dimension.
    // and V will be read from the K tensor buffer.

    // Use k_chunk_size as override; if k_chunk_size == 0, figure it out in kernels
    // uint32_t k_chunk_size = get_chunk_size(s);
    uint32_t k_chunk_size = 0;
    if (program_config.has_value() && program_config.value().k_chunk_size > 0) {
        k_chunk_size = program_config.value().k_chunk_size;
        // assert chunk size must be power of 2 and multiple of 32
        TT_FATAL(
            (k_chunk_size & (k_chunk_size - 1)) == 0,
            "User provided k_chunk_size must be power of 2, got: {}",
            k_chunk_size);
        TT_FATAL(k_chunk_size % 32 == 0, "User provided k_chunk_size must be multiple of 32, got: {}", k_chunk_size);
    }

    if (input_tensor_v.has_value()) {
        TT_FATAL(
            input_tensor_v.value().padded_shape()[-1] == head_dim_v,
            "Head dimension of the V tensor must be equal to head_dim_v parameter value, got {} and {}",
            input_tensor_v.value().padded_shape()[-1],
            head_dim_v);
    }

    ttnn::verify_numerical_configuration(input_tensor_q.device()->arch(), compute_kernel_config);
    // get chunk size and then pass to sdpa decode as an attribute for prgm cache
    auto kernel_config_val = init_device_compute_kernel_config(
        input_tensor_q.device()->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi2, true, false, false);

    return ttnn::prim::sdpa_decode(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        cur_pos_tensor,
        page_table_tensor,
        attn_mask,
        attention_sink,
        is_causal,
        true,
        std::vector<uint32_t>(),
        scale,
        sliding_window_size,
        memory_config.value_or(operation::DEFAULT_OUTPUT_MEMORY_CONFIG),
        program_config,
        kernel_config_val,
        k_chunk_size,
        std::nullopt,
        true,
        head_dim_v);
}

}  // namespace ttnn::transformer
