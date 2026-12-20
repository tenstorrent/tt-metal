// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#include "gdn_decode_step.hpp"

#include <cmath>

#include "device/gdn_decode_step_device_operation.hpp"

namespace ttnn::experimental::gdn {

ttnn::Tensor gdn_decode_step(
    const ttnn::Tensor& qkv,
    const ttnn::Tensor& beta,
    const ttnn::Tensor& g,
    const ttnn::Tensor& state,
    const ttnn::Tensor& weight,
    uint32_t num_value_heads,
    uint32_t num_key_heads,
    uint32_t key_dim,
    uint32_t value_dim,
    std::optional<float> scale,
    float l2_epsilon,
    float norm_epsilon,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    DataType output_dtype,
    const std::optional<ttnn::Tensor>& conv_hist,
    const std::optional<ttnn::Tensor>& conv_taps,
    uint32_t qkvz_dim,
    bool fast_mode,
    bool fp32_state,
    const std::optional<ttnn::Tensor>& state_page_idx,
    const std::optional<ttnn::Tensor>& state_pool2,
    const std::optional<ttnn::Tensor>& conv_hist_pool2,
    uint32_t householder_steps) {
    TT_FATAL(
        qkv.storage_type() == StorageType::DEVICE && qkv.buffer() != nullptr,
        "gdn_decode_step: qkv must be an allocated device tensor");
    const auto output_memory_config = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG);
    const auto kernel_config = init_device_compute_kernel_config(
        qkv.device()->arch(),
        compute_kernel_config,
        tt::tt_metal::MathFidelity::HiFi4,
        /*default_approx_mode=*/false,
        /*default_fp32_acc=*/true,
        /*default_l1_acc=*/false);
    const float scale_value = scale.value_or(1.0f / std::sqrt(static_cast<float>(key_dim)));
    return ttnn::experimental::prim::gdn_decode_step(
        qkv,
        beta,
        g,
        state,
        weight,
        num_value_heads,
        num_key_heads,
        key_dim,
        value_dim,
        scale_value,
        l2_epsilon,
        norm_epsilon,
        output_memory_config,
        kernel_config,
        output_dtype,
        conv_hist,
        conv_taps,
        qkvz_dim,
        fast_mode,
        fp32_state,
        state_page_idx,
        state_pool2,
        conv_hist_pool2,
        householder_steps);
}

}  // namespace ttnn::experimental::gdn
