// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "batch_norm.hpp"

#include <cstdlib>
#include <optional>

#include "ttnn/device.hpp"
#include "ttnn/operations/experimental/quasar/batch_norm/device/batch_norm_device_operation.hpp"
#include "ttnn/operations/normalization/batch_norm/device/batch_norm_utils.hpp"

namespace ttnn::operations::experimental::quasar {

Tensor batch_norm(
    const Tensor& input,
    std::optional<Tensor> running_mean,
    std::optional<Tensor> running_var,
    const bool training,
    const float eps,
    const float /*momentum*/,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& output,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    TT_FATAL(!training, "Quasar batch_norm only implements inference (training=False).");
    TT_FATAL(!output.has_value(), "Quasar batch_norm does not support a preallocated output tensor.");
    TT_FATAL(
        running_mean.has_value() && running_var.has_value(),
        "Quasar batch_norm (inference) requires running_mean and running_var.");
    TT_FATAL(
        input.logical_shape().rank() == 4,
        "batch_norm not supported for tensors with rank != 4. (rank={})",
        input.logical_shape().rank());

    const auto output_memory_config = memory_config.value_or(input.memory_config());
    // Same defaults as ttnn::batch_norm (its helper: HiFi4, precise, fp32 dest accumulation), so that a call
    // without a compute config computes alike on both ops.
    const auto kernel_config_val =
        ttnn::operations::normalization::batch_norm::utils::resolve_compute_kernel_config(compute_kernel_config, input);

    // The factory picks the thread plan from the work; TTNN_QSR_BATCH_NORM_THREADS = "R,C,W" overrides it.
    constexpr const char* threads_env = "TTNN_QSR_BATCH_NORM_THREADS";
    const std::optional<ttnn::prim::qsr::ThreadPlan> threads =
        std::getenv(threads_env) != nullptr
            ? std::optional(ttnn::prim::qsr::thread_plan_from_env(threads_env, "batch_norm"))
            : std::nullopt;
    return ttnn::prim::qsr::batch_norm(
        input, *running_mean, *running_var, weight, bias, eps, output_memory_config, kernel_config_val, threads);
}

}  // namespace ttnn::operations::experimental::quasar
