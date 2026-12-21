// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ds41_kv_compressor.hpp"

#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "device/ds41_kv_compressor_device_operation.hpp"

namespace ttnn {

std::tuple<Tensor, Tensor> ds41_kv_compressor(
    const Tensor& p,
    const Tensor& norm_weight,
    const Tensor& cos,
    const Tensor& sin,
    int64_t valid,
    double eps,
    const std::string& bf16_rounding,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors) {
    namespace op = operations::ds41_kv_compressor;
    std::optional<Tensor> latent_output;
    std::optional<Tensor> records_output;
    if (output_tensors.has_value()) {
        TT_FATAL(
            output_tensors->size() == 2,
            "ds41_kv_compressor: output_tensors must hold 2 entries (latent, records), got {}",
            output_tensors->size());
        latent_output = (*output_tensors)[0];
        records_output = (*output_tensors)[1];
    }
    // Refused before anything is allocated (the framework allocates outputs before it validates).
    const op::Ds41KvCompressorParams params =
        op::check_support(p, norm_weight, cos, sin, valid, eps, bf16_rounding, compute_kernel_config);
    return ttnn::prim::ds41_kv_compressor(p, norm_weight, cos, sin, latent_output, records_output, params);
}

}  // namespace ttnn
