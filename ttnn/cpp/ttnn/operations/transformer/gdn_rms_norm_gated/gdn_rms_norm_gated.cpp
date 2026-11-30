// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gdn_rms_norm_gated.hpp"

#include "device/gdn_rms_norm_gated_device_operation.hpp"

namespace ttnn::transformer {

ttnn::Tensor gdn_rms_norm_gated(
    const ttnn::Tensor& o,
    const ttnn::Tensor& z,
    const ttnn::Tensor& weight,
    float eps,
    const std::optional<ttnn::MemoryConfig>& memory_config) {
    return ttnn::prim::gdn_rms_norm_gated(o, z, weight, eps, memory_config.value_or(z.memory_config()));
}

}  // namespace ttnn::transformer
