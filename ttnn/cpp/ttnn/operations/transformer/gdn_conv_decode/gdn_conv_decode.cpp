// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gdn_conv_decode.hpp"

#include "device/gdn_conv_decode_device_operation.hpp"

namespace ttnn::transformer {

ttnn::Tensor gdn_conv_decode(
    const ttnn::Tensor& x,
    const std::vector<ttnn::Tensor>& window,
    const std::vector<ttnn::Tensor>& weights,
    const std::optional<ttnn::Tensor>& mask,
    const std::optional<ttnn::MemoryConfig>& memory_config) {
    return ttnn::prim::gdn_conv_decode(x, window, weights, mask, memory_config.value_or(x.memory_config()));
}

}  // namespace ttnn::transformer
