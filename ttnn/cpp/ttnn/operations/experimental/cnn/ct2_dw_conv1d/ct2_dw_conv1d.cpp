// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ct2_dw_conv1d.hpp"
#include "device/ct2_dw_conv1d_device_operation.hpp"

namespace ttnn::experimental {

Tensor ct2_dw_conv1d(
    const Tensor& input,
    const Tensor& weight_packed,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t kernel_size,
    bool apply_silu,
    bool out_bfp8,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config) {
    return ttnn::prim::ct2_dw_conv1d(
        input,
        weight_packed,
        batch_size,
        seq_len,
        kernel_size,
        apply_silu,
        out_bfp8,
        memory_config.value_or(input.memory_config()));
}

}  // namespace ttnn::experimental
