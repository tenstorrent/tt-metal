// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ct2_sub_conv0_dw0.hpp"
#include "device/ct2_sub_conv0_dw0_device_operation.hpp"

namespace ttnn::experimental {

Tensor ct2_sub_conv0_dw0(
    const Tensor& input,
    const Tensor& lengths,
    const Tensor& w0_mat,
    const Tensor& w1_packed,
    const Tensor& e_sel,
    const Tensor& pw0_w,
    const Tensor& pw0_b,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config) {
    return ttnn::prim::ct2_sub_conv0_dw0(
        input,
        lengths,
        w0_mat,
        w1_packed,
        e_sel,
        pw0_w,
        pw0_b,
        batch_size,
        input_height,
        input_width,
        memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG));
}

}  // namespace ttnn::experimental
