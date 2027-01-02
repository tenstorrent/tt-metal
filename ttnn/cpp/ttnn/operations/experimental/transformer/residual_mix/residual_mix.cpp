// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "residual_mix.hpp"

#include "device/residual_mix_device_operation.hpp"

namespace ttnn::experimental {

std::vector<Tensor> residual_mix(
    const Tensor& streams,
    const std::array<float, 3>& coefficients,
    const std::optional<std::array<float, 3>>& second_coefficients,
    const std::optional<Tensor>& update,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<std::array<float, 3>>& read_coefficients) {
    return ttnn::prim::residual_mix(
        {coefficients, second_coefficients, memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG), read_coefficients},
        {streams, update});
}

}  // namespace ttnn::experimental
