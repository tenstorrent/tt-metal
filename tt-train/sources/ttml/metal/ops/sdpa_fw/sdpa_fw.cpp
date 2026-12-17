// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_fw.hpp"

#include "device/sdpa_fw_device_operation.hpp"

namespace ttml::metal {

std::vector<std::optional<ttnn::Tensor>> sdpa_fw(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    AttentionMaskType mask_type,
    const std::optional<ttnn::Tensor>& mask,
    const float dropout_probability,
    const bool return_intermediates,
    const std::optional<ttnn::Tensor>& gate,
    const SDPAForwardProgramConfig& program_config,
    const std::vector<uint32_t>& kv_tile_ranges,
    const bool high_precision) {
    auto result = ttnn::prim::ttml_sdpa_fw(
        query,
        key,
        value,
        mask_type,
        mask,
        dropout_probability,
        return_intermediates,
        program_config,
        /*preallocated_intermediate=*/std::nullopt,
        /*preallocated_output=*/std::nullopt,
        gate,
        kv_tile_ranges,
        high_precision);

    if (result.size() == 1U) {
        return {result[0], std::nullopt};
    }

    return {result[0], result[1]};  // maybe I need to return more than 2 tensors in the future
}

}  // namespace ttml::metal
