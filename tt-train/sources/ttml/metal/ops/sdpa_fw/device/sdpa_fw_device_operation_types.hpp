// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "metal/common/const_utils.hpp"
#include "metal/common/kv_tile_ranges.hpp"
#include "metal/ops/sdpa_fw/sdpa_fw_program_config.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::sdpa_fw::device {

struct SDPAForwardParams {
    bool return_intermediates{false};
    AttentionMaskType mask_type{AttentionMaskType::Causal};
    float dropout_probability{0.0F};
    bool has_gate{false};
    SDPAForwardProgramConfig program_config{};
    // Optional key tiles each query tile visits: 4 values per query tile, [start0, end0, start1, end1) in key tiles,
    // one list for the mesh or one per device (kv_tile_ranges.hpp). The kernels still apply the mask to every visited
    // tile, so the ranges must cover every key tile the mask leaves visible. Empty: every key tile. The values are
    // runtime arguments: compute_program_hash keys only on whether ranges are given and whether they are per device.
    DeviceTileRanges key_tile_ranges{};
};

struct SDPAForwardInputs {
    const ttnn::Tensor& query;
    const ttnn::Tensor& key;
    const ttnn::Tensor& value;
    const std::optional<ttnn::Tensor>& mask;  // attention mask

    std::optional<ttnn::Tensor> preallocated_intermediate;
    std::optional<ttnn::Tensor> preallocated_output;

    const std::optional<ttnn::Tensor>& gate;  // optional gate input
};

using operation_attributes_t = SDPAForwardParams;
using tensor_args_t = SDPAForwardInputs;

using tensor_return_value_t = std::vector<ttnn::Tensor>;

using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;

}  // namespace ttml::metal::ops::sdpa_fw::device
