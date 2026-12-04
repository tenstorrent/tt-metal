// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::scatter_to_dense::device {

// Each device's vocabulary window is [first_v + tp_rank * local_V, first_v + (tp_rank + 1) * local_V), with
// tp_rank = mesh_coord[*cluster_axis], or 0 without a cluster_axis.
struct ScatterToDenseParams {
    uint32_t k{1U};        // ids per row
    uint32_t local_V{0U};  // output width (this device's vocabulary shard)
    std::optional<uint32_t> cluster_axis{};
    uint32_t first_v{0U};
};

struct ScatterToDenseInputs {
    const ttnn::Tensor& ids;             // N * S * k global ids, ROW_MAJOR UINT32, one page per row of [N, S * k]
    std::optional<ttnn::Tensor> values;  // [N, 1, S, k] TILE BFLOAT16 (k <= 32), or none for 1.0
};

using operation_attributes_t = ScatterToDenseParams;
using tensor_args_t = ScatterToDenseInputs;

// output [N, 1, S, local_V] TILE BFLOAT16:
//   output[n, 0, s, c] = sum over j with ids[n, s, j] == device_first_v + c of values[n, 0, s, j] (1.0 without values),
//   0 where no id of row (n, s) falls on column c.
using tensor_return_value_t = ttnn::Tensor;
using spec_return_value_t = tt::tt_metal::TensorSpec;

}  // namespace ttml::metal::ops::scatter_to_dense::device
