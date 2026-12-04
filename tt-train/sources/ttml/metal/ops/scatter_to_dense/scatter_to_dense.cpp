// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "scatter_to_dense.hpp"

#include "device/scatter_to_dense_device_operation.hpp"

namespace ttml::metal {

ttnn::Tensor scatter_to_dense(
    const ttnn::Tensor& ids,
    uint32_t k,
    uint32_t local_V,
    const std::optional<ttnn::Tensor>& values,
    std::optional<uint32_t> cluster_axis,
    uint32_t first_v) {
    return ttnn::prim::ttml_scatter_to_dense(ids, values, k, local_V, cluster_axis, first_v);
}

}  // namespace ttml::metal
