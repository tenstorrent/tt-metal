// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_cat.hpp"

#include "device/aten_cat_device_operation.hpp"

namespace ttnn {

Tensor aten_cat(
    const std::vector<Tensor>& tensors,
    int64_t dim,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    // The framework allocates the output before it validates, so the contract is checked here first.
    const operations::aten_cat::AtenCatParams params{
        .dim = operations::aten_cat::check_support(tensors, dim, memory_config),
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };
    std::vector<Tensor> kept;
    kept.reserve(tensors.size());
    for (const Tensor& t : tensors) {
        if (t.logical_shape().volume() > 0) {
            kept.push_back(t);
        }
    }
    return ttnn::prim::aten_cat(std::move(kept), output_tensor, params);
}

}  // namespace ttnn
