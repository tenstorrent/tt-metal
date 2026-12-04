// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "update_padded_kv_cache.hpp"

#include <cstddef>
#include <optional>
#include <vector>

#include "device/update_padded_kv_cache_device_operation.hpp"

namespace ttnn::operations::bringup::ds41::update_padded_kv_cache {

// Scalar form: no metadata tensors; slot_idx/kv_actual_global are host scalars.
ttnn::Tensor update_padded_kv_cache(
    const ttnn::Tensor& cache,
    const ttnn::Tensor& input,
    uint32_t slot_idx,
    uint32_t layer_idx,
    uint32_t num_layers,
    uint32_t kv_actual_global,
    std::optional<uint32_t> cluster_axis,
    std::optional<uint32_t> valid_global,
    std::optional<uint32_t> tp_axis,
    const std::optional<ttnn::Tensor>& rope,
    const std::optional<ttnn::Tensor>& scales,
    std::optional<CoreCoord> max_grid) {
    return ttnn::prim::bringup::ds41::update_padded_kv_cache(
        cache,
        input,
        /*slot_idx_tensor=*/std::nullopt,
        /*kv_actual_global_tensor=*/std::nullopt,
        slot_idx,
        kv_actual_global,
        layer_idx,
        num_layers,
        cluster_axis,
        /*valid_global_tensor=*/std::nullopt,
        valid_global,
        tp_axis,
        rope,
        scales,
        /*input_row_offset=*/0,
        /*input_rows=*/std::nullopt,
        max_grid);
}

// Per-element-tensor form: slot_idx/kv_actual_global read on-device from the two 1-element tensors
// (the scalar attrs are unused).
ttnn::Tensor update_padded_kv_cache(
    const ttnn::Tensor& cache,
    const ttnn::Tensor& input,
    const ttnn::Tensor& slot_idx,
    const ttnn::Tensor& kv_actual_global,
    uint32_t layer_idx,
    uint32_t num_layers,
    std::optional<uint32_t> cluster_axis,
    const std::optional<ttnn::Tensor>& valid_global,
    std::optional<uint32_t> tp_axis,
    const std::optional<ttnn::Tensor>& rope,
    const std::optional<ttnn::Tensor>& scales,
    uint32_t input_row_offset,
    std::optional<uint32_t> input_rows,
    std::optional<CoreCoord> max_grid) {
    return ttnn::prim::bringup::ds41::update_padded_kv_cache(
        cache,
        input,
        slot_idx,
        kv_actual_global,
        /*slot_idx=*/0,
        /*kv_actual_global=*/0,
        layer_idx,
        num_layers,
        cluster_axis,
        valid_global,
        /*valid_global=*/std::nullopt,
        tp_axis,
        rope,
        scales,
        input_row_offset,
        input_rows,
        max_grid);
}

// Multi-target form (option targets, PF.4): the scalar form's values per target, one program.
ttnn::Tensor update_padded_kv_cache_targets(
    const ttnn::Tensor& cache,
    const ttnn::Tensor& input,
    const std::vector<uint32_t>& slots,
    const std::vector<uint32_t>& kv_actual_globals,
    const std::vector<uint32_t>& valid_globals,
    const std::vector<uint32_t>& input_row_offsets,
    uint32_t input_rows,
    uint32_t layer_idx,
    uint32_t num_layers,
    std::optional<uint32_t> cluster_axis,
    std::optional<uint32_t> tp_axis,
    std::optional<CoreCoord> max_grid) {
    const std::size_t n = slots.size();
    TT_FATAL(
        n > 0 && kv_actual_globals.size() == n && valid_globals.size() == n && input_row_offsets.size() == n,
        "update_padded_kv_cache_targets: slots, kv_actual_globals, valid_globals and input_row_offsets need one "
        "value per target (got {}, {}, {}, {})",
        n,
        kv_actual_globals.size(),
        valid_globals.size(),
        input_row_offsets.size());
    std::vector<uint32_t> targets;
    targets.reserve(4 * n);
    for (std::size_t t = 0; t < n; ++t) {
        targets.insert(targets.end(), {slots[t], kv_actual_globals[t], valid_globals[t], input_row_offsets[t]});
    }
    return ttnn::prim::bringup::ds41::update_padded_kv_cache(
        cache,
        input,
        /*slot_idx_tensor=*/std::nullopt,
        /*kv_actual_global_tensor=*/std::nullopt,
        /*slot_idx=*/0,
        /*kv_actual_global=*/0,
        layer_idx,
        num_layers,
        cluster_axis,
        /*valid_global_tensor=*/std::nullopt,
        /*valid_global=*/std::nullopt,
        tp_axis,
        /*rope=*/std::nullopt,
        /*scales=*/std::nullopt,
        /*input_row_offset=*/0,
        input_rows,
        max_grid,
        targets);
}

}  // namespace ttnn::operations::bringup::ds41::update_padded_kv_cache
