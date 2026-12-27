// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "ttnn/types.hpp"

namespace ttnn {

// Primary template function declarations
template <typename T>
ttnn::Tensor slice(
    const ttnn::Tensor& input_tensor,
    ttsl::Span<const T> begins,
    ttsl::Span<const T> ends,
    ttsl::Span<const T> step,
    const std::optional<MemoryConfig>& memory_config_arg = std::nullopt,
    const std::optional<Tensor>& optional_output_tensor = std::nullopt,
    const std::optional<float>& pad_value = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    bool runtime_rows = false);

template <typename T>
ttnn::Tensor slice(
    const ttnn::Tensor& input_tensor,
    const ttsl::SmallVector<T>& begins,
    const ttsl::SmallVector<T>& ends,
    const ttsl::SmallVector<T>& step,
    const std::optional<MemoryConfig>& memory_config_arg = std::nullopt,
    const std::optional<Tensor>& optional_output_tensor = std::nullopt,
    const std::optional<float>& pad_value = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    bool runtime_rows = false) {
    return slice(
        input_tensor,
        ttsl::Span<const T>(begins),
        ttsl::Span<const T>(ends),
        ttsl::Span<const T>(step),
        memory_config_arg,
        optional_output_tensor,
        pad_value,
        sub_core_grids,
        runtime_rows);
}

template <typename T, std::size_t N>
ttnn::Tensor slice(
    const ttnn::Tensor& input_tensor,
    const std::array<T, N>& output_tensor_start,
    const std::array<T, N>& output_tensor_end,
    const std::array<T, N>& step,
    const std::optional<MemoryConfig>& memory_config_arg = std::nullopt,
    const std::optional<Tensor>& optional_output_tensor = std::nullopt,
    const std::optional<float>& pad_value = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    bool runtime_rows = false);

template <typename T>
ttnn::Tensor slice(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& output_tensor_start,
    const ttnn::Tensor& output_tensor_end,
    const std::optional<ttsl::SmallVector<T>>& step = std::nullopt,
    const std::optional<MemoryConfig>& memory_config_arg = std::nullopt,
    const std::optional<Tensor>& optional_output_tensor = std::nullopt,
    const std::optional<float>& pad_value = std::nullopt,
    const std::optional<uint32_t>& slice_dim = std::nullopt,
    const std::optional<uint32_t>& num_devices = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    bool runtime_rows = false);

}  // namespace ttnn
