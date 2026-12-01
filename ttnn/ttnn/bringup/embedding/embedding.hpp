// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "device/embedding_device_operation.hpp"
#include "ttnn/types.hpp"

namespace ttnn::bringup {

ttnn::Tensor embedding(
    const Tensor& input_tensor,
    const Tensor& weight_arg,
    const std::optional<int>& pad_token = std::nullopt,
    const std::optional<Layout>& layout = std::nullopt,
    ttnn::prim::bringup::EmbeddingsType embeddings_type = ttnn::prim::bringup::EmbeddingsType::GENERIC,
    std::optional<const DataType> dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& optional_output_tensor = std::nullopt,
    bool runtime_rows = false,
    std::optional<tt::tt_metal::CoreCoord> max_grid = std::nullopt,
    std::optional<uint32_t> server_start = std::nullopt,
    std::optional<uint32_t> server_valid = std::nullopt,
    std::optional<uint32_t> clamp_max = std::nullopt);

}  // namespace ttnn::bringup
