// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "ttnn/core.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::prim {

struct SolPoolParams {
    std::size_t logical_n = 0;
    uint32_t block_size = 64;
    std::optional<uint32_t> cluster_axis = std::nullopt;
    std::optional<CoreCoord> compute_grid_size = std::nullopt;
    bool pack_kvc = false;
};

struct SolPoolInputs {
    Tensor input_q;
    Tensor input_k;
    Tensor input_v;
    std::optional<Tensor> logical_n_tensor;
};

constexpr size_t SOL_POOL_Q_BAR_IDX = 0;
constexpr size_t SOL_POOL_KC_IDX = 1;
constexpr size_t SOL_POOL_KVC_IDX = 1;
constexpr size_t SOL_POOL_VC_IDX = 2;
using SolPoolResult = Tensors;
using SolPoolResultSpec = std::vector<tt::tt_metal::TensorSpec>;

}  // namespace ttnn::prim
