// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "ttnn/core.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::prim {

struct SolThresholdParams {
    std::size_t local_seq_len = 0;
    std::size_t logical_n = 0;
    uint32_t ring_size = 1;
    float tau = 0.0f;
    float scale = 1.0f;
    std::string thresh_type = "diag";
    uint32_t block_size = 64;
    std::optional<CoreCoord> compute_grid_size = std::nullopt;

    bool is_exact() const { return thresh_type == "exact"; }
};

struct SolThresholdInputs {
    Tensor q_bar;
    Tensor kc;
    std::optional<Tensor> logical_n_tensor;
};

}  // namespace ttnn::prim
