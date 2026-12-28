// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

struct ResidualMixParams {
    std::array<float, 3> first;
    std::optional<std::array<float, 3>> second;
    tt::tt_metal::MemoryConfig memory;
    std::optional<std::array<float, 3>> read;
};

struct ResidualMixInputs {
    Tensor streams;
    std::optional<Tensor> update;
};

using ResidualMixOutputs = std::vector<Tensor>;

}  // namespace ttnn::experimental::prim
