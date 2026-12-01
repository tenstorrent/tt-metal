// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// GroupNorm over an (N, 1, HW, C) channels-last activation.
//
//   input_tensor   bfloat16 / float32 / bfloat8_b, TILE or ROW_MAJOR; DRAM or L1 interleaved, or L1 block /
//                  height sharded
//   num_groups     >= 1, divides C
//   gamma, beta    optional (1, 1, 1, C), sharing dtype and layout
//   eps            > 0
//   in_place       sharded input only: the result overwrites the input's shard and the input is returned
//   memory_config  interleaved input: None / DRAM interleaved (DRAM output) or L1 interleaved; sharded input:
//                  None or the input's own config
//   output_tensor  preallocated output matching the spec the op would allocate (not the input)
//
// Refusals: std::invalid_argument (ValueError) for structural errors, UnsupportedAxisValue / ExcludedCell for the
// support contract, PlanNotImplemented when no plan fits.
Tensor groupnorm_sc_N_1_HW_C_b(
    const Tensor& input_tensor,
    int64_t num_groups,
    const std::optional<Tensor>& gamma = std::nullopt,
    const std::optional<Tensor>& beta = std::nullopt,
    double eps = 1e-5,
    bool in_place = false,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
