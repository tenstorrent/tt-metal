// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tuple>

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/workload/specification/compute_modes.hpp>

namespace ttnn::operations::experimental::deepseek::mla {

// Partial tiles each collector core gathers: one per DRAM core per iteration of N_TILES_PER_ITER output columns.
constexpr uint32_t kPartialTilesPerCollector = 48;

struct operation_attributes_t {
    uint32_t layer_id{};
};

struct tensor_args_t {
    const Tensor& input_tensor;
    const Tensor& w_tensor;
    const Tensor& output_tensor;
};

// The output, then the partials: an L1 tensor sharded like the output on the collector cores, which every DRAM
// core writes its partial tiles into. ttnn::prim::matmul_wo returns the output.
using tensor_return_value_t = std::tuple<Tensor, Tensor>;

using spec_return_value_t = tt::tt_metal::TensorSpec;

}  // namespace ttnn::operations::experimental::deepseek::mla
