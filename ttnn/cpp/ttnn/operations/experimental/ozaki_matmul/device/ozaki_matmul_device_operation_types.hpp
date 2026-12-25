// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "ozaki_common.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

struct OzakiMatmulParams {
    uint32_t num_slices_a = kDefaultNumSlicesA;
    uint32_t num_slices_b = kDefaultNumSlicesB;
    uint32_t max_bit_sum = kDefaultMaxBitSum;
    OzakiActivation activation = OzakiActivation::NONE;
    bool transpose_a = false;
    bool inline_slice_b = false;
    bool transpose_b = false;
    MemoryConfig output_mem_config;
    CoreRangeSet worker_core_grid;
    // Live per-core CB budget sampled in invoke(). Intentionally excluded from
    // OzakiMatmulDeviceOperation::compute_program_hash; the selected factory and plan are hashed instead.
    uint64_t l1_budget_bytes = 1'260'000ULL;
};

struct OzakiMatmulInputs {
    Tensor input_tensor;
    Tensor weight_sliced_tensor;
    std::optional<Tensor> bias_tensor;
    std::optional<Tensor> residual_tensor;
};

}  // namespace ttnn::operations::experimental::ozaki_matmul
