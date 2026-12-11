// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttnn::prim {

// Program config types
struct GroupNormMultiCoreProgramConfig {
    tt::tt_metal::CoreCoord compute_with_storage_grid_size;
    tt::tt_metal::DataType im_data_format{tt::tt_metal::DataType::INVALID};
    tt::tt_metal::DataType out_data_format{tt::tt_metal::DataType::INVALID};
    bool inplace{};
    tt::tt_metal::Layout output_layout{tt::tt_metal::Layout::INVALID};
    // Number of chunks to split the per-core output height (block_h) into.
    // Smaller chunks reduce per-iteration SRAM use at the cost of perf.
    // Sentinel value -1 means "auto": the program factory picks a value
    // using its built-in heuristic (see groupnorm_{mcast,no_mcast}_program_factory.cpp).
    // Any non-negative value is taken as an explicit chunk count and must
    // satisfy 1 <= num_out_blocks <= block_h after grid sizing.
    int num_out_blocks{};
};

struct GroupNormShardedMultiCoreProgramConfig {
    tt::tt_metal::CoreCoord compute_with_storage_grid_size;
    tt::tt_metal::DataType im_data_format{tt::tt_metal::DataType::INVALID};
    tt::tt_metal::DataType out_data_format{tt::tt_metal::DataType::INVALID};
    bool inplace{};
    tt::tt_metal::Layout output_layout{tt::tt_metal::Layout::INVALID};
};

using GroupNormProgramConfig = std::variant<GroupNormMultiCoreProgramConfig, GroupNormShardedMultiCoreProgramConfig>;

// Device operation types
struct GroupNormParams {
    float eps = 0.0f;
    uint32_t num_groups = 0;
    tt::tt_metal::MemoryConfig output_mem_config;
    GroupNormProgramConfig program_config;
    DeviceComputeKernelConfig compute_kernel_config;
    bool use_welford = false;
    // When true (and negative_mask is not passed), the writer kernel synthesizes
    // the per-group inverted {1.0, 0.0} negative-mask directly in L1 — same as
    // the positive-mask synthesis path. Sharded only; the interleaved factories
    // don't emit negative-mask code paths. Mutually exclusive with a caller-
    // supplied negative_mask tensor.
    bool synthesize_negative_mask = false;
};

struct GroupNormInputs {
    Tensor input;
    std::optional<Tensor> gamma;
    std::optional<Tensor> beta;
    std::optional<Tensor> input_mask;
    std::optional<Tensor> negative_mask;
    // Optional preallocated [1, 1, N, num_groups] outputs, written in place (interleaved, non-Welford only).
    std::optional<Tensor> mean;
    std::optional<Tensor> rstd;
};

}  // namespace ttnn::prim
