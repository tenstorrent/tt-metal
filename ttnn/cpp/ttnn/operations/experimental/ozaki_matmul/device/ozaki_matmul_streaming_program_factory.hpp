// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "ozaki_matmul_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

struct StreamingGridPlan {
    bool feasible = false;
    uint32_t m_blocks = 1;
    uint32_t n_blocks = 1;
    uint32_t m_block_tiles = 1;
    uint32_t n_block_tiles = 1;
    uint32_t k_block_tiles = 1;
    uint32_t k_splits = 1;
    bool needs_k_accumulation = false;
    bool use_direct_l1_acc = false;
    bool use_dual_noc_a = false;
};

StreamingGridPlan plan_streaming_grid(
    uint32_t total_batches,
    uint32_t m_tiles,
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t num_slices_a,
    uint32_t num_slices_b,
    uint32_t num_pairs,
    bool has_bias,
    bool bias_is_single_row,
    bool has_gelu,
    bool has_residual,
    bool inline_slice_b,
    uint32_t max_cores,
    uint64_t l1_budget_bytes);

struct OzakiMatmulStreamingProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id{};
        tt::tt_metal::KernelHandle writer_kernel_id{};
        std::vector<CoreCoord> active_cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const OzakiMatmulParams& operation_attributes,
        const OzakiMatmulInputs& tensor_args,
        Tensor& output_tensor);

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const OzakiMatmulParams& operation_attributes,
        const OzakiMatmulInputs& tensor_args,
        Tensor& output_tensor);
};

}  // namespace ttnn::operations::experimental::ozaki_matmul
