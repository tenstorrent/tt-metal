// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "ozaki_matmul_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

struct L1ResidentGridPlan {
    bool feasible = false;
    uint32_t ng = 1;
    uint32_t row_groups = 1;
    uint32_t nt_max = 1;
    uint32_t nt_min = 1;
    uint32_t ks = 1;
    bool use_ksplit = false;
    bool use_linovl = false;
    uint32_t linovl_nch = 4;
    uint64_t l1_bytes = 0;
};

L1ResidentGridPlan plan_l1_resident_grid(
    uint32_t Mt_total,
    uint32_t Kt,
    uint32_t Nt,
    uint32_t num_slices_a,
    uint32_t num_slices_b,
    uint32_t num_pairs,
    bool has_bias,
    bool bias_is_1row,
    bool has_gelu,
    bool has_resid,
    uint32_t num_cores);

struct OzakiMatmulL1ResidentProgramFactory {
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
