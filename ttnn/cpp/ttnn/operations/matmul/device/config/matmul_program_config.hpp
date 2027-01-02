// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>

#include "ttnn/operations/matmul/device/matmul_device_operation_types.hpp"
#include "ttnn/operations/matmul/device/config/matmul_program_config_types.hpp"

namespace ttnn::operations::matmul {
namespace bmm_op_utils {
std::tuple<uint32_t, uint32_t> get_matmul_subblock_params(
    uint32_t per_core_M,
    uint32_t per_core_N,
    bool per_core_M_equals_subblock_h_constraint,
    bool per_core_N_equals_subblock_w_constraint,
    bool fp32_dest_acc_en);
}

// The per-core L1 bytes the auto config sizes its circular buffers against. It records the largest size that was found
// to fit, so the caller can tell whether the same selection against a smaller budget would decide differently.
class L1Budget {
public:
    explicit L1Budget(uint32_t bytes) : bytes_(bytes) {}

    bool fits(uint32_t size) {
        if (size < bytes_) {
            largest_fit_ = std::max(largest_fit_, size);
            return true;
        }
        return false;
    }

    uint32_t bytes() const { return bytes_; }
    uint32_t largest_fit() const { return largest_fit_; }

private:
    uint32_t bytes_;
    uint32_t largest_fit_ = 0;
};

MatmulProgramConfig create_simple_matmul_program_config(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    bool transpose_a,
    bool transpose_b,
    uint32_t bias_single_tile_size,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const tt::tt_metal::CoreCoord& compute_with_storage_grid_size,
    const tt::tt_metal::MemoryConfig& mem_config,
    tt::tt_metal::DataType output_dtype,
    L1Budget& l1_budget);

// The caller's program config, or the auto-generated one. The auto config sizes its blocking against a fixed L1
// budget (utilities::get_fixed_l1_budget), so it depends only on the inputs, the attributes and the device. Only when
// a size it found to fit that budget does not fit in the L1 that is free (utilities::get_max_l1_space) does it shrink
// the blocking to the free L1; inside a trace capture that case is fatal, because the program then depends on the
// allocator's state.
MatmulProgramConfig get_program_config(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    bool transpose_a,
    bool transpose_b,
    uint32_t bias_single_tile_size,
    const ttnn::prim::MatmulParams& attributes);

}  // namespace ttnn::operations::matmul
