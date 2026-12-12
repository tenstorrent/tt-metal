// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include "tt-metalium/vocabulary/core_coord.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include <tt-metalium/experimental/llk2_switch.hpp>

#include <cstdint>
#include <optional>

namespace ttnn {
// Softmax program configuration structs
struct SoftmaxDefaultProgramConfig {};
struct SoftmaxShardedMultiCoreProgramConfig {
    tt::tt_metal::CoreCoord compute_with_storage_grid_size;
    std::size_t subblock_w{};
    std::size_t block_h{};
    std::size_t block_w{};
};

using SoftmaxProgramConfig = std::variant<SoftmaxDefaultProgramConfig, SoftmaxShardedMultiCoreProgramConfig>;

// Softmax operation type
enum class SoftmaxOperationType : uint8_t {
    Softmax = 0,
    ScaleMaskSoftmax = 1,
    SoftmaxInPlace = 2,
    ScaleMaskSoftmaxInPlace = 3,
    ScaleCausalMaskHWSoftmaxInPlace = 4
};
}  // namespace ttnn

// Softmax operation structs
namespace ttnn::prim {

// Kernel path constants
inline constexpr const char* SOFTMAX_KERNEL_PATH_GENERAL =
    "ttnn/cpp/ttnn/operations/moreh/moreh_softmax/device/kernels";
inline constexpr const char* SOFTMAX_KERNEL_PATH_ATTENTION =
    "ttnn/cpp/ttnn/operations/normalization/softmax/device/kernels/attention";
struct SoftmaxParams {
    const SoftmaxOperationType softmax_type;
    const int8_t dim;
    const std::optional<float> scale;
    const bool inplace;
    const tt::tt_metal::MemoryConfig output_mem_config;
    const SoftmaxProgramConfig program_config;
    const bool is_causal_mask;
    const DeviceComputeKernelConfig compute_kernel_config;
    const bool is_scale_causal_mask_hw_dims_softmax;
    const bool numeric_stable;
    // True when the caller passed compute_kernel_config. The attention-optimized factory keeps its
    // bulk intermediate buffers in Float32 for an explicit fp32_dest_acc_en, as it did before the
    // defaulted path started enabling fp32 accumulation with 16-bit bulk buffers.
    const bool has_explicit_compute_kernel_config = false;
    // FLOAT32 only: keep the row sum and the final multiply on the FPU (see the softmax nanobind docs).
    const bool fast_and_approximate_mode = false;
    // LLK 2.0 compute-kernel switch (TT_LLK2), read at launch; part of the program hash.
    const tt::tt_metal::experimental::llk2::Switch llk2{};
};

struct SoftmaxInputs {
    const Tensor& input_tensor;
    const std::optional<const Tensor> mask;
};

}  // namespace ttnn::prim
