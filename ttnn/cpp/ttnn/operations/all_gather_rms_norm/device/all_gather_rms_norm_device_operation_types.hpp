// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::all_gather_rms_norm {

enum class NormType : uint8_t { RmsNorm, LayerNorm };

// What the caller chose and the entry resolved. Every field shapes the program (epsilon too: the generic op
// keyed its programs on the eps bits), so the default key would cover them; the device op still writes
// compute_program_hash because the plan depends on free L1 (see AllGatherRmsNormPlanKey in the planner).
struct AllGatherRmsNormParams {
    uint32_t cluster_axis = 0;
    NormType norm_type = NormType::RmsNorm;
    double epsilon = 1e-6;  // Python float; packed to fp32 bits where the kernels read it
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Linear;
    uint32_t num_links = 1;                           // resolved: the caller's, else min(usable links, 2)
    tt::tt_metal::MemoryConfig output_memory_config;  // the caller's, else DRAM interleaved
    // Resolved by the entry from the caller's config or default_compute_kernel_config()
    // (HiFi4, fp32 DEST accumulation, exact math).
    DeviceComputeKernelConfig compute_kernel_config;
};

struct AllGatherRmsNormInputs {
    const Tensor& input;
    const std::optional<Tensor>& gamma;
    const std::optional<Tensor>& beta;
    const std::optional<Tensor>& output;
    // The W_local % 32 != 0 (R_U) staging scratch: DRAM, TILE, [1, 1, G * R * 32, Wlt * 32] of the output dtype
    // (ttnn::all_gather_rms_norm_scratch_tensor). Allocated per call when absent; unused when aligned.
    const std::optional<Tensor>& scratch_tensor;
};

// Refusals of the support contract, named after ttnn.operations._op_contract; the binding raises each as that
// Python type. Python ValueError cases are std::invalid_argument; planner asserts are TT_FATAL.
struct SupportRefusal : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct UnsupportedAxisValue : SupportRefusal {
    using SupportRefusal::SupportRefusal;
};
// Reachable: {dtype=float32, fp32_dest_acc_en=False} and {dtype=bfloat8_b, alignment=w_non_aligned}.
struct ExcludedCell : SupportRefusal {
    using SupportRefusal::SupportRefusal;
};

}  // namespace ttnn::operations::all_gather_rms_norm
