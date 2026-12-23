// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include <tt-metalium/workload/specification/compute_modes.hpp>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include "matmul_reduce_scatter_planner.hpp"

namespace ttnn::operations::matmul_reduce_scatter {

// Support refusal translated to ttnn.operations._op_contract.UnsupportedAxisValue in the nanobind module.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct MatmulReduceScatterParams {
    uint32_t cluster_axis = 0;
    int32_t scatter_dim = -2;
    ttnn::ccl::Topology topology = ttnn::ccl::Topology::Linear;
    uint32_t num_links = 1;
    bool ring = false;
    uint32_t payload_bytes = 0;
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
    bool math_approx_mode = false;
    bool dst_full_sync_en = false;
    tt::tt_metal::MemoryConfig output_memory_config;
    // Canonicalized plan inputs (pure POD scalars): default reflection hash keys the exact plan with zero heap work.
    detail::PlanInputs plan_inputs;

    std::shared_ptr<const detail::Plan> plan() const { return detail::solve_plan(plan_inputs); }
};

struct MatmulReduceScatterInputs {
    const Tensor& input_tensor;
    const Tensor& weight;
    const std::optional<Tensor>& output_tensor;
};

}  // namespace ttnn::operations::matmul_reduce_scatter
