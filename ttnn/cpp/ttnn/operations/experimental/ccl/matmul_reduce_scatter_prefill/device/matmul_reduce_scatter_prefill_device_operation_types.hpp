// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/workload/specification/compute_modes.hpp>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include "matmul_reduce_scatter_prefill_planner.hpp"

namespace ttnn::operations::experimental::ccl::matmul_reduce_scatter_prefill {

// Everything the public entry resolved before launch. The entry solves the plan; the plan is structural, so the
// program hash covers it through its inputs.
struct MatmulReduceScatterPrefillParams {
    uint32_t cluster_axis = 0;
    int32_t scatter_dim = -2;  // canonical (-1 or -2)
    ttnn::ccl::Topology topology = ttnn::ccl::Topology::Linear;
    uint32_t num_links = 1;  // resolved L
    detail::ScheduleKind kind = detail::ScheduleKind::Line;
    // the caller's compute config; fp32 DEST and full sync are always on
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
    bool math_approx_mode = false;
    tt::tt_metal::MemoryConfig output_memory_config;
    // 0: one output. Otherwise the output splits by columns into two tensors: columns [0, split_width) in
    // output_memory_config and the rest in split_memory_config.
    uint32_t split_width = 0;
    tt::tt_metal::MemoryConfig split_memory_config;
    // The plan's inputs, not the plan: the solve is a pure function of them (memoized by solve_plan), so the default
    // program hash over these 16 scalars keys the program exactly, and a hot call neither copies nor hashes the plan's
    // per-chip schedules. plan() looks the solved plan up.
    detail::PlanInputs plan_inputs;
    // Opt-in (default false = unchanged program): the reader issues W's DRAM reads on its own NoC0 too, never on the
    // writer's NoC1. Qwen3.6-27B's bring-up validated with it; other callers keep the measured NoC choice below.
    bool dedicated_read_noc = false;

    const detail::Plan& plan() const { return detail::solve_plan(plan_inputs); }
};

struct MatmulReduceScatterPrefillInputs {
    const Tensor& input_tensor;
    const Tensor& weight;
    const std::optional<Tensor>& output_tensor;
};

}  // namespace ttnn::operations::experimental::ccl::matmul_reduce_scatter_prefill
