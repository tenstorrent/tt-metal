// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/program.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

// The exact KV staging plan of a sparse_sdpa call (kernels/sparse_sdpa_plan_common.hpp): computed once from its
// indices, reused by every sparse_sdpa with the same indices (sparse_sdpa(..., staged_rows=)).
struct SparseSDPAPlanParams {
    uint32_t kv_rows = 0;  // rows of the caches the plan serves (compile-time: keys per owner)
    uint32_t knee_pct = 60;
    uint32_t owner_cap = 127;
    uint32_t min_count = 2;
    // 1: count every pick (exact); N > 1: every Nth pick, by NoC atomics (kernels/sparse_sdpa_plan_common.hpp)
    uint32_t sample_stride = 1;
    tt::tt_metal::CoreRangeSet grid;  // one rectangle
};

struct SparseSDPAPlanInputs {
    Tensor indices;  // [1, 1, S, TOPK] uint32 row-major, 0xFFFFFFFF = masked (a contiguous tail)
};

struct SparseSDPAPlanOperation {
    using operation_attributes_t = SparseSDPAPlanParams;
    using tensor_args_t = SparseSDPAPlanInputs;
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;  // {rewritten indices, staged-row list}
    using topology_return_value_t = std::vector<tt::tt_metal::TensorTopology>;

    struct ProgramFactory {
        static tt::tt_metal::ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& outputs);
        // Re-applies the buffer addresses (all the program hash leaves out).
        static void override_runtime_arguments(
            tt::tt_metal::Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& outputs,
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
    };
    using program_factory_t = std::variant<ProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static topology_return_value_t compute_output_topologies(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

std::vector<Tensor> sparse_sdpa_plan(
    const Tensor& indices,
    uint32_t kv_rows,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids = std::nullopt,
    uint32_t knee_pct = 60,
    uint32_t owner_cap = 127,
    uint32_t min_count = 2,
    uint32_t sample_stride = 1);

}  // namespace ttnn::prim
