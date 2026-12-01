// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "all_to_all_matmul_device_operation_types.hpp"
#include "all_to_all_matmul_planner.hpp"
#include "all_to_all_matmul_program_factory.hpp"
#include "converse_program_factory.hpp"

namespace ttnn::operations::experimental::ccl::all_to_all_matmul {

// Every attribute is structural: the default key (attributes + tensor specs, scratch spec included) is used.
struct AllToAllMatmulDeviceOperation {
    using operation_attributes_t = AllToAllMatmulParams;
    using tensor_args_t = AllToAllMatmulInputs;
    // [prefix] or, in q-stem mode, [prefix, rope_seq]
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;
    // in_dim=1 -> out_dim=2, or the converse in_dim=2 -> out_dim=1 (two kernel sets, one op)
    using program_factory_t = std::variant<AllToAllMatmulProgramFactory, AllToAllMatmulConverseProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    // Support contract, plan fit and the scratch tensor's spec, once per cached program.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every spec; only the scratch tensor's mesh and aliasing can differ on a hit.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    // Forward: the input's head sharding becomes sequence sharding on both outputs; converse: the reverse.
    static std::vector<tt::tt_metal::TensorTopology> compute_output_topologies(
        const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

std::string_view topology_name(tt::tt_fabric::Topology topology);

// The forward direction's supported dtypes, layouts, placements and ring parameters: throws UnsupportedConfiguration.
void check_support(const AllToAllMatmulParams& attrs, const Tensor& input, const Tensor& weight);

// The converse direction's contract (in_dim=2, out_dim=1): the supported dtypes, layouts and options
// (UnsupportedConfiguration), the shape contract (std::invalid_argument), then num_links (UnsupportedConfiguration).
// cluster_axis is signed: a negative value is a shape-contract error.
void check_converse_support(
    const Tensor& input, const Tensor& weight, int64_t cluster_axis, int64_t num_links, bool fp32_dest_acc_en);

// What solve_plan reads from the call besides the topology (the fabric payload comes from the topology's
// per-mesh record).
PlanInputs plan_inputs_of(
    const AllToAllMatmulParams& attrs, const MeshTopology& topology, const Tensor& input, const Tensor& weight);

}  // namespace ttnn::operations::experimental::ccl::all_to_all_matmul

namespace ttnn::prim {

std::vector<Tensor> all_to_all_matmul(
    const Tensor& input,
    const Tensor& weight,
    const std::optional<Tensor>& scratch,
    const ttnn::operations::experimental::ccl::all_to_all_matmul::AllToAllMatmulParams& params);

}  // namespace ttnn::prim
