// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>

#include "hostdevcommon/config.hpp"
#include "moe_compute_device_operation_types.hpp"
#include "moe_compute_program_factory.hpp"

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include "ttnn/tensor/tensor.hpp"

#include <tt-metalium/program_descriptors.hpp>

namespace ttnn::experimental::prim {

struct MoEComputeDeviceOperation {
    using operation_attributes_t = MoEComputeParams;
    using tensor_args_t = MoEComputeInputs;
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using topology_return_value_t = std::vector<tt::tt_metal::TensorTopology>;
    using tensor_return_value_t = std::vector<ttnn::Tensor>;
    using program_factory_t = std::variant<MoEComputeMeshWorkloadFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static topology_return_value_t compute_output_topologies(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The guest program of the next moe_compute call (MoEComputeParams::guest); taken (and cleared) by that call.
void set_pending_guest(std::optional<tt::tt_metal::ProgramDescriptor> guest);
// -> the pending guest's id (0 = none); the descriptor stays readable through guest_program(id) until the next guest
// with that id.
uint64_t take_pending_guest();
const tt::tt_metal::ProgramDescriptor& guest_program(uint64_t id);

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

std::vector<Tensor> moe_compute(
    const ttnn::Tensor& tilize_input_tensor,
    const ttnn::Tensor& tilize_expert_indices_tensor,
    const ttnn::Tensor& tilize_expert_scores_tensor,
    const ttnn::Tensor& tilize_expert_mapping_tensor,
    const ttnn::Tensor& matmul_w0_w1_tensor,
    const ttnn::Tensor& matmul_w2_tensor,
    uint32_t layer_id,
    uint32_t output_height_shard_dim,
    uint32_t intermediate_size,
    bool has_bias,
    const std::optional<uint32_t>& cluster_axis,
    const std::optional<tt::tt_fabric::Topology>& topology,
    const std::optional<uint32_t>& num_links,
    const std::optional<CoreRangeSet>& mux_core_range_set,
    const std::optional<ttnn::MemoryConfig>& output_memory_config,
    const std::optional<ttnn::Tensor>& optional_output_tensor,
    const std::optional<GlobalSemaphore>& optional_cross_device_semaphore,
    const std::optional<ttnn::experimental::prim::detail::MoEActivationFunction>& activation_type = std::nullopt,
    bool compute_only = false,
    const std::optional<uint32_t>& bh_ring_size = std::nullopt,
    const std::optional<uint32_t>& num_shared_experts_per_device = std::nullopt,
    const std::optional<float>& activation_limit = std::nullopt,
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::LoFi,
    bool fp32_dest_acc_en = false);

using ttnn::experimental::prim::get_moe_combine_cores;
using ttnn::experimental::prim::get_moe_worker_mcast_bounding_box;
using ttnn::experimental::prim::get_moe_tilize_drain_core;

}  // namespace ttnn::prim
