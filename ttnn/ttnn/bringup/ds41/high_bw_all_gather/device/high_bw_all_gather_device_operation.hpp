// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tuple>
#include <variant>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "high_bw_all_gather_device_operation_types.hpp"
#include "high_bw_all_gather_fabric_factory.hpp"

namespace ttnn::operations::bringup::ds41::high_bw_all_gather {

struct HighBwAllGatherDeviceOperation {
    using operation_attributes_t = HighBwAllGatherParams;
    using tensor_args_t = HighBwAllGatherInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using topology_return_value_t = std::vector<tt::tt_metal::TensorTopology>;
    using program_factory_t = std::variant<HighBwAllGatherFabricFactory>;

    // The selected batch slot and valid prefix are patched into kernel runtime arguments. Hash only
    // their presence, so a serving loop reuses one compiled program as either value changes.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static topology_return_value_t compute_output_topologies(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
};

// Resolves the public arguments (mesh, fabric, sub-device, core grid) into the operation's parameters.
std::tuple<HighBwAllGatherParams, HighBwAllGatherInputs> high_bw_all_gather_build_operation_args(
    const Tensor& input_tensor,
    const ttnn::Tensor& output_tensor,
    int32_t dim,
    std::optional<uint32_t> cluster_axis,
    const std::optional<tt::tt_metal::SubDeviceId>& subdevice_id,
    const std::optional<CoreRangeSet>& sub_core_grid,
    std::optional<uint32_t> num_links,
    std::optional<uint32_t> input_batch_index,
    std::optional<uint32_t> gathered_dim_size,
    const std::optional<Tensor>& input_batch_index_tensor,
    uint32_t batch_slot_num_layers,
    uint32_t batch_slot_layer_idx,
    const std::optional<Tensor>& gathered_prefix_tensor,
    uint32_t gathered_slab_global,
    uint32_t gathered_active_below,
    const std::optional<GlobalSemaphore>& ready_semaphore,
    const std::optional<GlobalSemaphore>& data_valid_semaphore,
    uint32_t full_mesh_outer_axis,
    uint32_t send_noc,
    std::optional<uint32_t> output_rank_stride);

}  // namespace ttnn::operations::bringup::ds41::high_bw_all_gather

namespace ttnn::prim::bringup::ds41 {

Tensor high_bw_all_gather(
    const Tensor& input_tensor,
    const ttnn::Tensor& output_tensor,
    int32_t dim,
    std::optional<uint32_t> cluster_axis,
    const std::optional<tt::tt_metal::SubDeviceId>& subdevice_id = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grid = std::nullopt,
    std::optional<uint32_t> num_links = std::nullopt,
    std::optional<uint32_t> input_batch_index = std::nullopt,
    std::optional<uint32_t> gathered_dim_size = std::nullopt,
    // Trace-safe slot select: 1-element uint32 tensor holding the USER id, recomposed on-device as
    // user_id * batch_slot_num_layers + batch_slot_layer_idx. Mutually exclusive with input_batch_index.
    const std::optional<Tensor>& input_batch_index_tensor = std::nullopt,
    uint32_t batch_slot_num_layers = 1,
    uint32_t batch_slot_layer_idx = 0,
    // Trace-safe active extent: 1-element uint32 tensor holding this chunk's start position in the
    // gathered dim; the reader derives the extent from it. Mutually exclusive with gathered_dim_size.
    const std::optional<Tensor>& gathered_prefix_tensor = std::nullopt,
    uint32_t gathered_slab_global = 0,
    uint32_t gathered_active_below = 0,
    const std::optional<GlobalSemaphore>& ready_semaphore = std::nullopt,
    const std::optional<GlobalSemaphore>& data_valid_semaphore = std::nullopt,
    // Full-mesh mode (cluster_axis == nullopt) only: the mesh axis that is OUTERMOST in the gathered
    // order. 0 = row-major (rank r*cols + c), 1 = column-major (rank c*rows + r). A caller whose shards
    // are laid out SP-major passes its sp_axis.
    uint32_t full_mesh_outer_axis = 0,
    // NoC of the senders and local-copy writers (0 or 1); the readers take the other. 1: the stock op.
    uint32_t send_noc = 1,
    // ds41 PF.2: rank r at r x output_rank_stride along dim in the output (default: the input's length, stock).
    std::optional<uint32_t> output_rank_stride = std::nullopt);

}  // namespace ttnn::prim::bringup::ds41
